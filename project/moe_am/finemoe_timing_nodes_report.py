"""Verify and compare the uninstrumented FineMoE timing runs."""

from statistics import fmean
from types import SimpleNamespace

from . import finemoe_demand_428_80 as demand
from .finemoe_eviction_history_80 import paired_delta
from .finemoe_timing_nodes_80 import REFERENCE_FIELDS, base, checked, rebind
from .finemoe_timing_nodes_native import COUNTERS
from .common import atomic_json, digest, read_json, sha_file


LABELS = {
    "control": "当前预取",
    "demand_batch": "真实缺失优先",
    "copy_tail": "等搬运通道空闲",
    "gate_cutoff": "Gate 入口取消过期",
    "combined": "三项合并",
}


def verify_rows(rows, source, phase):
    for index, row in enumerate(rows):
        old = read_json(source / phase / f"{index:04d}.json")
        if (row["fine_reference_verified"] is not True
                or any(row[key + "_sha256"] != digest(old[key]) for key in REFERENCE_FIELDS)
                or any(row[key] != old[key] for key in ("id", "input_ids_sha256", "generated_ids",
                                                        "decode_steps", "stop_reason", "recall", "exact"))):
            raise ValueError(f"FineMoE numerical verification failed on {phase}/{index}")
        if row["decode_copy_bytes"] != (row["decode_demand_copies"] + row["decode_prefetch_copies"]) * 17_301_504:
            raise ValueError("Physical copies do not match transferred bytes")


def summarize(root, cfgs):
    from pathlib import Path

    reference = cfgs["control"]
    cohort = base.baseline.load_cohort(reference)
    source = Path(reference["fine_reference_attempt"])
    accepted = rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=root))
    metrics, files, by_request, outputs = {}, {}, [], {}
    binary_hash = None
    count_fields = ("decode_demand_copies", "decode_prefetch_copies", "decode_copy_bytes",
                    "prefill_ms", "drain_ms", "recall", "exact")
    for arm, cfg in cfgs.items():
        rows, proof, final = accepted(arm, cohort)
        outputs[arm] = rows
        folder = Path(proof["attempt"])
        settings = final["settings"]
        if (proof["binding"] != digest(cfg) or settings["timing_nodes"] != cfg["timing_nodes"]
                or settings["timing_probes"] or settings["capacity"] != cfg["expert_slots"]
                or settings["layer_slots"] != cfg["layer_slots"]
                or settings["weight_bytes"] != cfg["expert_slot_bytes"]
                or final["reserved_peak_bytes"] > cfg["allocator_bytes"]):
            raise ValueError(f"{arm} measured an unexpected cache or timing policy")
        build = read_json(folder / "native/build.json")
        checked(folder / "native", build["files"])
        binary = next(value for name, value in build["files"].items() if name.endswith(".so"))
        if binary_hash is None:
            binary_hash = binary
        elif binary_hash != binary:
            raise ValueError("The native cache binary differed between policies")
        verify_rows(rows, source, "formal")
        if cfg["smoke_requests"]:
            smoke = [read_json(folder / "smoke" / f"{i:04d}.json") for i in range(cfg["smoke_requests"])]
            verify_rows(smoke, source, "smoke")
        counts = {key: sum(row["timing_counts"][key] for row in rows) for key in COUNTERS}
        for bit, key in enumerate(COUNTERS):
            if counts[key] and not cfg["timing_nodes"] & (1 << bit):
                raise ValueError(f"{arm} recorded work from a disabled timing node")
        values = base.tables.statistics(rows)
        values.update({key: fmean(row[key] for row in rows) for key in count_fields})
        values.update(copy_count=values["decode_demand_copies"] + values["decode_prefetch_copies"],
                      timing_counts=counts, peak_sample_bytes=proof["peak_sample_bytes"],
                      reserved_peak_bytes=final["reserved_peak_bytes"], setup_ms=final["setup_ms"])
        metrics[arm] = values
        for row in rows:
            by_request.append(dict(arm=arm, request_id=row["id"], category=row["category"],
                                   decode_steps=row["decode_steps"], request_ms=row["request_ms"],
                                   decode_ms_per_token=row["decode_ms"] / row["decode_steps"],
                                   **{key: row[key] for key in count_fields}, **row["timing_counts"]))
        parent = root / arm
        for path in (parent / "config.json", parent / "measurement.json",
                     root / "owners" / (base.tables.label(arm) + ".json")):
            files[str(path.relative_to(root))] = sha_file(path)
        files.update({str(Path(arm) / key): value for key, value in proof["files"].items()})

    control = outputs["control"]
    comparisons = {}
    for arm, rows in outputs.items():
        comparisons[arm] = {
            "decode_ms_per_token": paired_delta(
                [r["decode_ms"] / r["decode_steps"] for r in control],
                [r["decode_ms"] / r["decode_steps"] for r in rows]),
            "request_ms": paired_delta([r["request_ms"] for r in control], [r["request_ms"] for r in rows]),
        }
    historical_lru = read_json(demand.ROOT / "report/metrics.json")["measured"]["decode_ms_per_token"]
    path = root / "report"
    path.mkdir(exist_ok=True)
    atomic_json(path / "metrics.json", dict(metrics=metrics, paired_delta_vs_control=comparisons,
                native_binary_sha256=binary_hash, historical_lru_ms_per_token=historical_lru,
                bootstrap=dict(seed=17, resamples=2000, unit="paired request"), timing_probes=False))
    base.tables.csv_table(path / "by_request.csv", by_request)
    base.tables.csv_table(path / "summary.csv", [
        dict(arm=arm, **{k: v for k, v in values.items() if k != "timing_counts"},
             **values["timing_counts"], **comparisons[arm]["decode_ms_per_token"])
        for arm, values in metrics.items()
    ])

    lines = [
        "# FineMoE 428 槽预取调度对照", "",
        "五组各运行同序 WildChat 80 题一次。13 GB 显存采样预算。每组冷启动一次，保留跨请求缓存。"
        "使用同一模型、残差预测器、分层容量和第六名准入规则。正式计时关闭逐层探针。"
        "当前预取和三项合并各额外核对两题短测。", "",
        "| 策略 | Decode ms/Token | 相对当前预取差值与 95% 区间 | 完整请求秒 | 按需复制/题 | 预取复制/题 | 合计/题 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, values in metrics.items():
        delta = comparisons[arm]["decode_ms_per_token"]
        interval = f"{delta['per_request']:+.3f} [{delta['lower95']:+.3f}, {delta['upper95']:+.3f}]"
        lines.append(f"| {LABELS[arm]} | {values['decode_ms_per_token']:.3f} | {interval} |"
                     f" {values['full_request_ms'] / 1000:.3f} | {values['decode_demand_copies']:.1f} |"
                     f" {values['decode_prefetch_copies']:.1f} | {values['copy_count']:.1f} |")
    lines += [
        "", "真实缺失优先从原生调度收到真实专家集合时开始保护，直到该批缺失均提交。"
        "通道空闲规则读取已有复制完成事件。Gate 入口规则复用模型的层进度，并在提交前再次检查。"
        "已交给 CUDA 的复制正常结束。", "",
        "| 策略 | 真实需求尚待提交 | 通道尚忙 | Gate 已到达 | 采样峰值 GB |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, values in metrics.items():
        counts = values["timing_counts"]
        lines.append(f"| {LABELS[arm]} | {counts[COUNTERS[0]]:,} | {counts[COUNTERS[1]]:,} |"
                     f" {counts[COUNTERS[2]]:,} | {values['peak_sample_bytes'] / 1e9:.3f} |")
    best = min(metrics, key=lambda arm: metrics[arm]["decode_ms_per_token"])
    lines += [
        "", "前两列是准入重试次数，可能重复检查同一专家。Gate 已到达统计原生提交检查拦下的过期候选。",
        f"本轮均值最低的是**{LABELS[best]}**。五组的预测排序、原生专家、生成 Token 与停止原因均逐题一致，"
        f"Recall@6 为 {metrics['control']['recall']:.2f}%。",
        f"此前同布局按需 LRU 为 {historical_lru:.3f} ms/Token，取自历史单轮。"
        "区间按请求配对重采样，描述本批输入差异。各组仅测一轮，整轮运行波动未纳入区间。", "",
    ]
    (path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    files.update({str(p.relative_to(root)): sha_file(p) for p in path.iterdir()})
    return files
