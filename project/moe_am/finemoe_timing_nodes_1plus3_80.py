"""Time demand priority plus Gate expiry on the frozen FineMoE 80 prompts."""

from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import finemoe_timing_nodes_80 as previous
from .common import atomic_json, digest, read_json, sha_file
from .finemoe_timing_nodes_report import LABELS, paired_delta, verify_rows


ENTRY = "moe_am.finemoe_timing_nodes_1plus3_80"
UNIT = "moe-finemoe-timing-nodes-1plus3-428-80-v1"
ROOT = previous.ROOT.with_name("deepseek_finemoe_timing_nodes_1plus3_428_80_v1")
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ARM = "demand_gate"
MASK = previous.native.DEMAND_BATCH | previous.native.GATE_CUTOFF
ARMS = {ARM: MASK}
base, checked, rebind = previous.base, previous.checked, previous.rebind
budget = rebind(previous.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(previous.publish, ROOT=ROOT)
status = rebind(previous.status, ROOT=ROOT)
launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
worker = rebind(previous.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish)
run_engine = rebind(previous.run_engine, ARMS=ARMS, budget=budget)


def configuration():
    seal_path = previous.ROOT / "complete.json"
    seal = read_json(seal_path)
    if seal["passed"] is not True or seal["requests_per_policy"] != 80:
        raise ValueError("The five timing-node reference runs must be complete")
    checked(previous.ROOT, seal["files"])
    control_path = previous.ROOT / "control/config.json"
    cfg = previous.configuration()["control"]
    if cfg != read_json(control_path):
        raise ValueError("The frozen 80-prompt configuration changed")
    source = Path(__file__)
    cfg["source_sha256"][source.name] = sha_file(source)
    cfg["artifacts"].update({str(p): sha_file(p) for p in (seal_path, control_path)})
    return {ARM: dict(cfg, engine=ARM, timing_nodes=MASK, smoke_requests=0)}


def decode_times(rows):
    return [row["decode_ms"] / row["decode_steps"] for row in rows]


def report(cfgs):
    cfg = cfgs[ARM]
    cohort = base.baseline.load_cohort(cfg)
    accepted = rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=ROOT))
    rows, proof, final = accepted(ARM, cohort)
    settings = final["settings"]
    if (proof["binding"] != digest(cfg) or settings["timing_nodes"] != MASK
            or settings["timing_probes"] is not False or settings["capacity"] != cfg["expert_slots"]
            or settings["layer_slots"] != cfg["layer_slots"]
            or settings["weight_bytes"] != cfg["expert_slot_bytes"]
            or final["reserved_peak_bytes"] > cfg["allocator_bytes"]):
        raise ValueError("The 1+3 run deviated from the fixed timing policy or slot geometry")
    verify_rows(rows, Path(cfg["fine_reference_attempt"]), "formal")
    counts = {key: sum(row["timing_counts"][key] for row in rows) for key in previous.native.COUNTERS}
    if any(row["timing_counts"]["copy_tail_busy"] != 0 for row in rows):
        raise ValueError("The disabled copy-tail node recorded work")

    reference = read_json(previous.ROOT / "report/metrics.json")
    native = Path(proof["attempt"]) / "native"
    build = read_json(native / "build.json")
    checked(native, build["files"])
    binary = next(value for name, value in build["files"].items() if name.endswith(".so"))
    if binary != reference["native_binary_sha256"]:
        raise ValueError("The native cache binary differed from the five reference runs")

    fields = ("decode_demand_copies", "decode_prefetch_copies", "decode_copy_bytes", "recall",
              "exact", "prefill_ms", "drain_ms")
    values = base.tables.statistics(rows)
    values.update({key: fmean(row[key] for row in rows) for key in fields})
    values.update(copy_count=values["decode_demand_copies"] + values["decode_prefetch_copies"],
                  timing_counts=counts, peak_sample_bytes=proof["peak_sample_bytes"],
                  reserved_peak_bytes=final["reserved_peak_bytes"], setup_ms=final["setup_ms"])
    read_reference = rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=previous.ROOT))
    times = decode_times(rows)
    comparisons = {}
    for arm in LABELS:
        old, _, _ = read_reference(arm, cohort)
        comparisons[arm] = paired_delta(decode_times(old), times)

    path = ROOT / "report"
    path.mkdir(exist_ok=True)
    atomic_json(path / "metrics.json", dict(measured=values, historical=reference["metrics"],
                paired_decode_delta_vs_historical=comparisons, native_binary_sha256=binary, mask=MASK,
                bootstrap=dict(seed=17, resamples=2000, unit="paired request")))
    base.tables.csv_table(path / "by_request.csv", [
        dict(request_id=row["id"], category=row["category"], decode_steps=row["decode_steps"],
             request_ms=row["request_ms"], decode_ms_per_token=time,
             **{key: row[key] for key in fields}, **row["timing_counts"])
        for row, time in zip(rows, times, strict=True)
    ])
    lines = [
        "# FineMoE 真实缺失优先＋Gate 入口取消过期", "",
        "本轮仅正式计时 1＋3，在 FineMoE 上运行同序 WildChat 80 题。"
        "显存采样预算为 13 GB，使用 428 个分层专家槽，保留跨请求缓存。"
        "启用真实缺失优先和 Gate 入口取消过期，关闭等待搬运通道空闲及逐层探针。", "",
        "| 策略 | Decode ms/Token | 请求秒 | 按需复制/题 | 预取复制/题 | 总复制/题 | 1＋3 的 decode 差值与 95% 区间 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in (*LABELS, ARM):
        measured = values if arm == ARM else reference["metrics"][arm]
        label = "1＋3 本轮" if arm == ARM else LABELS[arm] + "（上一轮）"
        interval = "—"
        if arm in comparisons:
            delta = comparisons[arm]
            interval = f"{delta['per_request']:+.3f} [{delta['lower95']:+.3f}, {delta['upper95']:+.3f}]"
        lines.append(f"| {label} | {measured['decode_ms_per_token']:.3f} | {measured['full_request_ms'] / 1000:.3f} |"
                     f" {measured['decode_demand_copies']:.1f} | {measured['decode_prefetch_copies']:.1f} |"
                     f" {measured['copy_count']:.1f} | {interval} |")
    lines += [
        "", f"80 题的预测排序、原生路由、生成 Token 和停止原因均通过对照校验。"
        f"Recall@6 为 {values['recall']:.2f}%，显存采样峰值为 {values['peak_sample_bytes'] / 1e9:.3f} GB。",
        f"因真实缺失待提交而暂缓 {counts['demand_batch_busy']:,} 次，拦下过期预取尝试 {counts['gate_expired']:,} 次，"
        "等待通道空闲的节点计数为零。暂缓可能重复统计同一候选。",
        "上一轮数据来自同序请求的独立运行。区间按请求配对重采样，描述本批请求的差异。"
        "每组仅运行一次，运行间波动仍未知。", "",
    ]
    (path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    parent = ROOT / ARM
    files = (parent / "config.json", parent / "measurement.json",
             ROOT / "owners" / (base.tables.label(ARM) + ".json"), ROOT / "REPRODUCE.txt", *path.iterdir())
    return {**{str(p.relative_to(ROOT)): sha_file(p) for p in files},
            **{str(Path(ARM) / key): value for key, value in proof["files"].items()}}


run = _derive(previous.run, (
    ('for name in cfgs["control"]["source_sha256"]:', 'for name in cfgs[ARM]["source_sha256"]:'),
    ('checked(snapshot, cfgs["control"]["source_sha256"])', 'checked(snapshot, cfgs[ARM]["source_sha256"])'),
), ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION, ARM=ARM, ARMS=ARMS, configuration=configuration,
    budget=budget, publish=publish, report=report, launch=launch)
main = rebind(previous.main, ROOT=ROOT, run=run, report=report, configuration=configuration,
              launch=launch, status=status, budget=budget, worker=worker, run_engine=run_engine)


if __name__ == "__main__":
    main()
