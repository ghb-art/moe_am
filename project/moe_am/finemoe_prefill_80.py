"""Compare prompt expert grouping and exact next-expert lookahead on WildChat 80."""

from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
import fcntl
from pathlib import Path
import shlex
import shutil
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import six_method_ttft_80 as previous
from .common import atomic_json, digest, now, read_json, sha_file
from .finemoe_eviction_history_80 import paired_delta
from .finemoe_prefill import prefill_forward
from .finemoe_timing_nodes_report import verify_rows


ENTRY = "moe_am.finemoe_prefill_80"
UNIT = "moe-finemoe-prefill-428-80-v1"
ROOT = previous.ROOT.with_name("deepseek_finemoe_prefill_428_80_v1")
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
SOURCE = previous.SOURCE
REFERENCE = previous.ours.ARM
FROZEN_RUNNER = "finemoe_timing_nodes_1plus3_80.py"
LABELS = {"control": "原版 1＋3", "grouped": "真实路由分组", "grouped_next": "分组＋真实下一专家提前搬运"}
NAMES = (Path(__file__).name, "finemoe_prefill.py")

budget = previous.rebind(previous.budget, ROOT=ROOT, EXECUTION=EXECUTION)
launch = previous.rebind(previous.launch, UNIT=UNIT, ENTRY=ENTRY)
publish = previous.rebind(previous.publish, ROOT=ROOT)
stage = _derive(previous.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, budget=budget)
read_measurement = previous.rebind(previous.read_measurement, ROOT=ROOT)


def configurations():
    original = read_json(previous.ROOT / REFERENCE / "config.json")
    old_seal = read_json(previous.ROOT / "complete.json")
    if old_seal["passed"] is not True or old_seal["requests_per_method"] != 80:
        raise ValueError("The original 80-request TTFT measurement is required")
    previous.checked_outputs(previous.ROOT, old_seal["files"])
    cohort = previous.baseline.load_cohort(original)
    previous.read_measurement(REFERENCE, original, cohort)
    sources = {**original["source_sha256"], **{name: sha_file(SOURCE / name) for name in NAMES},
               "token_endpoint_timing.py": sha_file(SOURCE / "token_endpoint_timing.py")}
    cfgs = {arm: dict(original, engine=arm, prefill_mode=arm, source_sha256=sources,
                      smoke_requests=0 if arm == "control" else 2) for arm in LABELS}
    previous.sources_for(REFERENCE, cfgs["control"])
    return cfgs, cohort


def frozen_runner():
    return previous.archived_module(REFERENCE, FROZEN_RUNNER)


def worker(job):
    frozen = frozen_runner()
    base = SimpleNamespace(SOURCES=EXECUTION / "source", ports=frozen.base.ports,
                           baseline=frozen.base.baseline)
    previous.rebind(frozen.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish, base=base,
                    native=SimpleNamespace(build=previous.restore_binary))(job)


def engine(args):
    cfg = read_json(args.config)
    arm = cfg["engine"]
    if arm not in LABELS or cfg["prefill_mode"] != arm:
        raise ValueError("Unexpected prefill mode")
    previous.checked_outputs(SOURCE, {name: value for name, value in cfg["source_sha256"].items()
                                      if name != FROZEN_RUNNER})
    frozen = frozen_runner()
    direct = frozen.previous.reference.direct
    measure = previous.timed_measure(direct.run_engine.__globals__["measure"])
    with ExitStack() as stack:
        def install(path):
            extension = frozen.previous.native.install(path)
            if arm != "control":
                from .finemoe_residual_runtime import ResidualLayer, author

                forward = prefill_forward(author.DeepSeekMoE.forward, lookahead=arm == "grouped_next")
                stack.enter_context(patch.object(ResidualLayer, "forward", forward))
            return extension

        run = previous.rebind(frozen.run_engine, ARMS={arm: frozen.MASK}, budget=budget,
                              native=SimpleNamespace(install=install))
        stack.enter_context(previous.hf_endpoints())
        stack.enter_context(patch.object(direct, "run_engine", previous.rebind(direct.run_engine, measure=measure)))
        run(args)


def checked_rows(arm, cfg, cohort):
    rows, proof = read_measurement(arm, cfg, cohort)
    folder = Path(proof["attempt"])
    source = Path(cfg["fine_reference_attempt"])
    verify_rows(rows, source, "formal")
    if cfg["smoke_requests"]:
        smoke = [read_json(folder / "smoke" / f"{index:04d}.json") for index in range(cfg["smoke_requests"])]
        verify_rows(smoke, source, "smoke")
    final = read_json(folder / "formal" / "complete.json")
    saved = final["settings"]
    if (saved["capacity"] != cfg["expert_slots"] or saved["layer_slots"] != cfg["layer_slots"]
            or saved["weight_bytes"] != cfg["expert_slot_bytes"] or saved["timing_nodes"] != cfg["timing_nodes"]
            or saved["timing_probes"] or final["reserved_peak_bytes"] > cfg["allocator_bytes"]):
        raise ValueError("The measured model differs from the fixed decode setup")
    if any(row["prefill_demand_copies"] < 0 for row in rows):
        raise ValueError("Invalid prompt copy accounting")
    return rows, proof


def measurements(rows, peak):
    metrics = {name: previous.latency([row[name] for row in rows if row[name] is not None])
               for name in ("ttft_ms", "tpot_ms", "request_ms")}
    metrics["copies"] = {key: fmean(row[key] for row in rows) for key in
                         ("prefill_demand_copies", "decode_demand_copies", "decode_prefetch_copies")}
    metrics["decode_ms_per_token"] = previous.latency([row["decode_ms"] / row["decode_steps"]
                                                       for row in rows if row["decode_steps"]])
    metrics["peak_sample_bytes"] = peak
    return metrics


def compare(baseline, trial):
    pairs = list(zip(baseline, trial, strict=True))
    same = ("generated_ids", "stop_reason", "native_ids_sha256", "ranked_ids_sha256")
    if any(any(old[key] != new[key] for key in same) for old, new in pairs):
        raise ValueError("The optimized prompt path changed generation, routing or forecast IDs")
    result = {}
    for key in ("ttft_ms", "tpot_ms", "request_ms"):
        values = [(old[key], new[key]) for old, new in pairs if old[key] is not None and new[key] is not None]
        result[key] = paired_delta(*zip(*values, strict=True))
    decode = [(old["decode_ms"] / old["decode_steps"], new["decode_ms"] / new["decode_steps"])
              for old, new in pairs if old["decode_steps"]]
    result["decode_ms_per_token"] = paired_delta(*zip(*decode, strict=True))
    return result


def report(cfgs, cohort):
    data, metrics, records = {}, {}, []
    for arm, cfg in cfgs.items():
        rows, proof = checked_rows(arm, cfg, cohort)
        data[arm] = rows
        metrics[arm] = measurements(rows, proof["peak_sample_bytes"])
        records.extend({"method": arm, "request_id": row["id"], "input_tokens": len(item["input_ids"]),
                        "decode_steps": row["decode_steps"], "decode_ms": row["decode_ms"],
                        **{name: row[name] for name in ("ttft_ms", "tpot_ms", "request_ms", "prefill_demand_copies",
                                                       "decode_demand_copies", "decode_prefetch_copies")}}
                       for row, item in zip(rows, cohort, strict=True))
    changes = {arm: compare(data["control"], rows) for arm, rows in data.items() if arm != "control"}
    eligible = [arm for arm, change in changes.items() if change["ttft_ms"]["upper95"] < 0
                and all(change[key]["upper95"] <= 0 for key in ("tpot_ms", "decode_ms_per_token"))]
    choice = min(eligible, key=lambda arm: metrics[arm]["ttft_ms"]["mean"], default=None)
    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    atomic_json(out / "metrics.json", dict(methods=metrics, paired_changes=changes, selected=choice,
                bootstrap=dict(seed=17, resamples=2000, unit="request")))
    previous.csv_table(out / "by_request.csv", records)
    lines = ["# DeepSeek-V2-Lite · FineMoE 428 槽 prefill 优化", "",
             "三组使用同序 WildChat 80 题、13 GB 显存采样目标和同一 FineMoE 原生缓存。"
             "多 Token prefill 复用真实 Gate 路由。分组沿用专家 ID 顺序和原始 Token 顺序。"
             "开启提前搬运时，每次额外只检查下一个真实需要的专家，调用现有在途去重和槽位保护。"
             "单 Token decode 继续使用原 1＋3 策略及残差预测。", "",
             "| 方法 | TTFT 均值 / P95 ms | TPOT 均值 / P95 ms | Decode 墙钟 ms/Token | 完整请求秒 | Prefill 复制/题 | Decode 按需 / 预取复制/题 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, result in metrics.items():
        first, decode, copies = result["ttft_ms"], result["tpot_ms"], result["copies"]
        lines.append(f"| {LABELS[arm]} | {first['mean']:.3f} / {first['p95']:.3f} |"
                     f" {decode['mean']:.3f} / {decode['p95']:.3f} | {result['decode_ms_per_token']['mean']:.3f} |"
                     f" {result['request_ms']['mean'] / 1000:.3f} |"
                     f" {copies['prefill_demand_copies']:.1f} | {copies['decode_demand_copies']:.1f} /"
                     f" {copies['decode_prefetch_copies']:.1f} |")
    lines += ["", "| 相对原版 | TTFT 差值与 95% 区间 ms | TPOT 差值与 95% 区间 ms/Token | Decode 墙钟差值与 95% 区间 ms/Token |",
              "|---|---:|---:|---:|"]
    for arm, change in changes.items():
        columns = [f"{value['per_request']:+.3f} [{value['lower95']:+.3f}, {value['upper95']:+.3f}]"
                   for value in (change["ttft_ms"], change["tpot_ms"], change["decode_ms_per_token"])]
        lines.append(f"| {LABELS[arm]} | {' | '.join(columns)} |")
    lines += ["", "80 题的输出、原生专家和预测排序一致。每组计时一轮。区间为 2,000 次请求级配对重采样。",
              (f"本轮达到联合条件的首选为{LABELS[choice]}。" if choice else
               "两项改动均未达到 TTFT 明确下降且 decode 无回退的联合条件。"), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return {str(path.relative_to(ROOT)): sha_file(path) for path in out.iterdir()}


def run():
    previous.require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = ROOT / "complete.json"
        if complete.exists():
            previous.checked_outputs(ROOT, read_json(complete)["files"])
            return
        cfgs, cohort = configurations()
        budget(32 << 20)
        snapshot = EXECUTION / "source"
        snapshot.mkdir(exist_ok=True)
        signed = previous.sources_for(REFERENCE, cfgs["control"])
        for name, source in signed.items():
            if not (snapshot / name).exists():
                shutil.copyfile(source, snapshot / name)
        previous.checked_outputs(snapshot, cfgs["control"]["source_sha256"])
        (ROOT / "REPRODUCE.txt").write_text(shlex.join(launch()) + "\n", encoding="utf-8")
        for arm, cfg in cfgs.items():
            directory = ROOT / arm
            directory.mkdir(exist_ok=True)
            path = directory / "config.json"
            if path.exists() and read_json(path) != cfg:
                raise ValueError(f"{arm} configuration changed")
            if not path.exists():
                atomic_json(path, cfg)
            label = f"ttft-{arm.replace('_', '-')}"
            proof = directory / "measurement.json"
            run_stage = previous.rebind(stage, publish=partial(publish, arm))
            job = dict(stage=label, arm=arm, policy=arm, round=0, binding=digest(cfg))
            publish(arm, "waiting_for_gpu", requests=80, smoke_requests=cfg["smoke_requests"])
            try:
                run_stage(label, proof, None, gpu=True, job=job)
                checked_rows(arm, cfg, cohort)
            except BaseException as error:
                publish(arm, "interrupted", error=repr(error))
                raise
            publish(arm, "complete", requests=80, completed=80)
        files = report(cfgs, cohort)
        atomic_json(complete, dict(passed=True, requests_per_method=80, files=files, memory=budget(), at=now()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "launch", "run", "status", "worker", "engine"))
    for field in ("job", "config", "output", "lease", "model"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "worker":
        worker(args.job)
    elif args.action == "engine":
        engine(args)
    elif args.action == "audit":
        cfgs, _ = configurations()
        print({arm: digest(cfg) for arm, cfg in cfgs.items()}, budget(32 << 20))
    elif args.action == "launch":
        print(shlex.join(launch()))
    elif args.action == "run":
        run()
    else:
        print({arm: read_json(ROOT / arm / "status.json") for arm in LABELS
               if (ROOT / arm / "status.json").is_file()})


if __name__ == "__main__":
    main()
