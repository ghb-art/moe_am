"""Run the probability-based FineMoE prefetch policy with 428 layer-local slots."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_13g_slot_boundary as boundary
from . import finemoe_probability_80 as direct
from .common import atomic_json, digest, read_json, sha_file
from .finemoe_residual_copies import replace_once


ENTRY = "moe_am.finemoe_probability_428_80"
UNIT = "moe-finemoe-probability-428-13g-80-v2"
ROOT = direct.ROOT.with_name("deepseek_finemoe_probability_428_13g_80_v2")
EXECUTION = direct.EXECUTION.with_name(ROOT.name)
ARM = "finemoe_probability_428"
DIRECTORY = ROOT / ARM
EXPERT_SLOTS = 428
EXPERT_BYTES = 17_301_504
WIDTH, EXTRA = divmod(EXPERT_SLOTS, 26)
LAYER_SLOTS = {layer: WIDTH + (layer <= EXTRA) for layer in range(1, 27)}
STAGE = direct.base.tables.label(ARM)
base = direct.base
rebind = direct.rebind
budget = partial(base.stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(base.publish, ROOT=ROOT)
run_stage = _derive(direct.prior.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))


def instrument(name, source):
    source = direct.native.instrument(name, source)
    if name == "cache.cpp":
        source = replace_once(source, "destinations.size() != 256", f"destinations.size() != {EXPERT_SLOTS}")
        source = replace_once(source, "64 experts and 256 slots", f"64 experts and {EXPERT_SLOTS} slots")
        source = replace_once(source, "std::min(layer, 22) * 10 + std::max(0, layer - 22) * 9",
                              f"std::min(layer, {EXTRA}) * {WIDTH + 1} + std::max(0, layer - {EXTRA}) * {WIDTH}")
        source = replace_once(source, "(layer < 22 ? 10 : 9)", f"(layer < {EXTRA} ? {WIDTH + 1} : {WIDTH})")
    return source


native = SimpleNamespace(build=_derive(direct.native.rank6.counters.build, (), instrument=instrument),
                         install=direct.native.install)

validate_rank6 = _derive(direct.prior.validate_policy, (
    ("cfg['expert_slots'] != 256 or cfg['expert_slot_bytes'] != 4_429_185_024",
     "cfg['expert_slots'] != SLOTS or cfg['expert_slot_bytes'] != PAYLOAD"),
    ('256-slot, 13 GB', '428-slot, 13 GB'),
), SLOTS=EXPERT_SLOTS, PAYLOAD=EXPERT_SLOTS * EXPERT_BYTES)


def validate_policy(cfg):
    validate_rank6(cfg)
    if cfg["layer_slots"] != {str(k): v for k, v in LAYER_SLOTS.items()}:
        raise ValueError("The 428-slot geometry differs from the audited per-layer quotas")


def configuration():
    cfg = direct.configuration()
    layout_path = boundary.DIRECTORY / "config.json"
    layout = read_json(layout_path)
    case = layout["cases"][boundary.FORMAT]
    layout_proof_path = boundary.DIRECTORY / "measurement.json"
    layout_proof = read_json(layout_proof_path)
    if not layout_proof["passed"] or layout_proof["binding"] != digest(layout):
        raise ValueError("The prior 428-slot footprint is not verified")
    direct.prior.checked_outputs(boundary.DIRECTORY, layout_proof["files"])

    reference_config = direct.DIRECTORY / "config.json"
    reference = direct.DIRECTORY / "measurement.json"
    proof = read_json(reference)
    archived = direct.ROOT / "complete.json"
    complete = read_json(archived)
    if (not complete["passed"] or complete["requests"] != 80 or not proof["passed"]
            or proof["binding"] != digest(cfg) or read_json(reference_config) != cfg):
        raise ValueError("Expected the sealed 256-slot probability-eviction run on the same engine")
    direct.prior.checked_outputs(direct.ROOT, complete["files"])
    direct.prior.checked_outputs(direct.DIRECTORY, proof["files"])
    report_path = direct.ROOT / "report/metrics.json"
    for path in (layout_path, layout_proof_path, reference_config, reference, archived, report_path):
        cfg["artifacts"][str(path)] = sha_file(path)
    cfg["source_sha256"][Path(__file__).name] = sha_file(Path(__file__))
    cfg.update(engine=ARM, expert_slots=case["expert_slots"], layer_slots=case["layer_slots"],
               expert_slot_bytes=case["expert_slots"] * EXPERT_BYTES,
               fine_reference_attempt=proof["attempt"],
               provenance="FineMoE native dispatch and expert graphs, 428-slot layer layout")
    if any(case[key] != cfg[key] for key in ("allocator_bytes", "gpu_sample_bytes")):
        raise ValueError("The GPU sampling or allocator cap differs from the 428-slot reference")
    validate_policy(cfg)
    return cfg


worker = rebind(base.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish, copies=native)


def run_engine(args):
    with ExitStack() as stack:
        def install(path):
            module = native.install(path)
            from . import finemoe_probability_runtime as runtime

            stack.enter_context(patch.object(runtime, "LAYER_SLOT_COUNTS", LAYER_SLOTS))
            return module

        engine = rebind(direct.run_engine, ARM=ARM, copies=SimpleNamespace(install=install),
                        budget=budget, validate_policy=validate_policy)
        engine(args)


def report(cfg):
    expected = base.baseline.load_cohort(cfg)
    accepted = rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=ROOT))
    rows, proof, final = accepted(ARM, expected)
    settings = final["settings"]
    if (settings["capacity"] != EXPERT_SLOTS or settings["layer_slots"] != cfg["layer_slots"]
            or settings["weight_bytes"] != cfg["expert_slot_bytes"]
            or not all(r["fine_reference_verified"] for r in rows)):
        raise ValueError("The formal run changed the 428-slot layout or reference")
    fields = ("recall", "decode_demand_copies", "decode_prefetch_copies", "decode_copy_bytes")
    values = base.tables.statistics(rows)
    values.update({key: fmean(r[key] for r in rows) for key in fields})
    values.update(peak_sample_bytes=proof["peak_sample_bytes"], setup_ms=final["setup_ms"],
                  reserved_peak_bytes=final["reserved_peak_bytes"],
                  probability_evictions=sum(r["probability_evictions"] for r in rows))
    if not values["probability_evictions"] or values["reserved_peak_bytes"] > cfg["allocator_bytes"]:
        raise ValueError("No probability eviction was exercised or the allocator budget was exceeded")
    reference = read_json(direct.ROOT / "report/metrics.json")["measured"]
    path = ROOT / "report"
    path.mkdir(exist_ok=True)
    atomic_json(path / "metrics.json", dict(measured=values, historical_256=reference, settings=settings,
                formal_groups=1, matched_generation_and_routes=len(rows)))
    base.tables.csv_table(path / "by_request.csv", [
        dict(request_id=r["id"], category=r["category"], decode_steps=r["decode_steps"],
             decode_ms_per_token=r["decode_ms"] / r["decode_steps"] if r["decode_steps"] else None,
             request_ms=r["request_ms"], probability_evictions=r["probability_evictions"],
             **{key: r[key] for key in fields}) for r in rows])
    lines = ["# FineMoE 428 槽 · 按概率换出", "",
             "本轮只正式计时同序 80 题的新容量组。物理第 1–12 层各 17 槽，第 13–26 层各 16 槽。"
             "保留八组残差预测、0.20 ms 动态预取、预取按概率选换出对象、同分按 LRU、按需分层 LRU。", "",
             "| 容量 | Decode ms/Token | 完整请求秒 | 按需复制/题 | 预取复制/题 | Recall@6 | 显存采样峰值 GB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, metrics in (("256 槽历史结果", reference), ("428 槽本轮实测", values)):
        lines.append(f"| {label} | {metrics['decode_ms_per_token']:.3f} | {metrics['full_request_ms']/1000:.3f} | "
                     f"{metrics['decode_demand_copies']:.1f} | {metrics['decode_prefetch_copies']:.1f} | "
                     f"{metrics['recall']:.2f}% | {metrics['peak_sample_bytes']/1e9:.3f} |")
    lines += ["", f"真实执行 {values['probability_evictions']:,} 次按概率换出。"
              "与 256 槽存档的生成、原生路由和预测排序逐题一致。256 槽速度来自历史单轮。", ""]
    (path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return {str(p.relative_to(ROOT)): sha_file(p) for p in path.iterdir()}


launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
run = _derive(base.run, (("policy='author_runtime_residual'", "policy='author_runtime_probability_428'"),),
              configuration=configuration, budget=budget, ROOT=ROOT, DIRECTORY=DIRECTORY,
              EXECUTION=EXECUTION, STAGE=STAGE, ARM=ARM, publish=publish, run_stage=run_stage,
              report=report, launch=launch)
status = rebind(base.status, ROOT=ROOT)
main = rebind(base.main, worker=worker, run_engine=run_engine, run=run, report=report,
              configuration=configuration, DIRECTORY=DIRECTORY, launch=launch, status=status, budget=budget)


if __name__ == "__main__":
    main()
