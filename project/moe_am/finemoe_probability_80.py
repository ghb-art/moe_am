"""Time the latest probability-eviction method on FineMoE, one 80-prompt stream."""

from functools import partial
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import finemoe_probability_native as native
from . import finemoe_rank6_80 as prior
from . import shifted_probability_eviction_80 as latest
from .common import atomic_json, digest, read_json, sha_file
from .layer_lru_13g_cache import LAYER_SLOT_COUNTS


ENTRY = "moe_am.finemoe_probability_80"
UNIT = "moe-finemoe-probability-13g-80-v2"
ROOT = prior.ROOT.with_name("deepseek_finemoe_probability_13g_80_v2")
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
ARM = "finemoe_probability"
DIRECTORY = ROOT / ARM
STAGE = prior.base.tables.label(ARM)
rebind = prior.short.rebind
base = prior.base
budget = partial(base.stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(base.publish, ROOT=ROOT)
run_stage = _derive(prior.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))


def validate_policy(cfg):
    prior.validate_policy(cfg)
    if cfg["layer_slots"] != {str(k): v for k, v in LAYER_SLOT_COUNTS.items()}:
        raise ValueError("The native arena must use the original 256 layer-local expert slots")


def configuration():
    cfg = prior.configuration()
    complete_path = latest.ROOT / "complete.json"
    complete = read_json(complete_path)
    if not complete["passed"] or complete["requests_per_policy"] != 80:
        raise ValueError("Expected the sealed probability-eviction run")
    prior.checked_outputs(latest.ROOT, complete["files"])
    ref_cfg = read_json(latest.ROOT / "config.json")
    case = ref_cfg["cases"][latest.prior.FORMAT]
    if (cfg["request_ids"] != case["ids"] or cfg["input_sha256"] != case["rows_sha256"]
            or any(cfg[a] != ref_cfg[b] for a, b in (("groups", "shifted_groups"),
                  ("caps", "shifted_caps"), ("predictor", "predictor"),
                  ("rank6_score", "rank6_score"), ("model_revision", "model_revision")))):
        raise ValueError("The migration differs from the current 80-request predictor or workload")
    reference = prior.DIRECTORY / "measurement.json"
    old = read_json(reference)
    if not old["passed"] or old["binding"] != digest(read_json(prior.DIRECTORY / "config.json")):
        raise ValueError("Expected the sealed same-engine route reference")
    prior.checked_outputs(prior.DIRECTORY, old["files"])
    audit = read_json(latest.AUDIT)
    if not audit["passed"]:
        raise ValueError("The original probability handoff audit is missing")
    prior.checked_outputs(latest.NATIVE, audit["files"])
    sources = {**cfg["source_sha256"], **ref_cfg["sources"]}
    for name in (Path(__file__).name, "finemoe_probability_native.py", "finemoe_probability_runtime.py"):
        sources[name] = sha_file(base.SOURCES / name)
    prior.checked_outputs(base.SOURCES, sources)
    artifacts = {**cfg["artifacts"], **{str(p): sha_file(p) for p in
        (complete_path, latest.AUDIT, reference, latest.ROOT / "report/metrics.json")}}
    cfg.update(engine=ARM, layer_slots=case["layer_slots"], source_sha256=sources, artifacts=artifacts,
               fine_reference_attempt=old["attempt"], score_adapter="full FP32 probabilities, no bins",
               provenance="FineMoE native dispatch and expert graphs, original 256-slot layer layout")
    validate_policy(cfg)
    return cfg


def verify_request(row, phase, index, cfg):
    path = Path(cfg["fine_reference_attempt"]) / phase / f"{index:04d}.json"
    reference = read_json(path)
    fields = ("id", "input_ids_sha256", "generated_ids", "stop_reason", "decode_steps",
              "native_ids", "ranked_ids", "recall", "exact")
    if digest([row[key] for key in fields]) != digest([reference[key] for key in fields]):
        raise ValueError(f"The new cache policy changed the archived FineMoE execution at {phase}/{index}")
    row["fine_reference_verified"] = True
    if phase == "smoke":
        row["native_smoke_verified"] = True


worker = rebind(base.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish, copies=native)
run_engine = _derive(base.run_engine, (
    ("    verify_layout(", "    validate_policy(cfg)\n    verify_layout("),
    ("    from .finemoe_residual_runtime import FineMoEResidual",
     "    from .finemoe_probability_runtime import FineMoEProbability as FineMoEResidual"),
    ("        control = []\n"
     "        if args.smoke:\n"
     "            engine.enabled = False\n"
     "            for row in selected:\n"
     "                guard()\n"
     "                item = measure(engine, row, 9)\n"
     "                control.append(dict(item, **engine.summarize(item['decode_steps'])))\n"
     "            engine.cache.clear()\n"
     "            engine.enabled = True\n",
     "        phase = 'smoke' if args.smoke else 'formal'\n"),
    ("            if args.smoke:\n"
     "                fields = ('generated_ids', 'stop_reason', 'decode_steps', 'native_ids')\n"
     "                if any(item[k] != control[index][k] for k in fields):\n"
     "                    raise ValueError(f'Prediction altered the real FineMoE execution: {row[\"id\"]}')\n"
     "                item['native_smoke_verified'] = True\n",
     "            verify_request(item, phase, index, cfg)\n"),
), ARM=ARM, copies=native, budget=budget, validate_policy=validate_policy, verify_request=verify_request)


def report(cfg):
    expected = base.baseline.load_cohort(cfg)
    accepted = rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=ROOT))
    rows, proof, final = accepted(ARM, expected)
    if (final["settings"]["layer_slots"] != cfg["layer_slots"]
            or final["settings"]["capacity"] != cfg["expert_slots"]
            or final["settings"]["weight_bytes"] != cfg["expert_slot_bytes"]
            or not all(row["fine_reference_verified"] for row in rows)):
        raise ValueError("The finished run did not use the original layer quotas or route reference")
    evictions = sum(row["probability_evictions"] for row in rows)
    if not evictions:
        raise ValueError("No probability-based replacement was executed")
    means = base.tables.statistics(rows)
    fields = ("recall", "decode_demand_copies", "decode_prefetch_copies", "decode_copy_bytes")
    means.update({key: fmean(row[key] for row in rows) for key in fields})
    means.update(peak_sample_bytes=proof["peak_sample_bytes"], probability_evictions=evictions)
    source = read_json(latest.ROOT / "report/metrics.json")["means"]["probability"]
    source_rows = [read_json(latest.DIRECTORY / "probability" / "timing" / f"{i:03d}.json")
                   for i in range(len(rows))]
    matches = sum(a["generated_ids"] == b["generated_ids"] and a["stop_reason"] == b["stop_reason"]
                  for a, b in zip(rows, source_rows, strict=True))
    path = ROOT / "report"
    path.mkdir(exist_ok=True)
    atomic_json(path / "metrics.json", dict(measured=means, historical_original_engine=source,
                same_generation_as_original_engine=matches, identical_finemoe_routes_and_forecasts=True,
                settings=final["settings"], formal_groups=1))
    base.tables.csv_table(path / "by_request.csv", [
        dict(request_id=r["id"], category=r["category"], decode_steps=r["decode_steps"],
             decode_ms_per_token=r["decode_ms"] / r["decode_steps"] if r["decode_steps"] else None,
             request_ms=r["request_ms"], probability_evictions=r["probability_evictions"],
             **{key: r[key] for key in fields}) for r in rows])
    lines = [
        "# 直接按概率换出迁移到 FineMoE", "",
        "本轮只正式计时这一组，按原顺序运行 80 题。13 GB 显存采样预算，256 个固定分层槽。"
        "真实 Gate、专家 CUDA Graph、复制流和 FineMoE 调度沿用既有适配。"
        "预取腾槽优先换出同层最低预测概率，分数相同按 LRU，按需腾槽用分层 LRU。", "",
        "| Decode ms/Token | 完整请求秒 | 按需复制/题 | 预取复制/题 | Recall@6 | 显存采样峰值 GB |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {means['decode_ms_per_token']:.3f} | {means['full_request_ms']/1000:.3f} | "
        f"{means['decode_demand_copies']:.1f} | {means['decode_prefetch_copies']:.1f} | "
        f"{means['recall']:.2f}% | {means['peak_sample_bytes']/1e9:.3f} |", "",
        f"真实执行了 {evictions:,} 次按完整概率选择的换出。与历史 FineMoE 逐题核对了真实路由、生成及预测顺序。",
        f"历史原引擎同序 80 题为 {source['decode_ms_per_token']:.3f} ms/Token。"
        f"跨引擎生成与停止原因一致 {matches}/80 题。本轮正式计时采用单组单轮。", "",
    ]
    (path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return {str(p.relative_to(ROOT)): sha_file(p) for p in path.iterdir()}


launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
run = _derive(base.run, (("policy='author_runtime_residual'", "policy='author_runtime_probability_local_lru'"),),
              configuration=configuration, budget=budget, ROOT=ROOT, DIRECTORY=DIRECTORY,
              EXECUTION=EXECUTION, STAGE=STAGE, ARM=ARM, publish=publish, run_stage=run_stage,
              report=report, launch=launch)
status = rebind(base.status, ROOT=ROOT)
main = rebind(base.main, worker=worker, run_engine=run_engine, run=run, report=report,
              configuration=configuration, DIRECTORY=DIRECTORY, launch=launch, status=status, budget=budget)


if __name__ == "__main__":
    main()
