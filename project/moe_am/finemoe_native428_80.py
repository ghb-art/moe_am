"""Time the original FineMoE activation-map runtime with 428 global slots."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import finemoe_native256_80 as reference
from .common import atomic_json, digest, read_json, sha_file


ENTRY = "moe_am.finemoe_native428_80"
UNIT = "moe-finemoe-native428-13g-80-v1"
ARM, STAGE = reference.ARM, reference.STAGE
ROOT = reference.ROOT.with_name("deepseek_finemoe_native428_13g_80_v1")
EXECUTION = reference.EXECUTION.with_name(ROOT.name)
DIRECTORY = ROOT / ARM
SLOTS, EXPERT_BYTES = 428, reference.EXPERT_BYTES
base, rebind, checked = reference.harness, reference.rebind, reference.checked_outputs
budget = partial(base.stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(base.publish, ROOT=ROOT)

COMPARISONS = {
    "native352": (reference.baseline.ROOT, ARM, "作者激活图 · 352 全局槽"),
    "native256": (reference.ROOT, ARM, "作者激活图 · 256 全局槽"),
    "demand428": (ROOT.with_name("deepseek_finemoe_demand_428_13g_80_v1"),
                  "finemoe_demand_428", "按需 LRU · 428 分层槽"),
    "residual428": (ROOT.with_name("deepseek_finemoe_timing_nodes_1plus3_428_80_v1"),
                    "demand_gate", "我们的 1＋3 · 428 分层槽"),
}
SAME_WORKLOAD = ("request_ids", "input_sha256", "requests", "max_new_tokens", "model_revision",
                 "model_index_sha256", "gpu_sample_bytes", "allocator_bytes")


def configuration():
    cfg = reference.configuration()
    if cfg != read_json(reference.DIRECTORY / "config.json"):
        raise ValueError("The archived 256-slot author configuration changed")
    source = Path(__file__)
    cfg["source_sha256"][source.name] = sha_file(source)
    for root, arm, _ in COMPARISONS.values():
        directory = root / arm
        path, proof_path = directory / "config.json", directory / "measurement.json"
        old, proof = read_json(path), read_json(proof_path)
        if (any(old[key] != cfg[key] for key in SAME_WORKLOAD)
                or proof["passed"] is not True or proof["binding"] != digest(old)):
            raise ValueError(f"Reference workload or measurement differs: {directory}")
        cfg["artifacts"].update({str(p): sha_file(p) for p in (path, proof_path)})
    return dict(cfg, expert_slots=SLOTS, expert_slot_bytes=SLOTS * EXPERT_BYTES)


worker = _derive(base.ports.worker, (
    ("'moe_am.' + cfg['module'], '--config'", f'{ENTRY!r}, "engine", "--config"'),
    ("base.child(args, folder / f'{phase}.log', env, lease, sample)",
     "base.child(args, folder / f'{phase}.log', env, lease, sample, timeout=600 if phase == 'smoke' else None)"),
    ("                raise ValueError(f'{engine} returned an incomplete {phase} receipt')",
     "                raise ValueError(f'{engine} returned an incomplete {phase} receipt')\n"
     "            verify_phase(folder, cfg, phase, result)"),
), base=SimpleNamespace(ROOT=ROOT, SOURCE=base.SOURCES, child=reference.baseline.base.child),
    publish=publish, verify_phase=reference.verify_phase)


def run_engine(args):
    from .native_finemoe_13g import DeepSeekFineMoE, torch

    cfg = read_json(args.config)
    if (torch.__version__ != "2.11.0+cu130" or cfg["expert_slots"] != SLOTS
            or cfg["expert_slot_bytes"] != SLOTS * EXPERT_BYTES
            or sha_file(args.model / "model.safetensors.index.json") != cfg["model_index_sha256"]):
        raise ValueError("The model, runtime or 428-slot identity differs")
    initialize = _derive(DeepSeekFineMoE.__init__, (
        ("    budget = config['allocator_bytes'] - torch.cuda.memory_reserved() - self.options.reserve_bytes\n"
         "    slots = min(budget // expert_bytes, len(weights))",
         "    slots = config['expert_slots']\n"
         "    payload = slots * expert_bytes\n"
         "    if (payload != config['expert_slot_bytes'] or slots > len(weights)\n"
         "            or payload + torch.cuda.memory_reserved() > config['allocator_bytes']):\n"
         "        raise ValueError('The 428-slot payload cannot fit in the fixed allocator budget')"),
    ))
    with patch.object(DeepSeekFineMoE, "__init__", initialize):
        reference.baseline.run_engine(args)


def accepted(root, arm, cohort):
    reader = rebind(reference.accepted, BASE=SimpleNamespace(ROOT=root))
    return reader(arm, cohort)


def report(cfg):
    cohort = reference.baseline.load_cohort(cfg)
    rows, proof, final = accepted(ROOT, ARM, cohort)
    settings = final["settings"]
    if (proof["binding"] != digest(cfg) or settings["capacity"] != SLOTS
            or settings["weight_bytes"] != SLOTS * EXPERT_BYTES
            or (settings["map_capacity"], settings["distance"]) != (1000, 3)
            or final["reserved_peak_bytes"] > cfg["allocator_bytes"]):
        raise ValueError("The run did not use the fixed author cache and activation-map settings")
    reference.verify_phase(Path(proof["attempt"]), cfg, "smoke",
                           read_json(Path(proof["attempt"]) / "smoke/complete.json"))

    methods = {"native428": reference.summarize(rows, proof, final)}
    historical, comparisons = {}, {}
    for name, (root, arm, _) in COMPARISONS.items():
        other, old_proof, old_final = accepted(root, arm, cohort)
        historical[name] = other
        methods[name] = reference.summarize(other, old_proof, old_final)
        same = [reference.equal_output(a, b) for a, b in zip(rows, other, strict=True)]
        comparisons[name] = dict(all=reference.paired(rows, other), equal_outputs=sum(same),
                                 same_output=reference.paired(rows, other, exact=True))

    path = ROOT / "report"
    path.mkdir(exist_ok=True)
    atomic_json(path / "metrics.json", dict(methods=methods, comparisons=comparisons, native_settings=settings))
    reference.csv_table(path / "by_request.csv", [
        dict(id=row["id"], category=row["category"], decode_steps=row["decode_steps"],
             native428_ms_per_token=reference.decode(row), request_ms=row["request_ms"],
             **{name + "_ms_per_token": reference.decode(other[i]) for name, other in historical.items()},
             **{name + "_equal_output": reference.equal_output(row, other[i]) for name, other in historical.items()})
        for i, row in enumerate(rows)
    ])
    names = {"native428": "作者激活图 · 428 全局槽（本轮）",
             **{name: f"{label}（历史）" for name, (_, _, label) in COMPARISONS.items()}}
    lines = [
        "# 作者 FineMoE 激活图 · 428 个全局槽", "",
        "本轮对同序 WildChat 80 题正式计时。沿用原有 DeepSeek-V2-Lite BF16 前端、"
        "作者激活图（容量 1000、预取距离 3）、调度和全局缓存淘汰。将容量固定为 428 槽。"
        "分配器限额 11 GB，整卡显存采样上限 13 GB。关闭逐层探针。", "",
        "| 方法 | Decode ms/Token | Decode Token/s | 请求秒 | 显存采样峰值 GB |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in methods.items():
        lines.append(f"| {names[name]} | {values['decode_ms_per_token']:.3f} | "
                     f"{values['aggregate_tokens_per_second']:.2f} | {values['full_request_ms'] / 1000:.3f} | "
                     f"{values['peak_bytes'] / 1e9:.3f} |")
    lines.append("")
    for name, pair in comparisons.items():
        mean, low, high = pair["all"]["difference_and_ci95_ms"]
        lines.append(f"- 相对{names[name]}，本轮差值 {mean:+.3f} ms/Token，"
                     f"配对 95% 区间 [{low:+.3f}, {high:+.3f}]，生成与停止一致 {pair['equal_outputs']}/80。")
    lines += ["", "每种设置各用一轮计时，配对区间描述相同题目的差异。"
              "428 槽的按需 LRU 与 1＋3 使用分层槽，作者激活图使用全局槽。", ""]
    (path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    files = (DIRECTORY / "config.json", DIRECTORY / "measurement.json",
             ROOT / "owners" / (STAGE + ".json"), ROOT / "REPRODUCE.txt", *path.iterdir())
    return {**{str(p.relative_to(ROOT)): sha_file(p) for p in files},
            **{str(Path(ARM) / key): value for key, value in proof["files"].items()}}


run_stage = _derive(reference.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
status = rebind(base.status, ROOT=ROOT)
run = _derive(base.run, (("policy='author_runtime_residual'", "policy='author_runtime_native428'"),),
              configuration=configuration, budget=budget, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
              ARM=ARM, STAGE=STAGE, publish=publish, run_stage=run_stage, report=report, launch=launch)
main = rebind(base.main, worker=worker, run_engine=run_engine, run=run, report=report,
              configuration=configuration, DIRECTORY=DIRECTORY, launch=launch, status=status, budget=budget)


if __name__ == "__main__":
    main()
