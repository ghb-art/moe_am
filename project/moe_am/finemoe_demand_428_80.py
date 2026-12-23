"""Measure demand-only LRU in the same 428-slot FineMoE engine and request stream."""

from contextlib import ExitStack
from functools import partial
import os
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import finemoe_probability_428_80 as predicted
from .common import atomic_json, check_lease, digest, read_json, sha_file


ENTRY = "moe_am.finemoe_demand_428_80"
UNIT = "moe-finemoe-demand-428-13g-80-v1"
ROOT = predicted.ROOT.with_name("deepseek_finemoe_demand_428_13g_80_v1")
EXECUTION = predicted.EXECUTION.with_name(ROOT.name)
ARM = "finemoe_demand_428"
DIRECTORY = ROOT / ARM
base = predicted.base
rebind = predicted.rebind
STAGE = base.tables.label(ARM)
native = predicted.native
budget = partial(base.stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(base.publish, ROOT=ROOT)
run_stage = _derive(predicted.direct.prior.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))


def configuration():
    path = predicted.DIRECTORY / "config.json"
    cfg = read_json(path)
    predicted.validate_policy(cfg)
    complete_path = predicted.ROOT / "complete.json"
    complete = read_json(complete_path)
    proof_path = predicted.DIRECTORY / "measurement.json"
    proof = read_json(proof_path)
    checked = predicted.direct.prior.checked_outputs
    if (complete["passed"] is not True or complete["requests"] != 80
            or proof["passed"] is not True or proof["binding"] != digest(cfg)):
        raise ValueError("The comparison requires the sealed 428-slot FineMoE prefetch run")
    checked(predicted.ROOT, complete["files"])
    checked(predicted.DIRECTORY, proof["files"])
    sources = {**cfg["source_sha256"], Path(__file__).name: sha_file(Path(__file__))}
    checked(base.SOURCES, sources)
    refs = (path, complete_path, proof_path, predicted.ROOT / "report/metrics.json")
    artifacts = {**cfg["artifacts"], **{str(p): sha_file(p) for p in refs}}
    return dict(cfg, engine=ARM, fine_reference_attempt=proof["attempt"], source_sha256=sources,
                artifacts=artifacts, prediction_enabled=False,
                provenance="Same 428-slot FineMoE dispatch with demand-only layer-local LRU")


def build_engine(model, cfg, counters):
    from .finemoe_residual_runtime import FineMoEResidual, ResidualLayer, author

    class DemandLayer(ResidualLayer):
        forward = _derive(author.DeepSeekMoE.forward, (
            ("    self.engine.predictor.advance(self.engine.iteration, self.index)\n", ""),
            ("logits, weights, selected = self.gate(hidden)\n"
             "    probabilities = logits.softmax(-1, dtype=torch.float32)\n"
             "    self.engine.observe(self.index, probabilities.view(b, n, -1), selected.view(b, n, -1))",
             "_, weights, selected = self.gate(hidden)"),
            ("ids = selected[0].tolist()", "ids = selected[0].tolist()\n"
             "        self.engine.readback(self.index + 1, ids)"),
        ))

    class FineMoEDemand(FineMoEResidual):
        _initialize = rebind(FineMoEResidual._initialize, DeepSeekMoE=DemandLayer,
                             ResidualScheduler=lambda _cache, _options: None)
        begin_iteration = _derive(FineMoEResidual.begin_iteration, (
            ("    self.predictor.advance(self.iteration, -1)", ""),
        ))

        def __init__(self):
            self.counters = counters
            self.enabled = False
            self.request = None
            self._initialize(model, cfg)

        def end_request(self, _steps):
            try:
                self.cache.expire_prefetches(26, True)
                self.cache.synchronize()
                self.end_copies = self.copy_counts()
            finally:
                self.hooks.close()

        def receipt(self):
            stats = self.cache.stats
            return dict(capacity=self.cache.capacity, weight_bytes=self.cache.weight_bytes,
                        layer_slots=predicted.LAYER_SLOTS, cache_hits=stats.hits, cache_misses=stats.misses,
                        prediction_enabled=self.enabled, predictor_worker_created=self.predictor is not None,
                        probability_evictions=self.counters.probability_evictions(self.cache._native))

        def close(self):
            try:
                self.cache.synchronize()
            finally:
                self.hook.remove()

    return FineMoEDemand()


def verify_request(item, cfg, phase, index):
    old = read_json(Path(cfg["fine_reference_attempt"]) / phase / f"{index:04d}.json")
    fields = ("id", "input_ids_sha256", "decode_steps", "generated_ids", "stop_reason", "native_ids")
    if digest([item[k] for k in fields]) != digest([old[k] for k in fields]):
        raise ValueError(f"Demand LRU changed true routing or generation at {phase}/{index}")
    if item["decode_prefetch_copies"] or item["decode_copy_bytes"] != (
            item["decode_demand_copies"] * cfg["expert_slot_bytes"] // cfg["expert_slots"]):
        raise ValueError("Demand-only native copy accounting differs")
    item["fine_reference_verified"] = True
    if phase == "smoke":
        item["native_smoke_verified"] = True


def run_engine(args):
    import torch

    cfg = read_json(args.config)
    predicted.validate_policy(cfg)
    base.verify_layout(cfg["groups"], cfg["caps"])
    if (torch.__version__ != "2.11.0+cu130"
            or sha_file(args.model / "model.safetensors.index.json") != cfg["model_index_sha256"]):
        raise ValueError("The fixed runtime or model identity changed")
    check_lease(args.lease)
    base.workload.setup_gpu(cfg)
    counters = native.install(Path(os.environ["FINEMOE_RESIDUAL_NATIVE"]))
    cohort = base.baseline.load_cohort(cfg)
    phase, rows = ("smoke", cohort[:2]) if args.smoke else ("formal", cohort)
    started = perf_counter_ns()
    with ExitStack() as stack:
        engine = build_engine(base.workload.load_deepseek(args.model), cfg, counters)
        stack.callback(engine.close)
        setup_ms = (perf_counter_ns() - started) / 1e6
        for i, row in enumerate(rows):
            check_lease(args.lease)
            item = base.measure(engine, row, 9 if args.smoke else cfg["max_new_tokens"])
            item.update(engine.summarize(item["decode_steps"]))
            verify_request(item, cfg, phase, i)
            atomic_json(args.output / f"{i:04d}.json", item)
            if (i + 1) % 5 == 0 or args.smoke:
                print(f"{ARM} {i + 1}/{len(rows)}", flush=True)
        settings = engine.receipt()
    atomic_json(args.output / "complete.json", dict(passed=True, requests=len(rows), settings=settings,
                setup_ms=setup_ms, allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                reserved_peak_bytes=torch.cuda.max_memory_reserved()))


def report(cfg):
    expected = base.baseline.load_cohort(cfg)
    accepted = rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=ROOT))
    rows, proof, final = accepted(ARM, expected)
    settings = final["settings"]
    if ((settings["capacity"], settings["weight_bytes"], settings["layer_slots"])
            != (cfg["expert_slots"], cfg["expert_slot_bytes"], cfg["layer_slots"])
            or settings["prediction_enabled"] or settings["predictor_worker_created"]
            or settings["probability_evictions"] or final["reserved_peak_bytes"] > cfg["allocator_bytes"]):
        raise ValueError("The formal run differs from the 428-slot demand workload")
    archive = Path(cfg["fine_reference_attempt"])
    measured_build = read_json(Path(proof["attempt"]) / "native/build.json")["files"]
    control_build = read_json(archive / "native/build.json")["files"]
    if measured_build != control_build:
        raise ValueError("The two arms built different native cache binaries")
    values = base.tables.statistics(rows)
    fields = ("decode_demand_copies", "decode_prefetch_copies", "decode_copy_bytes")
    values.update({k: fmean(r[k] for r in rows) for k in fields})
    values.update(peak_sample_bytes=proof["peak_sample_bytes"], setup_ms=final["setup_ms"],
                  reserved_peak_bytes=final["reserved_peak_bytes"])
    reference = read_json(predicted.ROOT / "report/metrics.json")["measured"]
    if not all(r["fine_reference_verified"] for r in rows):
        raise ValueError("The native routing comparison is incomplete")
    path = ROOT / "report"
    path.mkdir(exist_ok=True)
    atomic_json(path / "metrics.json", dict(measured=values, previous_428_prefetch=reference,
                formal_groups=1, settings=settings, matched_generation_and_routes=len(rows), same_native_binary=True))
    base.tables.csv_table(path / "by_request.csv", [
        dict(request_id=r["id"], category=r["category"], decode_steps=r["decode_steps"], request_ms=r["request_ms"],
             decode_ms_per_token=r["decode_ms"] / r["decode_steps"] if r["decode_steps"] else None,
             **{k: r[k] for k in fields}) for r in rows])
    lines = ["# FineMoE 428 槽 · 按需 LRU", "",
             "沿用同一 80 题流、13 GB 采样目标、428 个分层槽和同一 FineMoE 原生缓存二进制。"
             "按需组使用真实 Gate ID 和原生专家计算流。每组从空逻辑缓存开始，轮内跨请求复用缓存。", "",
             "| 策略 | Decode ms/Token | 完整请求秒 | 按需复制/题 | 预取复制/题 | 显存采样峰值 GB |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, m in (("按需 LRU 本轮", values), ("按概率预取上一轮", reference)):
        lines.append(f"| {label} | {m['decode_ms_per_token']:.3f} | {m['full_request_ms']/1000:.3f} | "
                     f"{m['decode_demand_copies']:.1f} | {m['decode_prefetch_copies']:.1f} | "
                     f"{m['peak_sample_bytes']/1e9:.3f} |")
    lines += ["", "80 题的生成、停止原因、真实路由均逐题一致。计时取自同配置的两次单轮运行。", ""]
    (path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return {str(p.relative_to(ROOT)): sha_file(p) for p in path.iterdir()}


worker = rebind(base.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish, copies=native)
launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
run = _derive(base.run, (("policy='author_runtime_residual'", "policy='author_runtime_demand_428'"),),
              configuration=configuration, budget=budget, ROOT=ROOT, DIRECTORY=DIRECTORY,
              EXECUTION=EXECUTION, STAGE=STAGE, ARM=ARM, publish=publish, run_stage=run_stage,
              report=report, launch=launch)
status = rebind(base.status, ROOT=ROOT)
main = rebind(base.main, worker=worker, run_engine=run_engine, run=run, report=report,
              configuration=configuration, DIRECTORY=DIRECTORY, launch=launch, status=status, budget=budget)


if __name__ == "__main__":
    main()
