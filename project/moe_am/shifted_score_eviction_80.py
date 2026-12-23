"""Compare layer LRU and score-ordered eviction on the same 80 prompts."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
import fcntl
from functools import partial
import importlib.util
from pathlib import Path
import shlex
import shutil
from statistics import fmean

from paper80_v2.resident import _derive

from . import shifted_rank6_cost as original
from . import shifted_rank6_wait_causes as archived
from . import shifted_score_eviction_policy as policy
from .common import atomic_json, digest, now, read_json, sha_file
from .layer_lru_13g_cache import LAYER_SLOT_COUNTS
from .paper1600_run_control import require_controller_limits
from .paper1600_report import paired_system


ENTRY = "moe_am.shifted_score_eviction_80"
UNIT = "moe-shifted-score-eviction-13g-80-v1"
ROOT = original.ROOT.with_name("deepseek_shifted_score_eviction_13g_80_v1")
EXECUTION = original.EXECUTION.with_name(ROOT.name)
ARM, FORMAT = original.ARM, original.FORMAT
METHODS = ("lru", "score_bands")
SOURCE = Path(__file__).with_name("shifted_score_eviction.cpp")
NATIVE_NAME = "moe_shifted_score_eviction_rank"
NATIVE = EXECUTION / "native"
AUDIT = NATIVE / "complete.json"
LABELS = dict(lru="分层 LRU", score_bands="预测分数辅助换出")
VERIFY_FIELDS = ("forecast_order_sha256", "retained_history_sha256", "layers", "input_d2h_bytes")
METRICS = ("request_ms", "decode_ms_per_token", "decode_demand_copies",
           "decode_prefetch_copies", "decode_total_copies")


def publish(phase, **fields):
    atomic_json(ROOT / "status.json", dict(phase=phase, at=now(), **fields))


budget = partial(original.handoff.stream_budget, root=ROOT, execution=EXECUTION)
run_stage = _derive(original.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def read_reference(cfg):
    score = original.sealed.short
    read = original.rebind(score.pair.BASELINE.read_measurement, ROOT=score.ROOT / "scored_rank6")
    runs, smoke, _, _ = read(FORMAT, cfg)
    return runs, smoke


def configuration():
    score = original.sealed
    short, long = (score.scored_config(run.ROOT) for run in (score.short, score.long))
    case = short["cases"][FORMAT]
    if (len(case["ids"]) != 80 or len(set(case["ids"])) != 80 or len(case["smoke_ids"]) != 2
            or case["expert_slots"] != 256 or case["gpu_sample_bytes"] != 13_000_000_000
            or case["allocator_bytes"] != 11_000_000_000
            or case["layer_slots"] != {str(k): v for k, v in LAYER_SLOT_COUNTS.items()}
            or short["rank6_score"]["threshold_ns"] != 200_000
            or any(short[k] != long[k] for k in ("predictor", "shifted_groups", "shifted_caps", "rank6_score"))):
        raise ValueError("The comparison requires the frozen 80 prompts and current 13 GB geometry")
    runs, smoke = read_reference(short)
    if [r["id"] for r in runs] != case["ids"] or [r["id"] for r in smoke] != case["smoke_ids"]:
        raise ValueError("The reference order changed")
    if sorted(Counter(r["category"] for r in runs).values()) != [10] * 8:
        raise ValueError("Expected ten prompts per category")
    sources = (Path(__file__), SOURCE, Path(policy.__file__), Path(archived.probe.__file__),
               Path(archived.probe.__file__).with_name("gap80_probe.py"),
               Path(archived.probe.__file__).with_name("history_live_clock.py"))
    files = {**short["sources"], **{p.name: sha_file(p) for p in sources}}
    original.checked_outputs(Path(__file__).parent, files)
    references = {}
    for run in (score.short, score.long):
        for name in ("complete.json", "config.json"):
            path = run.ROOT / name
            references[str(path)] = sha_file(path)
    diagnostic = {}
    for row in runs:
        diagnostic.setdefault(row["category"], row["id"])
    if list(diagnostic.values()) != case["ids"][:8]:
        raise ValueError("The eight diagnostic requests must be the initial stream prefix")
    return dict(short, sources=files, frozen_references=references, requests=80,
                diagnostic_ids=list(diagnostic.values()), eviction=dict(bands=8,
                    order=["empty", "lower_score_band", "older_touch"],
                    scope="decode_speculative_reservations", base="layer_lru"))


def load_native():
    import torch

    receipt = read_json(AUDIT)
    original.checked_outputs(NATIVE, receipt["files"])
    if (not receipt["passed"] or receipt["torch"] != torch.__version__
            or receipt["source_sha256"] != sha_file(SOURCE)):
        raise ValueError("The score extension was not validated with this runtime")
    spec = importlib.util.spec_from_file_location(NATIVE_NAME, NATIVE / receipt["extension"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_and_check():
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CppExtension

    from .paired_residual_live_runtime import load_native as load_reference

    torch.set_num_threads(1)
    cfg = read_json(ROOT / "config.json")
    original.checked_outputs(Path(__file__).parent, cfg["sources"])
    NATIVE.mkdir(parents=True, exist_ok=True)
    budget(8 << 20)
    setup(name=NATIVE_NAME, packages=[], py_modules=[], ext_modules=[
        CppExtension(NATIVE_NAME, [str(SOURCE)], extra_compile_args=["-O2", "-g0", "-ffp-contract=off"]),
    ], cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
        script_args=["build_ext", "--build-lib", str(NATIVE), "--build-temp", str(NATIVE / "objects")])
    extension, = NATIVE.glob(NATIVE_NAME + "*.so")
    spec = importlib.util.spec_from_file_location(NATIVE_NAME, extension)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = load_reference(cfg["predictor"]["extension"])
    rng = torch.Generator(device="cpu").manual_seed(17)
    cases = []
    for _ in range(256):
        cases.append((torch.randn((1, 1, 64), generator=rng),
                      torch.randn((1, 1, 64), generator=rng), (0.0, 0.25, 1.0)[len(cases) % 3]))
    cases.extend((
        (torch.zeros(1, 1, 64), torch.zeros(64), 1.0),
        (torch.full((1, 1, 64), 2.0e38), torch.full((64,), 2.0e38), 1.0),
        (torch.full((1, 1, 64), float("nan")), torch.zeros(64), 0.0),
        (torch.tensor([0.0] + [-1000.0] * 63).reshape(1, 1, 64), torch.zeros(64), 0.0),
    ))
    for anchor, delta, scale in cases:
        expected_ids, expected_scores = reference.rank(anchor, delta, scale)
        ids, scores, bands = module.rank_with_bands(anchor, delta, scale)
        if expected_ids is None:
            if ids is not None or scores is not None or bands:
                raise ValueError("Nonfinite forecast acquired band data")
            continue
        if not torch.equal(ids, expected_ids) or not torch.equal(scores, expected_scores):
            raise ValueError("Exposing the score bands changed native Top-6")
        probabilities = (anchor if scale == 0 else torch.add(anchor, delta, alpha=scale)).softmax(-1).flatten()
        boundary = scores.min()
        expected_bands = (torch.clamp(probabilities.div(boundary).mul(8), max=7).to(torch.uint8)
                          if boundary > 0 else torch.zeros(64, dtype=torch.uint8))
        if bands != bytes(expected_bands.tolist()):
            raise ValueError("Retention bands differ from the scalar contract")
    if torch.cuda.is_initialized():
        raise ValueError("Native score audit initialized CUDA")
    atomic_json(AUDIT, dict(passed=True, torch=torch.__version__, checks=len(cases),
                source_sha256=sha_file(SOURCE), extension=extension.name,
                files={extension.name: sha_file(extension)}, at=now()))
    print(f"PASS {len(cases)} CPU rank and retention-band checks", flush=True)


def summarize_waits(trace):
    counts = Counter()
    for row in trace["misses"]:
        counts["weight_wait_ns"] += row["wait_ns"]
        if row["eviction_copy_id"] is not None:
            counts["reloaded_after_same_step_eviction"] += 1
            counts["same_step_eviction_wait_ns"] += row["wait_ns"]
    counts["weight_wait_ns"] += sum(row["wait_ns"] for row in trace["other_dependencies"])
    steps = trace["decode_steps"]
    return dict(reloaded_after_same_step_eviction=counts["reloaded_after_same_step_eviction"],
                weight_wait_ms_per_token=counts["weight_wait_ns"] / (1e6 * steps),
                eviction_wait_ms_per_token=counts["same_step_eviction_wait_ns"] / (1e6 * steps))


def experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot,
               fresh, files, folder, guard, sampler):
    from . import paper1600_system_worker
    from .shifted_compact_history import retained_digest

    variant = cfg["eviction_method"]
    native = load_native() if variant == "score_bands" else None
    reference = original.sealed.scored_config(original.sealed.short.ROOT)
    formal, smokes = read_reference(reference)
    expected = {r["id"]: r for r in formal}
    smoke_expected = {r["id"]: r for r in smokes}
    seen = Counter()

    def pass_once(phase, rows, *, smoke=False, diagnose=False):
        predictor, _ = fresh()
        model = original.cost.score.RankSix(cfg["rank6_score"], {})
        for index, row in enumerate(rows):
            guard()
            sampler()
            rid = row["id"]
            record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, "demand", ctx.torch)
            recorder = archived.probe.Probe(ctx, rid) if diagnose else None
            score_scope = policy.installed(predictor, native) if native is not None else nullcontext({})
            with (score_scope as scored,
                  recorder.installed() if recorder is not None else nullcontext()):
                result = original.cost.measure(original.cost.FULL, ctx, components, record, metadata[rid],
                    maximum=9 if smoke else 65, buffers=buffers, predictor=predictor, smoke=smoke, model=model)
            item = original.cost.summarize_rank6(record, result, ARM, predictor, index, smoke,
                                                 model=model, native_ready=model.native_ready)
            item["retained_history_sha256"] = retained_digest(predictor.state)
            item["decode_total_copies"] = item["decode_demand_copies"] + item["decode_prefetch_copies"]
            item["score_eviction"] = dict(scored)
            saved = (smoke_expected if smoke else expected)[rid]
            original.verify_native(item, saved)
            if any(item[field] != saved[field] for field in VERIFY_FIELDS):
                raise ValueError(f"Forecast or fine history changed at {rid}")
            if recorder is not None:
                trace = recorder.resolve(result)
                if len(trace["misses"]) != item["decode_demand_copies"]:
                    raise ValueError("The wait trace did not cover all physical demand copies")
                item.update(summarize_waits(trace))
            target = folder / phase / f"{index:03d}.json"
            atomic_json(target, item)
            files[str(target.relative_to(folder))] = sha_file(target)
            seen[phase] += 1
            atomic_json(ROOT / "progress.json", dict(phase=phase, policy=variant,
                completed=index + 1, total=len(rows), at=now()))
            if (index + 1) % 10 == 0 or index + 1 == len(rows):
                print(variant, phase, index + 1, "/", len(rows), flush=True)

    pass_once("smoke", [by_id[rid] for rid in cfg["cases"][FORMAT]["smoke_ids"]], smoke=True)
    pass_once("timing", chosen)
    # Replay the same eight requests as a separate stream under the wait probe.
    pass_once("waits", [by_id[rid] for rid in cfg["diagnostic_ids"]], diagnose=True)
    return dict(counts=dict(seen))


def directory(method):
    return ROOT / method / FORMAT / ARM


def worker(job):
    method = read_json(job)["policy"]
    if method not in METHODS:
        raise ValueError("Unknown replacement strategy")
    arm_root = ROOT / method
    original.rebind(original.worker_factory(), ROOT=arm_root, DIRECTORY=directory(method),
                    EXECUTION=EXECUTION, budget=budget, experiment=experiment)(job)


def report(cfg):
    results = {}
    summary = {}
    for method in METHODS:
        folder = directory(method)
        proof = read_json(folder / "measurement.json")
        if (not proof["passed"] or proof["requests"] != 80 or proof["peak_sample_bytes"] > 13_000_000_000
                or proof["stream"]["counts"] != dict(smoke=2, timing=80, waits=8)):
            raise ValueError("Wrong benchmark request or memory coverage")
        original.checked_outputs(folder, proof["files"])
        timings = [read_json(folder / "timing" / f"{i:03d}.json") for i in range(80)]
        waits = [read_json(folder / "waits" / f"{i:03d}.json") for i in range(8)]
        if [r["id"] for r in timings] != cfg["cases"][FORMAT]["ids"] or [r["id"] for r in waits] != cfg["diagnostic_ids"]:
            raise ValueError("The strategies did not run identical ordered inputs")
        results[method] = timings, waits
        summary[method] = {metric: fmean(r[metric] for r in timings) for metric in (*METRICS, "recall", "exact")}
        summary[method].update(
            peak_sample_bytes=proof["peak_sample_bytes"],
            eviction_reloads=sum(r["reloaded_after_same_step_eviction"] for r in waits),
            wait_ms_per_token=fmean(r["weight_wait_ms_per_token"] for r in waits),
            eviction_wait_ms_per_token=fmean(r["eviction_wait_ms_per_token"] for r in waits),
            scored_reservations=sum(r["score_eviction"].get("scored_reservations", 0) for r in timings))
    if not summary["score_bands"]["scored_reservations"]:
        raise ValueError("The new scored victim rule was never exercised")
    left, right = (results[k][0] for k in METHODS)
    for a, b in zip(left, right, strict=True):
        original.verify_native(a, b)
        if any(a[k] != b[k] for k in VERIFY_FIELDS):
            raise ValueError("A cache policy changed forecast quality or history")
    delta = {k: paired_system(left, right, k, block_size=1) for k in METRICS}
    path = ROOT / "report"
    path.mkdir(exist_ok=True)
    atomic_json(path / "metrics.json", dict(requests=80, diagnostics=8, paired=delta, means=summary,
                                           native_and_forecast_equal=True))
    original.csv_table(path / "by_request.csv", [
        dict(policy=method, request_id=r["id"], category=r["category"], decode_steps=r["decode_steps"],
             recall=r["recall"], **{k:r[k] for k in METRICS})
        for method in METHODS for r in results[method][0]])
    original.csv_table(path / "wait_diagnostics.csv", [
        dict(policy=method, request_id=r["id"], decode_steps=r["decode_steps"],
             reloaded_after_same_step_eviction=r["reloaded_after_same_step_eviction"],
             wait_ms_per_token=r["weight_wait_ms_per_token"], eviction_wait_ms_per_token=r["eviction_wait_ms_per_token"])
        for method in METHODS for r in results[method][1]])
    lines = ["# 13 GB 专家缓存换出对照", "",
        "同序 80 题，每组正式计时一轮。256 槽、八组预测、384 条粗库加 64 条细库及 0.20 ms 第六名规则相同。下表按请求等权。", "",
        "| 策略 | 请求 ms | Decode ms/Token | 按需复制/题 | 预取复制/题 | 总复制/题 | Recall@6 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        values = summary[method]
        lines.append(f"| {LABELS[method]} | {values['request_ms']:.3f} | {values['decode_ms_per_token']:.3f} | "
                     f"{values['decode_demand_copies']:.1f} | {values['decode_prefetch_copies']:.1f} | "
                     f"{values['decode_total_copies']:.1f} | {values['recall']:.2%} |")
    paired_decode = delta["decode_ms_per_token"]
    lines.extend(["",
        f"新策略的 Decode 差值为 {paired_decode['difference']:+.3f} ms/Token，"
        f"95% 配对区间 [{paired_decode['ci_low']:+.3f}, {paired_decode['ci_high']:+.3f}]。"
        "每个策略正式运行一轮。",
        "真实路由、生成与预测顺序逐请求一致。", "",
        "## 八题独立等待诊断", "",
        "| 策略 | 同一步换出后重载 | 可见权重等待 ms/Token | 同一步换出重载等待 ms/Token |",
        "|---|---:|---:|---:|"])
    for method in METHODS:
        values = summary[method]
        lines.append(f"| {LABELS[method]} | {values['eviction_reloads']} | {values['wait_ms_per_token']:.3f} | "
                     f"{values['eviction_wait_ms_per_token']:.3f} |")
    lines.extend(["", "可见权重等待包含在途预取与按需权重的依赖。诊断单独运行。配对差值和区间见 metrics.json。"])
    (path / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {str(p.relative_to(ROOT)): sha_file(p) for p in path.iterdir()}


def launch():
    return [f"--unit={UNIT}" if arg.startswith("--unit=") else
            ENTRY if arg == original.controller.ENTRY else arg for arg in original.controller.launch()]


def run():
    require_controller_limits()
    cfg = configuration()
    budget(16 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = ROOT / "complete.json"
        if complete.exists():
            original.checked_outputs(ROOT, read_json(complete)["files"])
            return
        config_path = ROOT / "config.json"
        if config_path.exists() and read_json(config_path) != cfg:
            raise ValueError("The frozen replacement comparison changed")
        atomic_json(config_path, cfg)
        snapshot = EXECUTION / "source"
        snapshot.mkdir(exist_ok=True)
        for name in cfg["sources"]:
            shutil.copyfile(Path(__file__).with_name(name), snapshot / name)
        (ROOT / "REPRODUCE.txt").write_text(shlex.join(launch()) + "\n", encoding="utf-8")
        try:
            publish("cpu_audit")
            run_stage("score-eviction-audit", AUDIT, ["python3", "-B", "-m", ENTRY, "build"])
            files = {"config.json": sha_file(config_path)}
            for method in METHODS:
                label = "score-eviction-" + method.replace("_", "-")
                folder = directory(method)
                folder.mkdir(parents=True, exist_ok=True)
                arm_cfg = dict(cfg, eviction_method=method)
                atomic_json(folder / "config.json", arm_cfg)
                publish("waiting_for_gpu", policy=method, requests=80)
                proof = folder / "measurement.json"
                run_stage(label, proof, None, gpu=True, job=dict(stage=label, policy=method,
                          arm=ARM, round=0, trial=FORMAT, binding=digest(arm_cfg)))
                for path in (folder / "config.json", proof, ROOT / "owners" / (label + ".json")):
                    files[str(path.relative_to(ROOT))] = sha_file(path)
            files.update(report(cfg))
            budget()
            atomic_json(complete, dict(passed=True, requests_per_policy=80, files=files, at=now()))
            publish("complete", requests_per_policy=80)
        except BaseException as error:
            publish("interrupted", error=repr(error))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "build", "worker", "run", "launch", "status", "report"))
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        cfg = configuration()
        original.worker_factory()
        print(dict(requests=cfg["requests"], methods=METHODS, binding=digest(cfg), budget=budget(16 << 20)))
    elif args.action == "build":
        build_and_check()
    elif args.action == "worker":
        worker(args.job)
    elif args.action == "run":
        run()
    elif args.action == "launch":
        print(shlex.join(launch()))
    elif args.action == "report":
        report(read_json(ROOT / "config.json"))
    else:
        for path in (ROOT / "status.json", ROOT / "progress.json"):
            if path.exists():
                print(read_json(path))


if __name__ == "__main__":
    main()
