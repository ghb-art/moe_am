"""Compare eight eviction bands with direct expert-probability ordering."""

from argparse import ArgumentParser
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import shifted_score_eviction_80 as prior
from .common import atomic_json, digest, now, read_json, sha_file


ENTRY = "moe_am.shifted_probability_eviction_80"
UNIT = "moe-shifted-probability-eviction-13g-80-v1"
ROOT = prior.ROOT.with_name("deepseek_shifted_probability_eviction_13g_80_v1")
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
DIRECTORY = ROOT / prior.FORMAT / prior.ARM
SOURCE = Path(__file__).with_name("shifted_probability_eviction.cpp")
NATIVE_NAME = "moe_shifted_probability_eviction_rank"
NATIVE = EXECUTION / "native"
AUDIT = NATIVE / "complete.json"
METHODS = ("score_bands", "probability")
LABELS = dict(score_bands="八档换出", probability="直接按预测概率换出")
PHASES = {"smoke": 2, "timing": 80, "waits": 8}
STAGE = "probability-eviction-80"
budget = partial(prior.original.handoff.stream_budget, root=ROOT, execution=EXECUTION)
rebind = prior.original.rebind
checked_outputs = prior.original.checked_outputs
publish = rebind(prior.publish, ROOT=ROOT)
run_stage = _derive(prior.original.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
load_native = rebind(prior.load_native, AUDIT=AUDIT, NATIVE=NATIVE,
                     SOURCE=SOURCE, NATIVE_NAME=NATIVE_NAME)

build_and_check = _derive(prior.build_and_check, (
    ("module.rank_with_bands(anchor, delta, scale)", "module.rank_with_probabilities(anchor, delta, scale)"),
    ('        boundary = scores.min()\n'
     '        expected_bands = (torch.clamp(probabilities.div(boundary).mul(8), max=7).to(torch.uint8)\n'
     '                          if boundary > 0 else torch.zeros(64, dtype=torch.uint8))\n'
     '        if bands != bytes(expected_bands.tolist()):\n'
     '            raise ValueError("Retention bands differ from the scalar contract")\n',
     '        if list(memoryview(bands).cast("f")) != probabilities.tolist():\n'
     '            raise ValueError("The probability handoff changed the native FP32 scores")\n'),
    ("CPU rank and retention-band checks", "CPU rank and full-probability checks"),
), ROOT=ROOT, NATIVE=NATIVE, SOURCE=SOURCE, AUDIT=AUDIT, NATIVE_NAME=NATIVE_NAME, budget=budget)


def configuration():
    cfg = prior.configuration()
    receipt = read_json(prior.ROOT / "complete.json")
    if not receipt["passed"] or receipt["requests_per_policy"] != 80:
        raise ValueError("Expected the completed eight-band comparison")
    checked_outputs(prior.ROOT, receipt["files"])
    audit = read_json(prior.AUDIT)
    if not audit["passed"]:
        raise ValueError("The frozen eight-band extension was not validated")
    checked_outputs(prior.NATIVE, audit["files"])
    refs = {**cfg["frozen_references"], **{str(p): sha_file(p) for p in (
        prior.AUDIT, prior.ROOT / "complete.json", prior.ROOT / "report/metrics.json")}}
    return dict(cfg, sources={**cfg["sources"], Path(__file__).name: sha_file(Path(__file__)),
                              SOURCE.name: sha_file(SOURCE)}, frozen_references=refs,
                eviction_methods=list(METHODS), phases=PHASES,
                eviction=dict(scope="decode_speculative_reservations",
                    score_bands=cfg["eviction"],
                    probability=dict(order=["empty", "lower_FP32_probability", "older_touch"],
                                     full_gate_scores="unchanged")))


def probability_view(native, anchor, delta, scale):
    ids, scores, payload = native.rank_with_probabilities(anchor, delta, scale)
    return ids, scores, memoryview(payload).cast("f")


evaluate_phase = _derive(prior.experiment, (
    ('    native = load_native() if variant == "score_bands" else None',
     '    native = native_module'),
    ('    pass_once("smoke", [by_id[rid] for rid in cfg["cases"][FORMAT]["smoke_ids"]], smoke=True)\n'
     '    pass_once("timing", chosen)\n'
     '    # Replay the same eight requests as a separate stream under the wait probe.\n'
     '    pass_once("waits", [by_id[rid] for rid in cfg["diagnostic_ids"]], diagnose=True)\n',
     '    if phase_name == "smoke":\n'
     '        rows = [by_id[rid] for rid in cfg["cases"][FORMAT]["smoke_ids"]]\n'
     '    elif phase_name == "waits":\n'
     '        rows = [by_id[rid] for rid in cfg["diagnostic_ids"]]\n'
     '    else:\n'
     '        rows = chosen\n'
     '    pass_once(phase_name, rows, smoke=phase_name == "smoke", diagnose=phase_name == "waits")\n'),
), ROOT=ROOT)


def experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot,
               fresh, files, folder, guard, sampler):
    native = load_native()
    modules = dict(score_bands=prior.load_native(),
                   probability=SimpleNamespace(rank_with_bands=partial(probability_view, native)))
    counts = {m: {} for m in METHODS}
    for phase in PHASES:
        for method in METHODS:
            run = rebind(evaluate_phase, native_module=modules[method], phase_name=phase)
            path = folder / method
            subfiles = {}
            if phase == "timing":
                publish("formal", policy=method, requests=80)
            result = run(ctx, components, buffers, dict(cfg, eviction_method=method), chosen, by_id,
                         metadata, refroot, fresh, subfiles, path, guard, sampler)
            files.update({f"{method}/{p}": sha for p, sha in subfiles.items()})
            counts[method][phase] = result["counts"][phase]
    return dict(counts=counts, single_worker=True)


def worker_factory():
    return rebind(prior.original.worker_factory(), ROOT=ROOT, DIRECTORY=ROOT, EXECUTION=EXECUTION,
                  budget=budget, experiment=experiment)


def report(cfg):
    proof = read_json(DIRECTORY / "measurement.json")
    if (not proof["passed"] or proof["requests"] != 80 or proof["binding"] != digest(cfg)
            or proof["peak_sample_bytes"] > cfg["cases"][prior.FORMAT]["gpu_sample_bytes"]
            or proof["stream"] != dict(counts={m: PHASES for m in METHODS}, single_worker=True)):
        raise ValueError("The completed comparison has wrong coverage or geometry")
    checked_outputs(DIRECTORY, proof["files"])
    rows, means = {}, {}
    ids = cfg["cases"][prior.FORMAT]["ids"]
    for method in METHODS:
        records = rows[method] = {}
        for phase, size in PHASES.items():
            records[phase] = [read_json(DIRECTORY / method / phase / f"{i:03d}.json") for i in range(size)]
        formal, waits = records["timing"], records["waits"]
        if ([r["id"] for r in formal] != ids or [r["id"] for r in waits] != ids[:8]
                or not all(r["score_eviction"].get("scored_reservations", 0) for r in formal)):
            raise ValueError("A strategy did not cover the frozen stream or run its victim rule")
        means[method] = {k: fmean(r[k] for r in formal) for k in (*prior.METRICS, "recall", "exact")}
        means[method].update(
            eviction_reloads=sum(r["reloaded_after_same_step_eviction"] for r in waits),
            wait_ms_per_token=fmean(r["weight_wait_ms_per_token"] for r in waits),
            eviction_wait_ms_per_token=fmean(r["eviction_wait_ms_per_token"] for r in waits),
            scored_reservations=sum(r["score_eviction"]["scored_reservations"] for r in formal))
    left, right = (rows[m] for m in METHODS)
    for phase in PHASES:
        for a, b in zip(left[phase], right[phase], strict=True):
            prior.original.verify_native(a, b)
            if any(a[field] != b[field] for field in prior.VERIFY_FIELDS):
                raise ValueError("A cache policy changed prediction or retained history")
    delta = {k: prior.paired_system(left["timing"], right["timing"], k, block_size=1) for k in prior.METRICS}
    historical = read_json(prior.ROOT / "report/metrics.json")["means"]
    historical_1600 = read_json(prior.original.sealed.long.ROOT / "summary.json")["means"]["scored_rank6"]
    folder = ROOT / "report"
    folder.mkdir(exist_ok=True)
    atomic_json(folder / "metrics.json", dict(
        requests=80, diagnostic_requests=8, single_gpu_worker=True, means=means, paired=delta,
        peak_sample_bytes=proof["peak_sample_bytes"], native_and_forecast_equal=True,
        historical_80=historical, historical_1600_scored_lru=historical_1600["decode_ms_per_token"]))
    prior.original.csv_table(folder / "by_request.csv", [
        dict(policy=method, request_id=r["id"], category=r["category"], decode_steps=r["decode_steps"],
             recall=r["recall"], **{k: r[k] for k in prior.METRICS})
        for method in METHODS for r in rows[method]["timing"]])
    prior.original.csv_table(folder / "wait_diagnostics.csv", [
        dict(policy=method, request_id=r["id"], decode_steps=r["decode_steps"],
             reloaded_after_same_step_eviction=r["reloaded_after_same_step_eviction"],
             wait_ms_per_token=r["weight_wait_ms_per_token"], eviction_wait_ms_per_token=r["eviction_wait_ms_per_token"])
        for method in METHODS for r in rows[method]["waits"]])
    lines = [
        "# 13 GB 下八档与直接按概率换出", "",
        "同一个 GPU 进程先完成两组短验证，再按八档、直接按概率的顺序各跑同序 80 题一轮。"
        "两组从空缓存开始，使用相同的 256 槽、八组预测、384+64 轨迹库和 0.20 ms 第六名规则。"
        "直接按概率组在预取腾槽时优先换出最低分，概率相同按 LRU。正式计时按请求等权。", "",
        "| 策略 | Decode ms/Token | 请求 ms | 按需复制/题 | 预取复制/题 | 总复制/题 | Recall@6 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        m = means[method]
        lines.append(f"| {LABELS[method]} | {m['decode_ms_per_token']:.3f} | {m['request_ms']:.3f} | "
                     f"{m['decode_demand_copies']:.1f} | {m['decode_prefetch_copies']:.1f} | "
                     f"{m['decode_total_copies']:.1f} | {m['recall']:.2f}% |")
    d = delta["decode_ms_per_token"]
    lines.extend(["",
        f"直接排序的配对 Decode 差值为 {d['difference']:+.3f} ms/Token，"
        f"95% 配对区间 [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]。区间描述本轮 80 题的差值。",
        f"生成、真实路由及预测顺序逐题一致。整个进程的显存采样峰值为 {proof['peak_sample_bytes']} 字节。", "",
        "## 同序前八题独立诊断", "",
        "| 策略 | 同一步换出后重载 | 可见权重等待 ms/Token | 同一步换出重载等待 ms/Token |",
        "|---|---:|---:|---:|"])
    for method in METHODS:
        m = means[method]
        lines.append(f"| {LABELS[method]} | {m['eviction_reloads']} | {m['wait_ms_per_token']:.3f} | "
                     f"{m['eviction_wait_ms_per_token']:.3f} |")
    lines.extend(["", "## 历史参照", "",
        f"此前同序 80 题分层 LRU 为 {historical['lru']['decode_ms_per_token']:.3f} ms/Token，"
        f"八档为 {historical['score_bands']['decode_ms_per_token']:.3f} ms/Token。"
        f"此前 1600 题原 LRU 完整流为 {historical_1600['decode_ms_per_token']:.3f} ms/Token。"
        "正式配对采用本次实测的八档控制组。"])
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir()}


def launch():
    return [f"--unit={UNIT}" if arg.startswith("--unit=") else ENTRY if arg == prior.ENTRY else arg
            for arg in prior.launch()]


def run():
    prior.require_controller_limits()
    cfg = configuration()
    budget(16 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = ROOT / "complete.json"
        if complete.exists():
            checked_outputs(ROOT, read_json(complete)["files"])
            return
        config_path = ROOT / "config.json"
        if config_path.is_file() and read_json(config_path) != cfg:
            raise ValueError("The comparison has already been frozen with another configuration")
        atomic_json(config_path, cfg)
        snapshot = EXECUTION / "source"
        snapshot.mkdir(exist_ok=True)
        for name in cfg["sources"]:
            shutil.copyfile(Path(__file__).with_name(name), snapshot / name)
        (ROOT / "REPRODUCE.txt").write_text(shlex.join(launch()) + "\n", encoding="utf-8")
        try:
            publish("cpu_audit")
            run_stage("probability-eviction-audit", AUDIT, ["python3", "-B", "-m", ENTRY, "build"])
            publish("waiting_for_gpu", requests_per_policy=80)
            proof = DIRECTORY / "measurement.json"
            run_stage(STAGE, proof, None, gpu=True, job=dict(stage=STAGE, policy="probability",
                arm=prior.ARM, round=0, trial=prior.FORMAT, binding=digest(cfg)))
            bound = (config_path, proof, *sorted((ROOT / "owners").glob("*.json")))
            files = {str(p.relative_to(ROOT)): sha_file(p) for p in bound}
            files.update(report(cfg))
            budget()
            atomic_json(complete, dict(passed=True, requests_per_policy=80, files=files, at=now()))
            publish("complete", requests_per_policy=80)
        except BaseException as error:
            publish("interrupted", error=repr(error))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "build", "worker", "run", "launch", "status"))
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        cfg = configuration()
        worker_factory()
        print(dict(requests_per_policy=cfg["requests"], methods=METHODS, binding=digest(cfg), budget=budget(16 << 20)))
    elif args.action == "build":
        build_and_check()
    elif args.action == "worker":
        worker_factory()(args.job)
    elif args.action == "run":
        run()
    elif args.action == "launch":
        print(shlex.join(launch()))
    else:
        for path in (ROOT / "status.json", ROOT / "progress.json"):
            if path.is_file():
                print(read_json(path))


if __name__ == "__main__":
    main()
