"""Repeat the six frozen DeepSeek engines and measure CPU token delivery endpoints."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
import fcntl
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shlex
import shutil
from statistics import fmean, median, quantiles
import sys
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import finemoe_native428_80 as fine, finemoe_timing_nodes_1plus3_80 as ours
from . import gamma_async_guard, mixtral_offloading_80 as mixtral
from . import native_author_recheck_80 as authors, native_author_workload as workload
from . import native_baselines_80 as baseline, native_dali_author_80 as dali
from . import native_infinity_13g as infinity, native_ports_13g as ports
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .native_baselines_report import csv_table, statistics
from .paper1600_run_control import require_controller_limits
from .paper_wildchat_supervisor import budget as stream_budget
from .shifted_rank6_cost import rebind
from .token_endpoint_timing import clock_scope, hf_endpoints, native_token, timed_measure


ENTRY = "moe_am.six_method_ttft_80"
UNIT = "moe-six-method-ttft-13g-80-v2"
ROOT = Path("/opt/moe/data/results/deepseek_six_method_ttft_80_v2")
EXECUTION = ROOT.parent.parent / "execution" / ROOT.name
SOURCE = Path(__file__).parent
METHODS = {
    ours.ARM: ("我们的方法（FineMoE 1＋3）", ours.ROOT / ours.ARM, 57.300),
    "finemoe": ("FineMoE", fine.ROOT / "finemoe", 62.383),
    "dali": ("DALI（原接入）", dali.PARENT, 108.748),
    "fate": ("Fate", authors.ROOT / "fate", 110.645),
    "moe_infinity": ("MoE-Infinity", authors.ROOT / "moe_infinity", 115.055),
    "mixtral_offloading": ("Mixtral Offloading", mixtral.ROOT, 136.045),
}
CONFIG_KEYS = {"dali": "author-config.json"}
ARCHIVES = {ours.ARM: ours.EXECUTION / "source",
            "fate": authors.EXECUTION / "fate" / "source",
            "moe_infinity": authors.EXECUTION / "moe_infinity" / "source"}


def budget(additional=0):
    usage = stream_budget(additional, root=ROOT, execution=EXECUTION)
    if usage["new_bytes"] + additional > 128 << 20:
        raise ValueError("The six-method result would exceed 128 MiB")
    return usage


def publish(arm, phase, **details):
    atomic_json(ROOT / arm / "status.json", dict(phase=phase, at=now(), **details))


def rows_from(parent, proof):
    if "attempt" in proof:
        folder = Path(proof["attempt"]) / "formal"
        return [read_json(folder / f"{i:04d}.json") for i in range(80)]
    return [read_json(parent / name) for name in sorted(proof["files"])]


def same_cohort(rows, expected):
    for actual, target in zip(rows, expected, strict=True):
        if any(actual[k] != target[k] for k in ("id", "category", "input_ids_sha256")):
            raise ValueError("The 80 inputs or their order changed")


def sources_for(arm, cfg):
    result = {}
    for name, expected in cfg.get("source_sha256", {}).items():
        live = SOURCE / name
        if live.is_file() and sha_file(live) == expected:
            result[name] = live
        else:
            archived = ARCHIVES[arm] / name
            if sha_file(archived) != expected:
                raise ValueError(f"The archived {arm} source changed at {name}")
            result[name] = archived
    return result


def configurations():
    cohort = baseline.load_cohort(authors.workload_config())
    configs, history = {}, {}
    for method, (_, parent, expected_ms) in METHODS.items():
        config_path = parent / CONFIG_KEYS.get(method, "config.json")
        proof_path = parent / "measurement.json"
        cfg, proof = read_json(config_path), read_json(proof_path)
        if proof["passed"] is not True or proof["binding"] != digest(cfg):
            raise ValueError(f"{method} has no matching reference receipt")
        if cfg["max_new_tokens"] != 65 or cfg["requests"] != 80:
            raise ValueError(f"{method} differs from the frozen request limits")
        checked_outputs(parent, proof["files"])
        if method == "mixtral_offloading":
            checked_outputs(Path("/"), cfg["sources"])
        elif method == "dali":
            if sha_file(dali.ARCHIVE) != cfg["archive_sha256"]:
                raise ValueError("The DALI source package changed")
            if cfg["adapter_sha256"] != sha_file(Path(dali.__file__)):
                raise ValueError("The original DALI adapter changed")
            checked_outputs(dali.WORK, cfg["author_sha256"])
        else:
            sources_for(method, cfg)
        old = rows_from(parent, proof)
        same_cohort(old, cohort)
        stats = statistics(old)
        if round(stats["decode_ms_per_token"], 3) != expected_ms:
            raise ValueError(f"{method} does not match the selected reference timing")
        configs[method] = cfg
        history[method] = dict(stats, config=str(config_path), measurement=str(proof_path),
                               proof_sha256=sha_file(proof_path))
    return configs, history, cohort


def arm_sources(arm):
    return EXECUTION / "source" / arm


def archived_module(arm, source):
    name = "moe_am._ttft_" + arm
    spec = spec_from_file_location(name, arm_sources(arm) / source)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def restore_binary(_upstream, destination):
    proof = read_json(METHODS[ours.ARM][1] / "measurement.json")
    source = Path(proof["attempt"]) / "native"
    manifest = read_json(source / "build.json")
    checked_outputs(source, manifest["files"])
    shutil.copytree(source, destination)
    return next(destination.glob("_cache*.so"))


@contextmanager
def mounts(arm):
    if arm == "moe_infinity":
        from . import infinity_dispatch_repair as repair

        repair.verified_build()
        vendor = baseline.base.infinity
        with patch.object(vendor, "STAGE", repair.STAGE), vendor.mounts():
            yield
    elif arm == "dali":
        original = gamma_async_guard.build_gpu_command

        def build(monitor, argv, **options):
            monitor.extra_mounts.extend(((str(dali.WORK), str(dali.MOUNT), True),
                                         ("/usr/local/cuda-12.8/targets/x86_64-linux/lib", "/dali-cuda12", True)))
            for name in ("bin", "nvvm", "include/crt", "include/cccl"):
                monitor.extra_mounts.append((str(dali.CUDA_COMPILER / name), f"{dali.CUDA13}/{name}", True))
            return original(monitor, argv, **options)

        with patch.object(gamma_async_guard, "build_gpu_command", build):
            yield
    else:
        yield


def worker(path):
    arm = read_json(path)["arm"]
    parent = ROOT / arm
    checked_outputs(SOURCE, read_json(ROOT / "reference.json")["source_sha256"])
    if arm == ours.ARM:
        frozen = archived_module(arm, "finemoe_timing_nodes_1plus3_80.py")
        base = SimpleNamespace(SOURCES=arm_sources(arm), ports=frozen.base.ports,
                               baseline=frozen.base.baseline)
        rebind(frozen.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish, base=base,
               native=SimpleNamespace(build=restore_binary))(path)
    elif arm == "dali":
        rebind(dali.worker, CONFIG=parent / "config.json", PARENT=parent, ENTRY=ENTRY,
               EXECUTION=EXECUTION / "dali-author", publish=partial(publish, arm))(path)
    elif arm == "mixtral_offloading":
        with ExitStack() as stack:
            measure = timed_measure(workload.measure)
            active = False

            def observe(*args):
                nonlocal active
                if not active:
                    stack.enter_context(hf_endpoints())
                    active = True
                return measure(*args)

            stack.enter_context(patch.object(workload, "measure", observe))
            rebind(mixtral.worker, ROOT=parent, publish=partial(publish, arm))(path)
    else:
        runner = authors if arm == "finemoe" else archived_module(arm, "native_author_recheck_80.py")
        wrappers = rebind(runner.supervisors.__wrapped__, ROOT=ROOT, ENTRY=ENTRY, publish=publish)
        moe_worker, port_worker = wrappers()
        if arm == "moe_infinity":
            rebind(moe_worker, SOURCE=arm_sources(arm))(path)
        else:
            base = SimpleNamespace(ROOT=ROOT, SOURCE=arm_sources(arm), child=baseline.base.child)
            rebind(port_worker, base=base)(path)


_generation = _derive(dali.timed_generation, (
    ("def timed_generation(chat):", "def timed_generation(chat, extra):"),
    ("    ), perf_counter_ns=perf_counter_ns, SilentStream=SilentStream)",
     "    ) + extra, perf_counter_ns=perf_counter_ns, SilentStream=SilentStream, native_token=native_token)"),
), native_token=native_token)


def dali_generation(chat):
    return _generation(chat, tuple(
        (left, left + f"\n{indent}native_token(tokens[-1])")
        for indent, left in (
            ("        ", "        tokens.append(int(next_token[0]))\n        # inputs = torch.cat((inputs, next_token.unsqueeze(0).repeat(8,1)), dim=-1)"),
            ("            ", "            tokens.append(int(next_token[0]))\n            seq_length += 1"),
        )
    ))


def run_dali(args):
    path = ROOT / "dali" / "config.json"
    run = _derive(dali.engine, (
        ("            begin = perf_counter_ns()\n"
         "            generated, first_decode, done = generate(model, tokenizer, ids, max_new_tokens=maximum,\n"
         "                                                     chunk_prefill_size=512, use_cuda_graph=False, **options)",
         "            with clock_scope() as clock:\n"
         "                begin = perf_counter_ns()\n"
         "                generated, first_decode, done = generate(model, tokenizer, ids, max_new_tokens=maximum,\n"
         "                                                         chunk_prefill_size=512, use_cuda_graph=False, **options)"),
        ("            atomic_json(folder / f'{index:04d}.json', item)",
         "            item.update(clock.metrics(generated, done))\n"
         "            atomic_json(folder / f'{index:04d}.json', item)"),
    ), CONFIG=path, publish=partial(publish, "dali"), timed_generation=dali_generation, clock_scope=clock_scope)
    run(args.output, args.lease)


def engine(args):
    if args.config is None:
        run_dali(args)
        return
    arm = read_json(args.config)["engine"]
    with hf_endpoints(), ExitStack() as stack:
        if arm == ours.ARM:
            frozen = archived_module(arm, "finemoe_timing_nodes_1plus3_80.py")
            direct = frozen.previous.reference.direct
            original = direct.run_engine
            stack.enter_context(patch.object(direct, "run_engine", rebind(
                original, measure=timed_measure(original.__globals__["measure"]))))
            frozen.run_engine(args)
        elif arm == "moe_infinity":
            stack.enter_context(patch.object(infinity, "measure",
                                             timed_measure(infinity.measure, direct_generate=True)))
            archived_module(arm, "native_author_recheck_80.py").run_engine(args)
        else:
            stack.enter_context(patch.object(workload, "measure", timed_measure(workload.measure)))
            action = fine.run_engine if arm == "finemoe" else archived_module(
                arm, "native_author_recheck_80.py").run_engine
            action(args)


def latency(values):
    return dict(count=len(values), mean=fmean(values), p50=median(values),
                p95=quantiles(values, n=100, method="inclusive")[94])


def read_measurement(arm, cfg, cohort):
    parent = ROOT / arm
    proof_path = parent / "measurement.json"
    owner = read_json(ROOT / "owners" / f"ttft-{arm.replace('_', '-')}.json")
    proof = read_json(proof_path)
    if (owner["sha256"] != sha_file(proof_path) or proof["binding"] != digest(cfg)
            or proof["passed"] is not True or proof["peak_sample_bytes"] > 13_000_000_000):
        raise ValueError(f"{arm} has an invalid measurement receipt")
    checked_outputs(parent, proof["files"])
    rows = rows_from(parent, proof)
    same_cohort(rows, cohort)
    for row in rows:
        n = len(row["generated_ids"])
        first, span = row["ttft_ns"], row["token_span_ns"]
        if (row["decode_steps"] != n - 1 or not 1 <= n <= 65 or first <= 0 or span < 0
                or row["ttft_ms"] != first / 1e6
                or row["tpot_ms"] != (span / (n - 1) / 1e6 if n > 1 else None)):
            raise ValueError(f"{arm} has an invalid token-timing row")
    return rows, proof


def report(configs, history, cohort):
    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    methods, records = {}, []
    lines = [
        "# DeepSeek-V2-Lite · 13 GB · 同序 WildChat 80 题", "",
        "TTFT 从已分词输入进入生成入口计到 CPU 读到首个生成 ID。"
        "TPOT 用首末生成 ID 的到达时间差除以生成 Token 数减一。"
        "只有一个生成 Token 的请求计入 TTFT。两项均按请求等权。"
        "模型加载、分词和请求排队另计。", "",
        "| 方法 | TTFT 均值 ms | TTFT P95 ms | TPOT 均值 ms | TPOT P95 ms | 有效 TPOT 题数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, (label, _, _) in METHODS.items():
        rows, proof = read_measurement(arm, configs[arm], cohort)
        ttft = latency([row["ttft_ms"] for row in rows])
        tpot = latency([row["tpot_ms"] for row in rows if row["tpot_ms"] is not None])
        methods[arm] = dict(ttft=ttft, tpot=tpot, peak_bytes=proof["peak_sample_bytes"],
                            old_decode=history[arm], requests=len(rows),
                            generated_tokens=sum(len(row["generated_ids"]) for row in rows))
        lines.append(f"| {label} | {ttft['mean']:.3f} | {ttft['p95']:.3f} | "
                     f"{tpot['mean']:.3f} | {tpot['p95']:.3f} | {tpot['count']} |")
        for row in rows:
            records.append(dict(method=arm, request_id=row["id"], category=row["category"],
                                generated_tokens=len(row["generated_ids"]), stop=row["stop_reason"],
                                ttft_ms=row["ttft_ms"], tpot_ms=row["tpot_ms"]))
    lines += ["", "各方法沿用各自已冻结的专家缓存和模型路径。HF 生成只在首末读取标量 ID，"
              "DALI 使用原有的 CPU ID 读取时点。P95 用请求级分位数。", "",
              "历史 Mixtral Offloading 的 171.37 ms/Token 对应 P95，均值是 136.045 ms/Token。", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    csv_table(out / "by_request.csv", records)
    atomic_json(out / "metrics.json", dict(methods=methods))
    return {str(p.relative_to(ROOT)): sha_file(p) for p in out.iterdir()}


launch = rebind(authors.launch, UNIT=UNIT, ENTRY=ENTRY)


def run():
    require_controller_limits()
    budget(64 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = ROOT / "complete.json"
        if complete.is_file():
            checked_outputs(ROOT, read_json(complete)["files"])
            return
        configs, history, cohort = configurations()
        names = (Path(__file__).name, "token_endpoint_timing.py")
        snapshot = EXECUTION / "source"
        snapshot.mkdir(exist_ok=True)
        for name in names:
            if not (snapshot / name).exists():
                shutil.copyfile(SOURCE / name, snapshot / name)
        hashes = {name: sha_file(SOURCE / name) for name in names}
        checked_outputs(snapshot, hashes)
        (ROOT / "REPRODUCE.txt").write_text(shlex.join(launch()) + "\n", encoding="utf-8")
        atomic_json(ROOT / "reference.json", dict(histories=history, source_sha256=hashes))
        attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                          ROOT=ROOT, EXECUTION=EXECUTION, budget=budget)
        done = []
        for arm, cfg in configs.items():
            directory = ROOT / arm
            directory.mkdir(exist_ok=True)
            path = directory / "config.json"
            if path.is_file() and read_json(path) != cfg:
                raise ValueError(f"{arm} configuration changed")
            if not path.is_file():
                atomic_json(path, cfg)
            signed = sources_for(arm, cfg)
            if signed:
                arm_sources(arm).mkdir(exist_ok=True)
                for name, source in signed.items():
                    saved = arm_sources(arm) / name
                    if not saved.exists():
                        shutil.copyfile(source, saved)
                checked_outputs(arm_sources(arm), cfg["source_sha256"])
            label = f"ttft-{arm.replace('_', '-')}"
            job = dict(stage=label, arm=arm, policy="frozen_cpu_token_endpoints", round=0, binding=digest(cfg))
            atomic_json(ROOT / "status.json", dict(phase="running", arm=arm, completed=done, at=now()))
            publish(arm, "waiting_for_gpu", requests=80)
            run_stage = rebind(attempt, publish=lambda phase, **details: publish(arm, phase, **details))
            try:
                with mounts(arm):
                    run_stage(label, directory / "measurement.json", None, gpu=True, job=job)
                read_measurement(arm, cfg, cohort)
            except BaseException as error:
                atomic_json(ROOT / "status.json", dict(phase="interrupted", arm=arm, completed=done,
                                                        error=repr(error), at=now()))
                raise
            done.append(arm)
            publish(arm, "complete", completed=80, requests=80)
        files = report(configs, history, cohort)
        checked_outputs(ROOT, files)
        atomic_json(complete, dict(passed=True, requests_per_method=80, files=files, memory=budget(), at=now()))
        atomic_json(ROOT / "status.json", dict(phase="complete", completed=done, at=now()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "launch", "run", "status", "worker", "engine"))
    for field in ("job", "config", "output", "lease", "model", "offload"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "worker":
        worker(args.job)
    elif args.action == "engine":
        engine(args)
    elif args.action == "launch":
        print(shlex.join(launch()))
    elif args.action == "status":
        print(read_json(ROOT / "status.json"))
    elif args.action == "audit":
        configs, history, _ = configurations()
        print(dict(methods={key: digest(cfg) for key, cfg in configs.items()}, memory=budget(64 << 20)))
    else:
        run()


if __name__ == "__main__":
    main()
