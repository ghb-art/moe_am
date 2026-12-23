"""Measure a paper-aligned DALI decode path on the frozen WildChat 80."""

from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import gamma_async_guard, native_dali_author_80 as author
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .dali_paper_runtime import DaliDecode
from .finemoe_residual_report import equal_output, paired
from .native_baselines_report import accepted, csv_table, label, statistics
from .paper1600_run_control import require_controller_limits
from .paper_wildchat_supervisor import budget as stream_budget


ENTRY = "moe_am.native_dali_paper_80"
UNIT = "moe-dali-paper-13g-80-v3"
ARM = "dali"
ROOT = Path("/opt/moe/data/results/deepseek_dali_paper_13g_80_v3")
EXECUTION = ROOT.parent.parent / "execution" / ROOT.name
PARENT = ROOT / ARM
CONFIG = PARENT / "author-config.json"
SOURCE = Path(__file__).parent
FINE = ROOT.with_name("deepseek_finemoe_native428_13g_80_v1")
STAGE = label(ARM)
rebind = author.series.rebind
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)


class NonFinitePrefill(ValueError):
    pass


def publish(phase, **details):
    atomic_json(ROOT / "status.json", dict(phase=phase, at=now(), **details))


def configuration():
    cfg = read_json(author.CONFIG)
    proof = read_json(author.PARENT / "measurement.json")
    if (proof["passed"] is not True or proof["binding"] != digest(cfg)
            or cfg["requests"] != 80 or sha_file(Path(author.__file__)) != cfg["adapter_sha256"]
            or (author.WORK / author.GGUF).stat().st_size != cfg["gguf_bytes"]
            or sha_file(author.ARCHIVE) != cfg["archive_sha256"]):
        raise ValueError("The sealed DALI author workload or artifacts changed")
    checked_outputs(author.PARENT, proof["files"])
    checked_outputs(author.WORK, cfg["author_sha256"])
    names = (Path(__file__).name, Path(author.__file__).name, "dali_paper_runtime.py")
    return dict(cfg, adapter_sha256=sha_file(Path(__file__)),
                source_sha256={name: sha_file(SOURCE / name) for name in names})


worker = _derive(author.worker, (
    ("    checked_outputs(MOUNT, cfg['author_sha256'])",
     "    checked_outputs(Path(__file__).parent, cfg['source_sha256'])\n"
     "    checked_outputs(MOUNT, cfg['author_sha256'])"),
), __file__=__file__, CONFIG=CONFIG, PARENT=PARENT, ENTRY=ENTRY, EXECUTION=EXECUTION, publish=publish)


generation_factory = _derive(author.timed_generation, (
    ("def timed_generation(chat):", "def timed_generation(chat, edits):"),
    ("    ), perf_counter_ns=perf_counter_ns, SilentStream=SilentStream)",
     "    ) + edits, perf_counter_ns=perf_counter_ns, SilentStream=SilentStream, "
     "NonFinitePrefill=NonFinitePrefill)"),
), NonFinitePrefill=NonFinitePrefill)


def timed_generation(chat):
    return generation_factory(chat, (
        ("raise ValueError('DALI prefill produced non-finite logits')",
         "raise NonFinitePrefill('DALI prefill produced non-finite logits')"),
    ))


def inspect_prefill(model, chat, tokenizer, ids, maximum, options, path):
    """Collect finite flags on a separate replay after a failing prefill."""
    import torch
    from expert_cpugpu import KExpertsCPUGPU

    flags = []

    def observe(name, value):
        flags.append((name, torch.isfinite(value).all()))

    def track(name):
        def save(_module, _inputs, value):
            observe(name, value[0] if isinstance(value, tuple) else value)
        return save

    original_cpu = KExpertsCPUGPU.forward_cpu

    def cpu(bank, hidden, routes, weights):
        value = original_cpu(bank, hidden, routes, weights)
        observe(bank.key + ".cpu_experts", value)
        return value

    replay = generation_factory(chat, (
        ("        first_token_time = time.time() - start_time",
         "        return logits\n        first_token_time = time.time() - start_time"),
    ))
    chat.cache_manager.layer_id = chat.cache_manager.token_ind = 0
    chat.cache_manager.reset_score()
    error = None
    with ExitStack() as stack:
        stack.enter_context(patch.object(KExpertsCPUGPU, "forward_cpu", cpu))
        for index, layer in enumerate(model.model.layers):
            prefix = f"layer.{index}."
            modules = [("attention", layer.self_attn), ("mlp", layer.mlp), ("output", layer)]
            if index:
                modules.append(("routed", layer.mlp.experts))
            for name, module in modules:
                stack.callback(module.register_forward_hook(track(prefix + name)).remove)
        stack.callback(model.lm_head.register_forward_hook(track("lm_head")).remove)
        try:
            replay(model, tokenizer, ids, max_new_tokens=maximum,
                   chunk_prefill_size=512, use_cuda_graph=False, **options)
        except Exception as exc:
            error = repr(exc)
    torch.cuda.synchronize()
    finite = {name: bool(value.item()) for name, value in flags}
    atomic_json(path, dict(error=error, finite=finite,
                          first_nonfinite=next((name for name, ok in finite.items() if not ok), None)))


engine = _derive(author.engine, (
    ("    rows = series.previous.load_cohort(cfg)",
     "    rows = series.previous.load_cohort(cfg)\n"
     "    if any(not 1 <= len(row['input_ids']) <= 512 for row in rows):\n"
     "        raise ValueError('DALI requires one prefill forward per request')"),
    ("    torch.cuda.empty_cache()",
     "    pipeline = DaliDecode(model, chat, output)\n"
     "    torch.cuda.empty_cache()"),
    ("planner='author CUDA greedy assignment'",
     "planner='DALI Algorithm 1 with local CPU, cached GPU and H2D costs',\n"
     "                    decode_execution='CPUInfer submit, GPU experts and next Gate, then CPU join'"),
    ("            begin = perf_counter_ns()\n"
     "            generated, first_decode, done = generate(model, tokenizer, ids, max_new_tokens=maximum,\n"
     "                                                     chunk_prefill_size=512, use_cuda_graph=False, **options)",
     "            try:\n"
     "                with pipeline.request(verify=phase == 'smoke'):\n"
     "                    begin = perf_counter_ns()\n"
     "                    generated, first_decode, done = generate(model, tokenizer, ids, max_new_tokens=maximum,\n"
     "                                                             chunk_prefill_size=512, use_cuda_graph=False, **options)\n"
     "            except NonFinitePrefill:\n"
     "                inspect_prefill(model, chat, tokenizer, ids, maximum, options,\n"
     "                                output / f'{phase}-{index:04d}-prefill-diagnostic.json')\n"
     "                raise\n"
     "            if pipeline.step != len(generated) - 1:\n"
     "                raise ValueError('DALI decode steps differ from generated token count')"),
    ("                        input_ids_sha256=row['input_ids_sha256'], generated_ids=generated,",
     "                        input_ids_sha256=row['input_ids_sha256'], generated_ids=generated,\n"
     "                        routing=dict(pipeline.stats),"),
), CONFIG=CONFIG, publish=publish, DaliDecode=DaliDecode, timed_generation=timed_generation,
    NonFinitePrefill=NonFinitePrefill, inspect_prefill=inspect_prefill)


def read_author(cohort):
    proof = read_json(author.PARENT / "measurement.json")
    checked_outputs(author.PARENT, proof["files"])
    path = Path(proof["attempt"]) / "formal"
    rows = [read_json(path / f"{i:04d}.json") for i in range(len(cohort))]
    for current, old in zip(cohort, rows, strict=True):
        if any(current[k] != old[k] for k in ("id", "input_ids_sha256")):
            raise ValueError("The old DALI comparison uses a different input order")
    return rows, proof


def report(cfg):
    cohort = author.series.previous.load_cohort(cfg)
    read = rebind(accepted, BASE=SimpleNamespace(ROOT=ROOT))
    rows, proof, final = read(ARM, cohort)
    attempt = Path(proof["attempt"])
    smoke = [read_json(attempt / "smoke" / f"{i:04d}.json") for i in range(2)]
    same_schedule_checks = sum(row["routing"].get("serial_checks", 0) for row in smoke)
    if (proof["binding"] != digest(cfg) or final["reserved_peak_bytes"] > cfg["allocator_bytes"]
            or same_schedule_checks == 0
            or any(row["routing"].get("serial_checks", 0) != row["decode_steps"] * 26 for row in smoke)
            or any(row["routing"].get("serial_checks", 0) for row in rows)):
        raise ValueError("DALI timing or serial smoke receipts are incomplete")
    old, old_proof = read_author(cohort)
    fine, fine_proof, _ = rebind(accepted, BASE=SimpleNamespace(ROOT=FINE))("finemoe", cohort)
    references = {"author_port": old, "finemoe428": fine}
    names = {"dali": "论文调度 DALI（本轮）", "author_port": "原 DALI 接入（历史）",
             "finemoe428": "FineMoE 激活图 428 全局槽（历史）"}
    peak = {"dali": proof["peak_sample_bytes"], "author_port": old_proof["peak_sample_bytes"],
            "finemoe428": fine_proof["peak_sample_bytes"]}
    methods = {key: dict(statistics(group), peak_bytes=peak[key])
               for key, group in {"dali": rows, **references}.items()}
    comparisons = {
        key: dict(paired=paired(rows, group),
                  equal_outputs=sum(equal_output(a, b) for a, b in zip(rows, group, strict=True)))
        for key, group in references.items()
    }
    keys = ("cpu_experts", "gpu_experts", "gpu_cache_hits", "demand_copies", "prefetch_copies",
            "prefetch_used", "prefetch_ready", "prefetch_unused", "cache_copies")
    routing = {key: sum(row["routing"].get(key, 0) for row in rows) for key in keys}
    if (routing["cpu_experts"] + routing["gpu_experts"] != methods["dali"]["decode_tokens"] * 26 * 6
            or routing["prefetch_used"] + routing["prefetch_unused"] != routing["prefetch_copies"]
            or sum(routing[k] for k in ("gpu_cache_hits", "demand_copies", "prefetch_used"))
            != routing["gpu_experts"]):
        raise ValueError("DALI physical transfers or original expert accesses do not reconcile")

    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    atomic_json(out / "metrics.json", dict(methods=methods, comparisons=comparisons, routing=routing,
                serial_checks=same_schedule_checks, costs=read_json(attempt / "decode-costs.json"),
                settings=final["settings"]))
    csv_table(out / "by_request.csv", [
        dict(id=row["id"], category=row["category"], decode_steps=row["decode_steps"],
             decode_ms=row["decode_ms"], request_ms=row["request_ms"],
             **{key: row["routing"].get(key, 0) for key in keys}) for row in rows
    ])
    lines = [
        "# DALI 论文调度 · DeepSeek-V2-Lite · 13 GB · 80 题", "",
        "沿用同序 WildChat 输入、作者 KTransformers CPUInfer / Marlin INT4 专家、原 prefill 路径和真实 Gate。"
        "Decode 按论文 Algorithm 1 分派，已就绪权重的搬运成本为零。"
        "CPUInfer 提交任务后即提交 GPU 专家与下一层预测，再合并 CPU 结果。"
        "缺失权重由传输流搬运，GPU 只等待本层实际使用的专家。", "",
        "每层 32 缓存、窗口 4、最多替换 8 和预取 Top-4 沿用论文图 12 的 DeepSeek 设置。"
        "单 token 的预测工作量并列时用 Gate 权重排序。独立残差校准使用既有 DeepSeek Base 校准集。", "",
        "| 方法 | Decode ms/Token | Token/s | 请求秒 | 显存采样峰值 GB |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, metrics in methods.items():
        lines.append(f"| {names[key]} | {metrics['decode_ms_per_token']:.3f} | "
                     f"{metrics['aggregate_tokens_per_second']:.2f} | {metrics['full_request_ms'] / 1000:.3f} | "
                     f"{metrics['peak_bytes'] / 1e9:.3f} |")
    lines.append("")
    for key, result in comparisons.items():
        mean, low, high = result["paired"]["difference_and_ci95_ms"]
        lines.append(f"- 相对{names[key]}，本轮差值 {mean:+.3f} ms/Token，"
                     f"配对 95% 区间 [{low:+.3f}, {high:+.3f}]。生成及停止一致 {result['equal_outputs']}/80 题。")
    lines += [
        "", f"短测在固定真实路由与 CPU/GPU 分派下逐位核对了 {same_schedule_checks} 个层步。"
        "正式计时每组一轮。两套量化专家算子随分派变化可能产生不同生成轨迹。"
        "正式计时保留请求级搬运计数，阶段重叠时长未单独计时。", "",
        "[论文 §4 与 §6](https://arxiv.org/html/2602.03495v1#S4)", "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    fixed = (CONFIG, PARENT / "measurement.json", ROOT / "REPRODUCE.txt",
             ROOT / "owners" / (STAGE + ".json"), *out.iterdir())
    return {**{str(path.relative_to(ROOT)): sha_file(path) for path in fixed},
            **{str(Path(ARM) / key): value for key, value in proof["files"].items()}}


launch = rebind(author.launch, UNIT=UNIT, ENTRY=ENTRY)


def run():
    require_controller_limits()
    budget(32 << 20)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    PARENT.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sealed = ROOT / "complete.json"
        if sealed.exists():
            checked_outputs(ROOT, read_json(sealed)["files"])
            return
        cfg = configuration()
        if CONFIG.exists() and read_json(CONFIG) != cfg:
            raise ValueError("The frozen DALI paper configuration changed")
        if not CONFIG.exists():
            atomic_json(CONFIG, cfg)
        snapshot = EXECUTION / "source"
        snapshot.mkdir(exist_ok=True)
        for name in cfg["source_sha256"]:
            if not (snapshot / name).exists():
                shutil.copyfile(SOURCE / name, snapshot / name)
        checked_outputs(snapshot, cfg["source_sha256"])
        (ROOT / "REPRODUCE.txt").write_text(shlex.join(launch()) + "\n", encoding="utf-8")
        attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                          ROOT=ROOT, EXECUTION=EXECUTION, budget=budget,
                          publish=lambda _method, phase, **details: publish(phase, **details))
        original = gamma_async_guard.build_gpu_command

        def build(monitor, argv, **options):
            monitor.extra_mounts.extend(((str(author.WORK), str(author.MOUNT), True),
                                         ("/usr/local/cuda-12.8/targets/x86_64-linux/lib", "/dali-cuda12", True)))
            for name in ("bin", "nvvm", "include/crt", "include/cccl"):
                monitor.extra_mounts.append((str(author.CUDA_COMPILER / name), f"{author.CUDA13}/{name}", True))
            return original(monitor, argv, **options)

        job = dict(stage=STAGE, policy="paper_dali", arm=ARM, round=0, binding=digest(cfg))
        publish("waiting_for_gpu", requests=80)
        try:
            with patch.object(gamma_async_guard, "build_gpu_command", build):
                attempt(STAGE, PARENT / "measurement.json", None, gpu=True, job=job)
            files = report(cfg)
            checked_outputs(ROOT, files)
            usage = budget()
            atomic_json(sealed, dict(passed=True, requests=80, files=files, usage=usage, at=now()))
            publish("complete", requests=80, completed=80)
        except BaseException as error:
            publish("interrupted", error=repr(error))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "launch", "run", "status", "worker", "engine"))
    for option in ("job", "output", "lease"):
        parser.add_argument("--" + option, type=Path)
    args = parser.parse_args()
    if args.action == "launch":
        print(shlex.join(launch()))
    elif args.action == "audit":
        print(dict(binding=digest(configuration()), memory=budget(32 << 20)))
    elif args.action == "status":
        path = ROOT / "status.json"
        print(read_json(path) if path.exists() else {"phase": "not_started"})
    elif args.action == "worker":
        worker(args.job)
    elif args.action == "engine":
        engine(args.output, args.lease)
    else:
        run()


if __name__ == "__main__":
    main()
