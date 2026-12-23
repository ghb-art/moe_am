"""Compare probability eviction with probability plus recent-use protection."""

from argparse import ArgumentParser
import fcntl
from functools import partial
from pathlib import Path
from random import Random
import shlex
import shutil
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import finemoe_eviction_history_native as native
from . import finemoe_probability_80 as direct
from .common import atomic_json, digest, now, read_json, sha_file


ENTRY = "moe_am.finemoe_eviction_history_80"
UNIT = "moe-finemoe-eviction-history-13g-80-v1"
ROOT = direct.ROOT.with_name("deepseek_finemoe_eviction_history_13g_80_v1")
EXECUTION = direct.EXECUTION.with_name(ROOT.name)
ARMS = {"probability": "概率", "recent_use": "概率＋LRU＋近期 LFU"}
base = direct.base
rebind = direct.rebind
budget = partial(base.stream_budget, root=ROOT, execution=EXECUTION)


def publish(arm, phase, **details):
    atomic_json(ROOT / "status.json", dict(arm=arm, phase=phase, at=now(), **details))


def configuration():
    prior = read_json(direct.ROOT / "complete.json")
    if not prior["passed"] or prior["requests"] != 80:
        raise ValueError("The 71.184 ms/Token FineMoE migration is required")
    direct.prior.checked_outputs(direct.ROOT, prior["files"])
    cfg = direct.configuration()
    proof = direct.DIRECTORY / "measurement.json"
    old = read_json(proof)
    if not old["passed"] or old["binding"] != digest(cfg):
        raise ValueError("The archived FineMoE workload or settings changed")
    direct.prior.checked_outputs(direct.DIRECTORY, old["files"])
    cfg["fine_reference_attempt"] = old["attempt"]
    references = (proof, direct.ROOT / "complete.json", direct.DIRECTORY / "config.json")
    cfg["artifacts"].update({str(p): sha_file(p) for p in references})
    names = (Path(__file__).name, Path(native.__file__).name, "finemoe_eviction_history_runtime.py")
    cfg["source_sha256"].update({name: sha_file(base.SOURCES / name) for name in names})
    cfg["eviction_history"] = dict(window=16, per_feature_weight=1 / 128, real_decode_only=True,
                                   mode="prefetch_victim_score", tie_break="existing LRU")
    return cfg


launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
status = rebind(base.status, ROOT=ROOT)
worker = rebind(base.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish, copies=native)
run_engine = _derive(base.run_engine, (
    ("    verify_layout(", "    validate_policy(cfg)\n    verify_layout("),
    ("    from .finemoe_residual_runtime import FineMoEResidual",
     "    from .finemoe_eviction_history_runtime import FineMoEEvictionHistory as FineMoEResidual"),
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
    ("{ARM} {index + 1}", '{cfg["engine"]} {index + 1}'),
), copies=native, budget=budget, validate_policy=direct.validate_policy, verify_request=direct.verify_request)


def sum_counters(layers):
    layers = tuple(layers)
    return {key: sum(row[key] for row in layers) for key in native.COUNTERS}


def paired_delta(before, after):
    changes = [b - a for a, b in zip(before, after, strict=True)]
    rng = Random(17)
    samples = sorted(fmean(rng.choices(changes, k=len(changes))) for _ in range(2000))
    return dict(per_request=fmean(changes), lower95=samples[50], upper95=samples[1949])


def report(cfg):
    expected = base.baseline.load_cohort(cfg)
    accepted = rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=ROOT))
    totals, rows_by_arm, by_request, by_layer = {}, {}, [], []
    for arm, label in ARMS.items():
        rows, proof, final = accepted(arm, expected)
        settings = final["settings"]
        if (settings["layer_slots"] != cfg["layer_slots"] or settings["capacity"] != cfg["expert_slots"]
                or settings["use_eviction_history"] is not (arm == "recent_use")
                or not all(row["fine_reference_verified"] for row in rows)):
            raise ValueError("Wrong FineMoE policy or route reference in the measurement")
        rows_by_arm[arm] = rows
        totals[arm] = dict(base.tables.statistics(rows),
                           peak_sample_bytes=proof["peak_sample_bytes"], settings=settings)
        layers = [sum_counters(row["eviction_by_layer"][layer] for row in rows) for layer in range(26)]
        totals[arm].update(sum_counters(layers))
        if not totals[arm]["prefetch_evictions"]:
            raise ValueError("The eviction policy was not exercised")
        totals[arm].update(demand_per_request=fmean(row["decode_demand_copies"] for row in rows),
                           prefetch_per_request=fmean(row["decode_prefetch_copies"] for row in rows))
        by_layer.extend(dict(policy=label, physical_layer=i, **counts) for i, counts in enumerate(layers, 1))
        for row in rows:
            by_request.append(dict(policy=label, id=row["id"], category=row["category"],
                                   decode_steps=row["decode_steps"], decode_ms=row["decode_ms"],
                                   decode_demand_copies=row["decode_demand_copies"],
                                   decode_prefetch_copies=row["decode_prefetch_copies"],
                                   **sum_counters(row["eviction_by_layer"])))
    changes = {}
    for key in ("evicted_and_selected", "evicted_and_missing", "evicted_and_demand_reloaded"):
        values = [[sum(layer[key] for layer in row["eviction_by_layer"]) for row in rows_by_arm[arm]]
                  for arm in ARMS]
        changes[key] = paired_delta(*values)
    path = ROOT / "report"
    path.mkdir(exist_ok=True)
    base.tables.csv_table(path / "by_request.csv", by_request)
    base.tables.csv_table(path / "by_layer.csv", by_layer)
    atomic_json(path / "metrics.json", dict(policies=totals, paired_history_minus_probability=changes,
                window=cfg["eviction_history"], paired_seed=17, formal_requests_per_policy=80))
    lines = [
        "# FineMoE 同层专家换出对照", "",
        "两种规则各运行同序 80 题。两组均使用 13 GB 采样目标、256 个分层槽、相同的预测和预取调度。"
        "新增组只在预取选换出对象时，为过去 16 个真实 decode Token 中用过的专家加分。"
        "最近一次使用的加分随年龄线性下降，频次按窗口内被真实 Gate 选中的次数计算，两项合计至多 1/64。", "",
        "| 策略 | 预取换出 | 被换出且真实选中 | 选中时仍缺失 | 实际按需重载 | 每题按需复制 | 每题预取复制 | Decode ms/Token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in ARMS.items():
        m = totals[arm]
        lines.append(f"| {label} | {m['prefetch_evictions']:,} | {m['evicted_and_selected']:,} | "
                     f"{m['evicted_and_missing']:,} | {m['evicted_and_demand_reloaded']:,} | "
                     f"{m['demand_per_request']:.1f} | {m['prefetch_per_request']:.1f} | {m['decode_ms_per_token']:.3f} |")
    delta = changes["evicted_and_missing"]
    lines += ["", "同一 Token、同一物理层内按专家去重。预取只能换出已就绪且可复用的槽。"
              "真实 Gate 的专家列表交给原生缓存、首次按需获取前读取状态。"
              "该检查点之后的预取换出单列，已经重新调入的专家仍计入被换出且真实选中。",
              f"每题选中时仍缺失的配对差值为 {delta['per_request']:+.3f}，"
              f"95% 请求 bootstrap 区间 [{delta['lower95']:+.3f}, {delta['upper95']:+.3f}]。",
              "两组的生成 Token、真实路由和预测排序均逐题与封存的同引擎结果核对。"
              "单轮计时包含同样的原生计数。", ""]
    (path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return {str(p.relative_to(ROOT)): sha_file(p) for p in path.iterdir()}


def run():
    base.require_controller_limits()
    cfg = configuration()
    budget(64 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / "complete.json").is_file():
            direct.prior.checked_outputs(ROOT, read_json(ROOT / "complete.json")["files"])
            return
        snapshot = EXECUTION / "source"
        snapshot.mkdir(exist_ok=True)
        for name in cfg["source_sha256"]:
            shutil.copyfile(base.SOURCES / name, snapshot / name)
        (ROOT / "REPRODUCE.txt").write_text(shlex.join(launch()) + "\n", encoding="utf-8")
        for arm in ARMS:
            path = ROOT / arm / "config.json"
            local = dict(cfg, engine=arm, use_eviction_history=arm == "recent_use")
            if path.is_file() and read_json(path) != local:
                raise ValueError("The frozen eviction comparison changed")
            atomic_json(path, local)
            label = base.tables.label(arm)
            stage = _derive(direct.prior.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                            ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, arm))
            publish(arm, "waiting_for_gpu", requests=80)
            try:
                stage(label, path.with_name("measurement.json"), None, gpu=True,
                      job=dict(stage=label, policy=arm, arm=arm, round=0, binding=digest(local)))
            except BaseException as error:
                publish(arm, "interrupted", error=repr(error))
                raise
        files = report(cfg)
        atomic_json(ROOT / "complete.json", dict(passed=True, requests_per_policy=80, files=files, at=now()))
        publish(None, "complete", requests_per_policy=80)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "run", "status", "launch", "worker", "engine", "report"))
    for field in ("job", "config", "output", "lease", "model"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "worker":
        worker(args.job)
    elif args.action == "engine":
        run_engine(args)
    elif args.action == "run":
        run()
    elif args.action == "report":
        report(configuration())
    elif args.action == "launch":
        print(shlex.join(launch()))
    elif args.action == "audit":
        cfg = configuration()
        print(dict(requests=cfg["requests"], policies=list(ARMS), binding=digest(cfg), capacity=budget(64 << 20)))
    else:
        print(status())


if __name__ == "__main__":
    main()
