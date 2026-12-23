"""Measure the three FineMoE scheduling changes on the same 80 prompts."""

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

from . import finemoe_probability_428_80 as reference
from . import finemoe_timing_nodes_native as native
from .common import atomic_json, digest, now, read_json, sha_file


ENTRY = "moe_am.finemoe_timing_nodes_80"
UNIT = "moe-finemoe-timing-nodes-428-80-v1"
ROOT = reference.ROOT.with_name("deepseek_finemoe_timing_nodes_428_80_v1")
EXECUTION = reference.EXECUTION.with_name(ROOT.name)
ARMS = {
    "control": 0,
    "demand_batch": native.DEMAND_BATCH,
    "copy_tail": native.COPY_TAIL,
    "gate_cutoff": native.GATE_CUTOFF,
    "combined": native.DEMAND_BATCH | native.COPY_TAIL | native.GATE_CUTOFF,
}
SMOKE = {"control", "combined"}
NEW_LIMIT = 128 << 20
base = reference.base
rebind = reference.rebind
checked = reference.direct.prior.checked_outputs
REFERENCE_FIELDS = ("native_ids", "ranked_ids")


def budget(additional=0):
    usage = base.stream_budget(additional, root=ROOT, execution=EXECUTION)
    if usage["new_bytes"] + additional > NEW_LIMIT:
        raise RuntimeError("The timing-node experiment would exceed 128 MiB")
    return usage


def publish(arm, phase, **details):
    atomic_json(ROOT / "status.json", dict(arm=arm, phase=phase, at=now(), **details))


def configuration():
    path = reference.DIRECTORY / "config.json"
    receipt = reference.DIRECTORY / "measurement.json"
    complete = reference.ROOT / "complete.json"
    metrics = reference.ROOT / "report/metrics.json"
    cfg, proof, seal = map(read_json, (path, receipt, complete))
    reference.validate_policy(cfg)
    if (cfg["requests"] != 80 or seal["passed"] is not True or seal["requests"] != 80
            or proof["passed"] is not True or proof["binding"] != digest(cfg)):
        raise ValueError("The sealed 428-slot FineMoE reference is required")
    checked(reference.ROOT, seal["files"])
    checked(reference.DIRECTORY, proof["files"])
    cfg["artifacts"].update({str(p): sha_file(p) for p in (path, receipt, complete, metrics)})
    sources = (Path(__file__), Path(native.__file__),
               base.SOURCES / "finemoe_timing_nodes_runtime.py",
               base.SOURCES / "finemoe_timing_nodes_report.py")
    cfg["source_sha256"].update({p.name: sha_file(p) for p in sources})
    checked(base.SOURCES, cfg["source_sha256"])
    cfg.update(fine_reference_attempt=proof["attempt"], timing_probes=False)
    return {arm: dict(cfg, engine=arm, timing_nodes=nodes, smoke_requests=2 if arm in SMOKE else 0)
            for arm, nodes in ARMS.items()}


def verify_request(row, phase, index, cfg):
    reference.direct.verify_request(row, phase, index, cfg)
    for key in REFERENCE_FIELDS:
        row[key + "_sha256"] = digest(row.pop(key))


def worker(job):
    supervisor = _derive(base.ports.worker, (
        ("    peak = 0",
         "    check_lease(lease)\n"
         '    binary = native.build(Path(cfg["author_path"]), folder / "native")\n'
         '    env["FINEMOE_RESIDUAL_NATIVE"] = str(binary)\n'
         "    peak = 0"),
        ("('smoke', 2)", "('smoke', cfg['smoke_requests'])"),
        ("            check_lease(lease)\n            publish",
         "            if not count:\n                continue\n"
         "            check_lease(lease)\n            publish"),
        ("'moe_am.' + cfg['module'], '--config'", f'{ENTRY!r}, "engine", "--config"'),
        ("base.child(args, folder / f'{phase}.log', env, lease, sample)",
         "base.child(args, folder / f'{phase}.log', env, lease, sample, "
         "timeout=600 if phase == 'smoke' else None)"),
    ), base=SimpleNamespace(ROOT=ROOT, SOURCE=base.SOURCES, child=base.baseline.base.child),
        publish=publish, native=native)
    supervisor(job)


def run_engine(args):
    cfg = read_json(args.config)
    arm = cfg["engine"]
    if cfg["timing_nodes"] != ARMS[arm] or cfg["timing_probes"]:
        raise ValueError("Wrong timing mode for this measurement")
    with ExitStack() as stack:
        def install(path):
            extension = native.install(path)
            from . import finemoe_probability_runtime as runtime
            from .finemoe_timing_nodes_runtime import FineMoETimingNodes

            stack.enter_context(patch.multiple(runtime, LAYER_SLOT_COUNTS=reference.LAYER_SLOTS,
                                               FineMoEProbability=FineMoETimingNodes))
            return extension

        engine = rebind(reference.direct.run_engine, ARM=arm, copies=SimpleNamespace(install=install),
                        budget=budget, verify_request=verify_request,
                        validate_policy=reference.validate_policy)
        engine(args)


launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
status = rebind(base.status, ROOT=ROOT)


def report(cfgs):
    from .finemoe_timing_nodes_report import summarize

    return summarize(ROOT, cfgs)


def run():
    base.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = ROOT / "complete.json"
        if completed.is_file():
            checked(ROOT, read_json(completed)["files"])
            return
        cfgs = configuration()
        budget(32 << 20)
        (ROOT / "REPRODUCE.txt").write_text(shlex.join(launch()) + "\n", encoding="utf-8")
        snapshot = EXECUTION / "source"
        snapshot.mkdir(exist_ok=True)
        for name in cfgs["control"]["source_sha256"]:
            source, saved = base.SOURCES / name, snapshot / name
            if saved.exists() and sha_file(source) != sha_file(saved):
                raise ValueError("The archived experiment source changed")
            if not saved.exists():
                shutil.copyfile(source, saved)
        checked(snapshot, cfgs["control"]["source_sha256"])
        for arm, cfg in cfgs.items():
            path = ROOT / arm / "config.json"
            if path.exists() and read_json(path) != cfg:
                raise ValueError("The frozen timing policy changed")
            if not path.exists():
                atomic_json(path, cfg)
            label = base.tables.label(arm)
            attempt = _derive(reference.direct.prior.stage_attempt,
                              (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                              ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, arm))
            publish(arm, "waiting_for_gpu", requests=80)
            try:
                attempt(label, path.with_name("measurement.json"), None, gpu=True,
                        job=dict(stage=label, policy=arm, arm=arm, round=0, binding=digest(cfg)))
            except BaseException as error:
                publish(arm, "interrupted", error=repr(error))
                raise
        publish(None, "report")
        files = report(cfgs)
        checked(ROOT, files)
        usage = budget()
        atomic_json(completed, dict(passed=True, requests_per_policy=80, memory=usage, files=files, at=now()))
        publish(None, "complete", requests_per_policy=80, methods=list(ARMS))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "launch", "run", "status", "report", "worker", "engine"))
    for name in ("job", "config", "output", "lease", "model"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "worker":
        worker(args.job)
    elif args.action == "engine":
        run_engine(args)
    elif args.action == "run":
        run()
    elif args.action == "report":
        complete = ROOT / "complete.json"
        if complete.exists():
            checked(ROOT, read_json(complete)["files"])
        else:
            report(configuration())
    elif args.action == "launch":
        print(shlex.join(launch()))
    elif args.action == "audit":
        print({arm: digest(cfg) for arm, cfg in configuration().items()}, budget(32 << 20))
    else:
        print(status())


if __name__ == "__main__":
    main()
