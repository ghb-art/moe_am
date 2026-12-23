"""Layer-by-layer diagnostic for the two frozen 428-slot FineMoE policies."""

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

from . import finemoe_428_trace_native as native
from . import finemoe_demand_428_80 as demand
from . import finemoe_probability_428_80 as prefetch
from .common import atomic_json, digest, now, read_json, sha_file
from .finemoe_428_trace import with_trace


ENTRY = 'moe_am.finemoe_428_layer_timeline'
UNIT = 'moe-finemoe-428-layer-timeline-v1'
ROOT = demand.ROOT.with_name('deepseek_finemoe_428_layer_timeline_v1')
EXECUTION = demand.EXECUTION.with_name(ROOT.name)
ARMS = {'lru_trace428': demand, 'prefetch_trace428': prefetch}
base = prefetch.base
rebind = prefetch.rebind
budget = partial(base.stream_budget, root=ROOT, execution=EXECUTION)


def publish(arm, phase, **details):
    atomic_json(ROOT / 'status.json', dict(arm=arm, phase=phase, at=now(), **details))


def configuration(arm):
    experiment = ARMS[arm]
    path = experiment.DIRECTORY / 'config.json'
    proof_path = experiment.DIRECTORY / 'measurement.json'
    completed = experiment.ROOT / 'complete.json'
    cfg, proof, seal = map(read_json, (path, proof_path, completed))
    prefetch.validate_policy(cfg)
    if not seal['passed'] or not proof['passed'] or seal['requests'] != 80 or proof['binding'] != digest(cfg):
        raise ValueError('A diagnostic must use the sealed 428-slot comparison')
    checked = prefetch.direct.prior.checked_outputs
    checked(experiment.ROOT, seal['files'])
    checked(experiment.DIRECTORY, proof['files'])
    files = (path, proof_path, completed, experiment.ROOT / 'report/metrics.json')
    sources = (Path(__file__).name, 'finemoe_428_trace.py', 'finemoe_428_trace_native.py',
               'finemoe_428_layer_timeline_report.py')
    cfg['source_sha256'].update({name: sha_file(base.SOURCES / name) for name in sources})
    cfg['artifacts'].update({str(p): sha_file(p) for p in files})
    checked(base.SOURCES, cfg['source_sha256'])
    return dict(cfg, engine=arm, fine_reference_attempt=proof['attempt'], timeline=True,
                uninstrumented_reference=str(experiment.ROOT / 'report/metrics.json'))


worker = rebind(base.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish, copies=native)


def run_engine(args):
    cfg = read_json(args.config)
    arm = cfg['engine']
    measure = with_trace(base.measure, args.output)
    if ARMS[arm] is demand:
        shared = SimpleNamespace(workload=base.workload, baseline=base.baseline,
                                 verify_layout=base.verify_layout, measure=measure)
        return rebind(demand.run_engine, ARM=arm, base=shared, native=native)(args)

    with ExitStack() as stack:
        def install(path):
            extension = native.install(path)
            from . import finemoe_probability_runtime as runtime

            stack.enter_context(patch.object(runtime, 'LAYER_SLOT_COUNTS', prefetch.LAYER_SLOTS))
            return extension

        engine = rebind(prefetch.direct.run_engine, ARM=arm, copies=SimpleNamespace(install=install),
                        measure=measure, budget=budget, validate_policy=prefetch.validate_policy)
        engine(args)


launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)


def report():
    from .finemoe_428_layer_timeline_report import summarize

    return summarize(ROOT, ARMS)


def run():
    base.require_controller_limits()
    cfgs = {arm: configuration(arm) for arm in ARMS}
    budget(128 << 20)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / 'complete.json').is_file():
            prefetch.direct.prior.checked_outputs(ROOT, read_json(ROOT / 'complete.json')['files'])
            return
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        for arm, cfg in cfgs.items():
            path = ROOT / arm / 'config.json'
            if path.is_file() and read_json(path) != cfg:
                raise ValueError('The matched diagnostic configuration changed')
            atomic_json(path, cfg)
            for name in cfg['source_sha256']:
                shutil.copyfile(base.SOURCES / name, snapshot / name)
            label = base.tables.label(arm)
            attempt = _derive(prefetch.direct.prior.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                              ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, arm))
            publish(arm, 'waiting_for_gpu', requests=80)
            try:
                attempt(label, path.with_name('measurement.json'), None, gpu=True,
                        job=dict(stage=label, policy=arm, arm=arm, round=0, binding=digest(cfg)))
            except BaseException as error:
                publish(arm, 'interrupted', error=repr(error))
                raise
        files = report()
        budget()
        atomic_json(ROOT / 'complete.json', dict(passed=True, requests_per_policy=80, files=files, at=now()))
        publish(None, 'complete', requests_per_policy=80)


status = rebind(base.status, ROOT=ROOT)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'status', 'report', 'worker', 'engine'))
    for name in ('job', 'config', 'output', 'lease', 'model'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.action == 'engine':
        run_engine(args)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        report()
    elif args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        print({arm: digest(configuration(arm)) for arm in ARMS}, budget(128 << 20))
    else:
        print(status())


if __name__ == '__main__':
    main()
