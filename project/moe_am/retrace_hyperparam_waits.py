"""Measure explicit weight waits separately from the formal scheduler timing."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean
import subprocess
from time import sleep
from unittest.mock import patch
from uuid import uuid4

from paper80_v2.resident import _derive

from . import deepseek_wildchat_ablation_runtime as base
from . import retrace_hyperparams as main
from . import retrace_hyperparam_system as system
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.retrace_hyperparam_waits'
UNIT = 'moe-retrace-hyperparam-waits-20261212-v1'
ROOT = main.ROOT / 'diagnostics'
EXECUTION = main.EXECUTION / 'diagnostics'
SAMPLE = 8
budget = main.budget
queue = main.queue
launch = rebind(main.launch, ENTRY=ENTRY, UNIT=UNIT)


def status(phase, **values):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **values))


def directory(family, method):
    if family != 'deepseek':
        raise ValueError('Only DeepSeek has the rank-six admission probe')
    return ROOT / 'system' / method


def cohort():
    rows, config = system.cohort()
    by_category = {}
    for row in rows:
        by_category.setdefault(row['category'], row)
    if len(by_category) != SAMPLE:
        raise ValueError('The diagnosis needs one request from each development category')
    selected = list(by_category.values())
    return selected, dict(config, order_sha256=queue.order_sha256([row['id'] for row in selected]))


def build():
    from . import deepseek_token_cache_native as compiler, finemoe_428_trace_native as trace

    source = Path(read_json(main.REFERENCE)['cache_extension']).parent
    queue.checked_outputs(source, read_json(source/'build.json')['files'])
    instrument = rebind(trace.instrument, original=lambda _name, text: text)
    binary = rebind(compiler.build, instrument=instrument)(source, EXECUTION / 'native' / uuid4().hex)
    manifest = binary.parent / 'build.json'
    atomic_json(ROOT / 'native.json', dict(passed=True, binary=str(binary), sha256=sha_file(binary),
                manifest=str(manifest), manifest_sha256=sha_file(manifest)))


def traced_api(native, probability):
    api = base.prefetch_api(native, probability)
    for name in ('prepare_trace', 'begin_trace', 'mark_trace', 'read_trace'):
        setattr(api, name, getattr(native, name))
    return api


def wrap_measure(measure, run):
    from .finemoe_428_trace import with_trace

    emit = _derive(with_trace, (("        result['trace_sha256'] = sha_file(path)",
                                 "        result['trace_sha256'] = sha_file(path)\n"
                                 "        result['trace_path'] = str(path)"),))
    return emit(measure, run.attempt / 'traces')


probe_engine = _derive(base.run_engine, (
    ("    run.progress('measuring')", "    measure = wrap_measure(measure, run)\n    run.progress('diagnosing')"),
), prefetch_api=traced_api, smoke=system.smoke, wrap_measure=wrap_measure)


def build_engine(run, lifetime):
    from . import deepseek_oneahead_groups_80 as one, shifted_rank6_score_13g_80 as rank6

    cfg = run.cfg
    layout = system.TimingLayout(one.PLAN.groups, tuple(cfg['caps']))
    lifetime.enter_context(patch.object(one, 'PLAN', layout))
    lifetime.enter_context(patch.object(rank6, 'LAYERS', tuple(cfg['rank6_layers'])))
    return probe_engine(run, lifetime, budget)


class Requests(system.Requests):
    def progress(self, phase):
        status(phase, arm=self.method, completed=self.index, total=len(self.rows))

    save = _derive(system.Requests.save, (
        ("    record['request_ms'] += times['drain_ms']",
         "    record['request_ms'] += times['drain_ms']\n"
         "    record.update(trace_path=item['trace_path'], trace_sha256=item['trace_sha256'])"),
    ), progress=status)


engine = rebind(system.engine, Requests=Requests, deep_engine=build_engine)
worker = rebind(system.worker, Requests=Requests)
timing_rows = rebind(system.timing_rows, ROOT=ROOT, directory=directory)
stage = _derive(queue.stage_attempt, (
    ("'moe_am.cache_followup_live'", repr(ENTRY)),
    ("if done['passed'] is not True or not usable(path,gpu):",
     "if not usable(path,gpu) or (done['passed'] is not True and not recover_completed(path,job,proof)):"),
    ("        if owner.exists():\n            if read_json(owner)!=accepted:",
     "        if done['passed'] is not True:\n"
     "            accepted['original_guard_revocation_sha256'] = sha_file(path/'complete.json')\n"
     "        if owner.exists():\n            if read_json(owner)!=accepted:"),
    ("            if proof.exists():\n"
     "                raise RuntimeError(f'{label}: scientific result saved but platform revoked before clean exit; inspect {path}')",
     "            if proof.exists():\n                return accept(path)"),
), ROOT=ROOT, EXECUTION=EXECUTION, publish=status, budget=budget,
   recover_completed=rebind(main.recover_completed, TIMING_REQUESTS=SAMPLE))


@contextmanager
def workspace():
    with patch.multiple(queue, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, COUNT=SAMPLE,
                        directory=directory, cohort=cohort, budget=budget):
        yield


def report(rows):
    from .finemoe_428_layer_timeline_report import summarize_request

    output = {}
    lines = ['# DeepSeek 预取超参数的独立权重等待诊断', '',
             '每组选择八类各一题，使用相同的 13 GB 与 428 槽设置。'
             '模型流和 H2D 复制事件在诊断轮读取，时间表与 80 题正式计时分开。', '',
             '| 设置 | 实际权重等待 ms/Token | 未绑定等待次数／Token |',
             '|---|---:|---:|']
    for arm in main.GPU_CASES:
        result = timing_rows(arm, rows)
        if result is None:
            continue
        receipts, _ = result
        requests = []
        for r in receipts:
            p = Path(r['trace_path'])
            totals, layers, _, steps = summarize_request(p, r)
            requests.append(dict(id=r['id'], decode_steps=steps,
                                 wait_ms_per_token=totals['weight_wait']/(1000*steps),
                                 unknown_per_token=totals['unknown_dependencies']/steps,
                                 layers_ms_per_token=[l['weight_wait']/(1000*steps) for l in layers]))
        wait = fmean(r['wait_ms_per_token'] for r in requests)
        unknown = fmean(r['unknown_per_token'] for r in requests)
        output[arm] = dict(wait_ms_per_token=wait, unknown_per_token=unknown, requests=requests)
        lines.append(f'| {arm} | {wait:.3f} | {unknown:.2f} |')
    atomic_json(ROOT / 'metrics.json', output)
    (ROOT / 'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run():
    queue.require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    if (ROOT/'complete.json').exists():
        queue.checked_outputs(ROOT, read_json(ROOT/'complete.json')['files'])
        return
    status('waiting_for_formal_timing')
    while not (main.ROOT / 'complete.json').exists():
        state = read_json(main.ROOT / 'status.json')
        if state['phase'] == 'interrupted':
            raise RuntimeError('Formal timing stopped before the separate diagnostic')
        sleep(15)
    queue.checked_outputs(main.ROOT, read_json(main.ROOT/'complete.json')['files'])
    budget(32 << 20)
    stage('waits-build', ROOT / 'native.json', ['python3', '-B', '-m', ENTRY, 'build'])
    native = read_json(ROOT/'native.json')
    files = {native['binary']: native['sha256'], native['manifest']: native['manifest_sha256']}
    queue.checked_outputs(Path('/'), {path.lstrip('/'): checksum for path, checksum in files.items()})
    rows, order = cohort()
    for arm in main.GPU_CASES:
        cfg = read_json(main.ROOT/'system'/arm/'config.json')
        cfg = dict(cfg, requests=len(rows), request_ids=[r['id'] for r in rows],
                   order_sha256=order['order_sha256'], cache_extension=native['binary'],
                   reference_files={**cfg['reference_files'], **files},
                   queue_sources={**cfg['queue_sources'], Path(__file__).name: sha_file(Path(__file__))})
        folder = directory('deepseek', arm)
        main.freeze(folder/'config.json', cfg)
        label = f'schedule-{arm}'
        status('waiting_for_gpu', arm=arm)
        stage(label, folder/'measurement.json', None, gpu=True,
              job=dict(stage=label, arm=arm, policy='diagnostic', family='deepseek',
                       method=arm, round=0, binding=digest(cfg)))
        report(rows)
    atomic_json(ROOT/'complete.json', dict(passed=True, at=now(),
        files={name: sha_file(ROOT/name) for name in ('summary.md', 'metrics.json')}))
    status('complete', requests=SAMPLE*len(main.GPU_CASES))


def dispatch():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'build', 'worker', 'engine'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        try:
            run()
        except Exception as error:
            status('interrupted', error=repr(error))
            raise
    elif args.action == 'build':
        build()
    else:
        with workspace():
            (worker if args.action == 'worker' else engine)(args.job)


if __name__ == '__main__':
    dispatch()
