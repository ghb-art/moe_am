"""Measure native Gate return through demand registration on the 13 GB layout."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_13g as trial, warm_block_native_ids as native
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .gap80_probe import _offset


ROOT = trial.ROOT.with_name('deepseek_shifted_gate_register_13g_v1')
EXECUTION = trial.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_gate_register'
UNIT = 'moe-deepseek-shifted-gate-register-v1'
METHODS = ('demand', 'shifted')
REQUESTS = 4
SOURCES = (*trial.SOURCES, Path(native.__file__), Path(__file__))
CPU_MARKS = ('transfer_start', 'transfer_end', 'ids_ready', 'demand_start', 'demand_registered')
METRICS = ('gate_return_to_id_copy', 'id_copy_and_wait', 'make_id_list', 'make_demand_keys',
           'register_demand', 'gpu_gate_to_id_return', 'gpu_id_return_to_registered')
rebind = trial.base.rebind
budget = rebind(trial.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(trial.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


class HostTrace:
    """Keep CPU dispatch stamps and bracket the ID return on the model stream."""

    def __init__(self, trace):
        self.trace = trace
        self.gpu_marks = {}
        self.dispatch = None

    def after_stamp(self, step, layer, name):
        if step is None or name not in ('transfer_end', 'demand_registered'):
            return
        event, started = self.trace.model.mark()
        self.gpu_marks[step, layer, name] = event, perf_counter_ns() - started

    def resolve(self, result):
        timeline = self.trace.resolve(result)
        rows = []
        if self.dispatch is None or len(self.dispatch.stamps) != result['decode_steps'] * 26:
            raise ValueError('Incomplete native demand timing')
        for (step, layer), stamps in sorted(self.dispatch.stamps.items()):
            gate, gate_return = self.trace.model.layers[step, layer]['gate_end']
            returned, record_cost = self.gpu_marks[step, layer, 'transfer_end']
            registered, _ = self.gpu_marks[step, layer, 'demand_registered']
            cpu = [gate_return, *(stamps[k] for k in CPU_MARKS)]
            durations = [end - start for start, end in zip(cpu[:-1], cpu[1:], strict=True)]
            durations[2] -= record_cost
            gpu = [_offset(gate, returned), _offset(returned, registered)]
            if min(*durations, *gpu) < 0:
                raise ValueError('Reversed Gate or demand timestamps')
            rows.append((step, layer, *durations, *gpu, record_cost))
        timeline['gate_register'] = rows
        return timeline


capture_timeline = trial.timeline.capture


@contextmanager
def capture_host(ctx):
    dispatch, stamp = native.dispatch, native.RequestDispatch.stamp
    with capture_timeline(ctx) as trace:
        recorder = HostTrace(trace)

        @contextmanager
        def host_dispatch(*, reuse=False, get_probe=None):
            if get_probe is not None or recorder.dispatch is not None:
                raise ValueError('Unexpected second native dispatch observer')
            with dispatch(reuse=reuse, get_probe=lambda: trace.model) as scope:
                recorder.dispatch = scope
                yield scope

        def host_stamp(scope, layer, name):
            stamp(scope, layer, name)
            recorder.after_stamp(trace.model.step, layer, name)

        with (patch.object(native, 'dispatch', host_dispatch),
              patch.object(native.RequestDispatch, 'stamp', host_stamp)):
            yield recorder


def configuration():
    cfg = trial.configuration()
    return dict(cfg, ids=cfg['ids'][:REQUESTS], methods=list(METHODS), orders=[list(METHODS)],
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}},
                gate_register_fields=['step', 'layer', *METRICS, 'id_return_probe_cost'],
                gate_register_units='nanoseconds')


def worker(job):
    run_worker = rebind(trial.run_worker, ROOT=ROOT, METHODS=METHODS, ORDERS=(METHODS,), budget=budget)
    with (patch.object(trial.balance, 'measure_demand', trial.measure_demand),
          patch.object(trial.timeline, 'capture', capture_host)):
        run_worker(job)


def report(root, cfg):
    folder = root/'report'
    folder.mkdir(exist_ok=True)
    proof = read_json(root/'measurement.json')
    if not proof['passed'] or proof['binding'] != digest(cfg) or proof['requests'] != 2 * REQUESTS:
        raise ValueError('Incomplete Gate registration comparison')
    checked_outputs(root, proof['files'])

    by_request, by_layer = [], []
    for index, rid in enumerate(cfg['ids']):
        for arm in METHODS:
            path = Path('timing/0')/arm/f'{index:03d}.json'
            item, prior = read_json(root/path), read_json(trial.ROOT/path)
            trial.base.comparison.verify_native(item, prior)
            if item['id'] != rid or item['method'] != arm or item.get('layers') != prior.get('layers'):
                raise ValueError(f'Changed native request or layer accuracy in {path}')
            by_step = item['timeline']['gate_register']
            steps = item['decode_steps']
            if [tuple(r[:2]) for r in by_step] != [(s, l) for s in range(steps) for l in range(1, 27)]:
                raise ValueError(f'Incomplete ordered host timing in {path}')
            _, _, *measurements, _ = zip(*by_step, strict=True)
            by_request.append(dict(method=arm, request_id=rid, steps=steps, **{
                k: sum(xs)/(steps*1e6) for k, xs in zip(METRICS, measurements, strict=True)}))
            for l in range(1, 27):
                by_layer.append(dict(method=arm, request_id=rid, layer=l, **{
                    k: fmean(xs[l-1::26])/1e6 for k, xs in zip(METRICS, measurements, strict=True)}))

    write_csv(folder/'by_request.csv', by_request)
    write_csv(folder/'by_layer.csv', by_layer)
    summary = {arm: {k: fmean(row[k] for row in by_request if row['method'] == arm) for k in METRICS}
               for arm in METHODS}
    atomic_json(folder/'summary.json', dict(results_ms_per_token=summary, requests=proof['requests'],
                                          gpu_sample_peak_bytes=proof['peak_sample_bytes']))
    return {str(p.relative_to(root)): sha_file(p) for p in folder.iterdir()}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == trial.ENTRY else arg
            for arg in trial.launch()]


run = _derive(trial.base.control, (
    ("arm='deepseek13g'", "arm='shifted_gate_register'"),
    ("run_stage('deepseek13g'", "run_stage('shifted-gate-register'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
    ("str(ROOT/'report/summary.md')", "str(ROOT/'report/summary.json')"),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    else:
        worker(args.job)
