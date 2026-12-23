"""Paired DeepSeek WildChat test of grouping chosen from measured time costs."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
from math import isfinite
from pathlib import Path
import shlex
from shutil import copyfile, disk_usage
import subprocess
from unittest.mock import patch
from uuid import uuid4

from paper80_v2.resident import _derive
from . import retrace_prefill_ablation as prior, retrace_prefill_wildchat1600 as full
from . import retrace_hyperparams as hp, retrace_span_layout as span, retrace_span_cost as cost
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_span_bench'
UNIT = 'moe-retrace-span-time80-20261216-v1'
ROOT = prior.ROOT.with_name('deepseek_retrace_span_time80_v1')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
QUICK = ROOT.with_name('deepseek_retrace_dynamic_quick_v1')
REFERENCE = hp.ROOT / 'system/score20'
BASE = prior.ROOT / 'confirm/B/config.json'
CALIBRATION = QUICK / 'calibration.npz'
SOURCE = Path(__file__).resolve().parent
FILES = ('retrace_span_bench.py', 'retrace_span_cost.py', 'retrace_span_layout.py',
         'retrace_span_probe.py', 'retrace_span_report.py', 'retrace_prefill_inference_repair.py',
         'retrace_unified_recovery.py', 'retrace_prefill_wildchat1600.py', 'retrace_hyperparams.py',
         'finemoe_428_trace.py', 'finemoe_428_trace_native.py', 'finemoe_prefill_overlap_native.py')
CAL_ARMS = ('shadow/g1', 'shadow/g26', 'probe/g26', 'probe/g1', 'probe/g8')
TEST_ARMS = ('formal/g8', 'formal/auto', 'probe/auto')
ARMS = CAL_ARMS + TEST_ARMS
NATIVE = ('id', 'source_input_sha256', 'generated_ids', 'native_sha256', 'stop_reason', 'decode_steps')
launch = rebind(prior.launch, ENTRY=ENTRY, UNIT=UNIT)
budget = rebind(hp.budget, ROOT=ROOT, EXECUTION=EXECUTION)
progress = rebind(prior.progress, ROOT=ROOT)
accepted = rebind(prior.accepted, ROOT=ROOT)
stage = rebind(full.stage, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget, progress=progress)
wait_for_space = rebind(full.wait_for_space, ROOT=ROOT, budget=budget)
run_arm = rebind(full.run_arm, stage=stage, EXECUTION=EXECUTION, wait_for_space=wait_for_space)
cpu = rebind(prior.queue.stage_attempt, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=progress)
smoke_prefix = _derive(prior.runtime.smoke, (('for index in (0, len(run.rows) // 2):',
                                             'for index in (0, 1):'),))


def plan():
    rows, _ = hp.stream()
    ids = [r['id'] for r in rows]
    old = read_json(QUICK/'config.json')
    if ids[:cost.CAL] != old['calibration'] or ids[cost.CAL:] != old['test']:
        raise ValueError('Calibration and comparison must use the archived development order')
    if sorted(Counter(r['category'] for r in rows[:cost.CAL]).values()) != [4]*8:
        raise ValueError('Expected four calibration requests per category')
    for name in ('config.json', 'calibration.npz'):
        if f'{sha_file(QUICK/name)}  {name}' not in (QUICK/'SHA256SUMS').read_text().splitlines():
            raise ValueError(f'Changed development calibration {name}')
    base = read_json(BASE)
    if (base['expert_slots'], base['gpu_sample_bytes'], base['coarse_records'], base['fine_records'],
            base['scale'], base['prefill_arm'], base['token_local_weights']) != (428, 13_000_000_000, 384, 64, 1., 'B', False):
        raise ValueError('Unexpected DeepSeek reference')
    if span.configure(base, cost.OLD) != base:
        raise ValueError('Fixed eight-group reference has changed')
    sources = dict(base['queue_sources'])
    prior.queue.checked_outputs(SOURCE, sources)
    sources.update({name:sha_file(SOURCE/name) for name in FILES})
    prior.queue.checked_outputs(Path('/'), {k.lstrip('/'):v for k,v in base['reference_files'].items()})
    refs = []
    for i,row in enumerate(rows):
        path = REFERENCE/'requests'/f'{i:04d}.json'
        ref = read_json(path)
        if ref['id'] != row['id'] or ref['source_input_sha256'] != row['input_ids_sha256']:
            raise ValueError('Different development inputs in the native reference')
        refs.append(sha_file(path))
    return dict(sources=sources, ids=ids, calibration_ids=ids[:cost.CAL], holdout_ids=ids[cost.CAL:],
                input_sha256=sha_file(hp.VALIDATION), baseline_sha256=sha_file(BASE), reference_shas=refs,
                calibration_sha256=sha_file(CALIBRATION), baseline_binary_sha256=sha_file(Path(base['cache_extension'])),
                controls={k:list(v) for k,v in cost.CONTROLS.items()}, schedule=list(ARMS),
                calibration_steps=cost.CAL*63, formal_timing='paired, no extra probes',
                objective='exposed time per search times count + estimated exposed waits, all contiguous partitions',
                selection='one static layout selected before formal timing', prefetch_caps=base['caps'],
                boundary_layers=base['rank6_score']['boundary_layers'])


def configuration(name, schedule, fit=None):
    phase, arm = name.split('/')
    count = cost.CAL if arm in ('g1','g26') else 80
    ends = fit['ends'] if arm == 'auto' else cost.CONTROLS[arm]
    cfg = span.configure(read_json(BASE), ends)
    ids = schedule['ids'][:count]
    cfg.update(requests=count, request_ids=ids, input_path=str(hp.VALIDATION), input_sha256=schedule['input_sha256'],
               order_sha256=prior.queue.order_sha256(ids), decode_reference=str(REFERENCE),
               queue_sources=schedule['sources'], span_arm=name, span_binding=digest(schedule))
    if phase == 'probe':
        cfg['cache_extension'] = read_json(ROOT/'native.json')['binary']
    cfg['reference_files'].update({str(BASE):schedule['baseline_sha256'],
        cfg['cache_extension']:read_json(ROOT/'native.json')['binary_sha256'] if phase == 'probe'
        else schedule['baseline_binary_sha256']})
    return cfg


class Requests(prior.Requests):
    progress = rebind(prior.Requests.progress, progress=progress)

    def __init__(self, job):
        self.job, self.family, self.method = job, 'deepseek', job['arm']
        self.phase = job['phase']
        self.folder = ROOT/self.phase/self.method
        self.cfg = read_json(self.folder/'config.json')
        self.schedule = read_json(ROOT/'schedule.json')
        self.rows = hp.stream()[0][:self.cfg['requests']]
        self.full_index = {r['id']:i for i,r in enumerate(self.rows)}
        if (job['binding'] != digest(self.cfg) or self.cfg['span_binding'] != digest(self.schedule)
                or list(self.full_index) != self.cfg['request_ids'] or sha_file(hp.VALIDATION) != self.cfg['input_sha256']
                or self.cfg['span_arm'] != self.phase+'/'+self.method):
            raise ValueError('Span schedule, layout or stream changed')
        self.attempt = self.folder/'attempts'/job['attempt_nonce']
        self.index, self.pending = 0, self.rows

    def reference(self, row):
        idx = self.full_index[row['id']]
        path = REFERENCE/'requests'/f'{idx:04d}.json'
        if sha_file(path) != self.schedule['reference_shas'][idx]:
            raise ValueError('Development native reference was changed')
        ref = read_json(path)
        return dict(ref, model_input_sha256=ref['source_input_sha256'])

    def verify_smoke(self, observed):
        if self.cfg['span_arm'] != ARMS[0]:
            original = accepted(*ARMS[0].split('/'))[1]
            for new, old in zip(observed, original, strict=True):
                if any(new[k] != old[k] for k in prior.SMOKE_FIELDS if k != 'forecast_sha256'):
                    raise ValueError('Smoke generation, native routes or BF16 branches changed')

    def save(self, item, stats):
        self.guard()
        row = self.rows[self.index]
        steps = item['decode_steps']
        copies = stats['decode_prefetch_copies'] + stats['decode_demand_copies']
        times = {k:item[k] for k in ('prefill_ms','ttft_ms','decode_ms','tpot_ms','request_ms','drain_ms')}
        if (item['input_ids_sha256'] != row['input_ids_sha256'] or len(item['generated_ids']) != steps+1
                or stats['forecast_events'] != steps*26 or len(stats['ranked_ids']) != steps*26
                or stats['decode_copy_bytes'] != copies * (self.cfg['expert_slot_bytes']//self.cfg['expert_slots'])
                or any(not isfinite(t) or t < 0 for t in times.values() if t is not None)
                or self.phase=='shadow' and stats['decode_prefetch_copies']):
            raise ValueError('Timing, forecast coverage or copy accounting failed')
        record = dict(index=self.index, binding=self.job['binding'], id=item['id'], category=row['category'],
                      source_input_sha256=row['input_ids_sha256'], attempt=self.attempt.name,
                      native_sha256=digest(stats['native_ids']), forecast_sha256=digest(stats['ranked_ids']),
                      generated_ids=item['generated_ids'], stop_reason=item['stop_reason'], decode_steps=steps,
                      decode_total_copies=copies, **times, **{key:stats[key] for key in (
                          'prefill_demand_copies','decode_demand_copies','decode_prefetch_copies','decode_copy_bytes',
                          'recall','exact','forecast_events','on_time_forecasts','prompt_routes_sha256')})
        record['request_ms'] += record['drain_ms']
        ref = self.reference(row)
        if any(record[k] != ref[k] for k in NATIVE):
            raise ValueError(f'Different native trajectory at {self.index}')
        if self.phase == 'probe':
            from .retrace_span_probe import collect
            record['span'] = collect(item, stats)
        if disk_usage(ROOT).free < prior.storage.FREE_RESERVE + (1 << 20):
            raise RuntimeError(full.DISK_ERROR)
        atomic_json(self.attempt/'requests'/f'{self.index:04d}.json', record)
        self.index += 1
        if self.index == 1 or self.index % 5 == 0 or self.index == len(self.rows):
            self.progress('measuring')
            print(f'{self.phase}/{self.method} {self.index}/{len(self.rows)}', flush=True)


def smoke(run, engine, measure):
    smoke_prefix(run, engine, measure)
    if run.phase == 'shadow':
        # Still produce every forecast, including score packets, and maintain LRU.
        # Suppress only the scheduler enqueue, after smoke and clean cache reset.
        engine.predictor.offer = lambda *args: False


def deep_engine(run, lifetime):
    from . import finemoe_residual_copies as cache
    lifetime.enter_context(span.installed(run.cfg))
    lifetime.enter_context(patch.object(prior.runtime, 'rolling_prompt', full.repaired.rolling_prompt))
    runner = full.repaired.previous.deep_adapter(lifetime)
    original = cache.install

    def install(path):
        native = original(path)
        prior.runtime.install_engine(lifetime, native, 'B')
        run.extension = native
        return native

    lifetime.enter_context(patch.object(cache, 'install', install))
    function = rebind(runner, expert_forward=prior.runtime.expert_forward, smoke=smoke)
    if run.phase == 'probe':
        from .retrace_span_probe import instrument
        function = instrument(function)
    function(run, lifetime, budget)


def execute(action, path):
    with patch.multiple(prior.queue, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION):
        if action == 'worker':
            rebind(prior.worker, Requests=Requests)(path)
        else:
            rebind(prior.live.engine, Requests=Requests, deep_engine=deep_engine)(path)


def build():
    from . import retrace_span_probe as probe
    from .finemoe_residual_copies import install
    ref = read_json(prior.ROOT/'native.json')
    source = Path(ref['binary']).parent
    if not ref['passed'] or sha_file(source/'build.json') != ref['build_sha256']:
        raise ValueError('The original Prefill B extension changed')
    prior.queue.checked_outputs(source, read_json(source/'build.json')['files'])
    cfg = read_json(BASE)
    for ends in cost.CONTROLS.values():
        with span.installed(span.configure(cfg, ends)):
            full.repaired.previous.check_projection()
    binary = probe.build(source, EXECUTION/'native'/uuid4().hex)
    module = install(binary)
    for symbol in ('prepare_trace', 'begin_trace', 'mark_trace', 'read_trace',
                   'begin_prompt_waits', 'end_prompt_waits', 'prefetch_probability', 'acquire_prompt'):
        if not hasattr(module, symbol):
            raise RuntimeError(f'Missing cache function {symbol}')
    atomic_json(ROOT/'native.json', dict(passed=True, binary=str(binary), binary_sha256=sha_file(binary),
        build_sha256=sha_file(binary.parent/'build.json'), projections_checked=[1,8,26], source=sha_file(SOURCE/'retrace_span_probe.py')))


def collect(names):
    rows, by_layout = {}, {}
    for name in names:
        phase, arm = name.split('/')
        records, _, _ = accepted(phase, arm)
        cfg = read_json(ROOT/name/'config.json')
        layout = tuple(g['targets'][-1] for g in cfg['groups'])
        if layout in by_layout:
            for x,y in zip(records, by_layout[layout]):
                if x['forecast_sha256'] != y['forecast_sha256']:
                    raise ValueError(f'Predictions changed across repetitions of {layout}')
        if len(records) > len(by_layout.get(layout, [])):
            by_layout[layout] = records
        if rows:
            for x,y in zip(records, max(rows.values(),key=len)):
                if any(x[k] != y[k] for k in (*NATIVE,'prompt_routes_sha256')):
                    raise ValueError('The compared arms changed model outputs')
        rows[name] = records
    return rows


def fit():
    schedule = read_json(ROOT/'schedule.json')
    if sha_file(CALIBRATION) != schedule['calibration_sha256']:
        raise ValueError('Replay labels changed')
    fitted = cost.fit(collect(CAL_ARMS), CALIBRATION, schedule['calibration_ids'])
    atomic_json(ROOT/'fit.json', dict(passed=True, binding=digest(schedule), **fitted))


def run():
    from .retrace_span_report import report
    prior.queue.require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            prior.queue.checked_outputs(ROOT, read_json(ROOT/'complete.json')['files'])
            return
        wait_for_space()
        schedule = plan()
        hp.freeze(ROOT/'schedule.json', schedule)
        saved = EXECUTION/'source'
        saved.mkdir(exist_ok=True)
        for name in schedule['sources']:
            if not (saved/name).exists():
                copyfile(SOURCE/name, saved/name)
        prior.queue.checked_outputs(saved, schedule['sources'])
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n',encoding='utf-8')
        progress('checking_cpu_contracts')
        native = cpu('span-build', ROOT/'native.json', ['python3','-B','-m',ENTRY,'build'])
        binary = Path(native['binary'])
        if (sha_file(binary) != native['binary_sha256'] or native['source'] != schedule['sources']['retrace_span_probe.py']
                or sha_file(binary.parent/'build.json') != native['build_sha256']):
            raise ValueError('Span diagnostic extension changed')
        prior.queue.checked_outputs(binary.parent, read_json(binary.parent/'build.json')['files'])
        fitted = None
        for name in ARMS:
            if name == TEST_ARMS[0]:
                progress('fitting_time_costs', calibration=cost.CAL)
                fitted = cpu('span-fit', ROOT/'fit.json', ['python3','-B','-m',ENTRY,'fit'])
                if fitted['binding'] != digest(schedule):
                    raise ValueError('Inconsistent calibration')
                print('Frozen time-based layout', fitted['ends'], flush=True)
            phase, arm = name.split('/')
            cfg = configuration(name, schedule, fitted)
            hp.freeze(ROOT/name/'config.json', cfg)
            run_arm(phase, arm, cfg)
            if accepted(phase, arm) is None:
                raise RuntimeError(f'Missing ownership or measurement for {name}')
        progress('reporting')
        report(ROOT, collect(ARMS), fitted)
        paths = ['schedule.json','native.json','fit.json','report.md','summary.json','REPRODUCE.txt']
        paths += [f'{key}/{file}' for key in ARMS for file in ('measurement.json','config.json')]
        atomic_json(ROOT/'complete.json', dict(passed=True, at=now(), groups=fitted['ends'],
                    files={k:sha_file(ROOT/k) for k in paths}, storage=budget()))
        progress('complete', groups=fitted['ends'], report=str(ROOT/'report.md'))


def status():
    import json
    info = dict(unit=prior.service_state(UNIT), root=str(ROOT), steps={})
    for name in ARMS:
        folder = ROOT/name
        done = (folder/'measurement.json').exists() and (ROOT/'owners'/('prefill-'+name.replace('/','-')+'.json')).exists()
        limit = 32 if name.endswith(('/g1','/g26')) else 80
        info['steps'][name] = dict(planned=limit, committed=limit if done else 0)
    for file in ('native', 'status', 'fit', 'complete'):
        p = ROOT/(file+'.json')
        if p.exists():
            row = read_json(p)
            info[file] = row if file=='status' else {k:row[k] for k in ('passed','ends','groups','predicted_change_ms') if k in row}
    print(json.dumps(info,indent=2,ensure_ascii=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch','status','run','build','fit','engine','worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action in ('worker','engine'):
        execute(args.action, args.job)
    elif args.action == 'run':
        try:
            run()
        except Exception as error:
            if not isinstance(error, BlockingIOError) and ROOT.exists():
                progress('failed', reason=repr(error))
            raise
    else:
        {'build':build,'fit':fit,'status':status}[args.action]()


if __name__=='__main__':
    main()
