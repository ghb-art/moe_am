"""Compare copy completion wakeups and direct publication on the cached window cohort."""
import fcntl
import shlex
from pathlib import Path
from shutil import copyfile
from statistics import mean
from unittest.mock import patch
from uuid import uuid4

from paper80_v2.resident import _derive
from . import retrace_span_bench as sb, retrace_cached_windows as old, retrace_decode_dispatch as dispatch
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_dispatch_trial'
UNIT = 'moe-retrace-dispatch-20261218-v1'
ROOT = sb.ROOT.with_name('deepseek_wildchat_dispatch_trial_v1')
EXECUTION = sb.EXECUTION.with_name(ROOT.name)
ARMS = ('formal/h3','formal/h5')
launch = rebind(sb.launch, ENTRY=ENTRY, UNIT=UNIT)
budget = rebind(sb.budget, ROOT=ROOT, EXECUTION=EXECUTION)
progress = rebind(sb.progress, ROOT=ROOT)
accepted = rebind(sb.accepted, ROOT=ROOT)
stage = rebind(sb.stage, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget, progress=progress)
wait_for_space = rebind(sb.wait_for_space, ROOT=ROOT, budget=budget)
run_arm = rebind(sb.run_arm, stage=stage, EXECUTION=EXECUTION, wait_for_space=wait_for_space)
cpu = rebind(sb.cpu, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=progress)
collect = rebind(sb.collect, ROOT=ROOT, accepted=accepted)


def plan():
    prior = old.plan()
    if prior != read_json(old.ROOT/'schedule.json'):
        raise ValueError('The original window cohort changed')
    s = {k:prior[k] for k in ('ids','sources','input_sha256','baseline_sha256','reference_shas','weights')}
    for name in (Path(__file__).name, Path(dispatch.__file__).name, 'test_retrace_decode_dispatch.py'):
        s['sources'][name] = sha_file(sb.SOURCE/name)
    s.update(arms=list(ARMS), modes={'h3':list(dispatch.MODES),'h5':list(reversed(dispatch.MODES))},
             purpose='paired unprobed decode, new cache and history per mode, reuse across eight requests',
             expect={})
    for name in ARMS:
        arm = name.split('/')[1]
        rows = old.accepted('probe',arm)[0]
        if [r['id'] for r in rows] != s['ids']:
            raise ValueError('Wrong reference order')
        s['expect'][arm] = [{k:r[k] for k in ('native_sha256','forecast_sha256','prompt_routes_sha256')}
                            for r in rows]
    return s


def configuration(name, schedule, native):
    arm = name.split('/')[1]
    h, modes = int(arm[1:]), schedule['modes'][arm]
    cfg = sb.span.configure(dict(read_json(sb.BASE),caps=[6]*26),[*range(h,26,h),26])
    ids = schedule['ids'] * len(modes)
    if cfg['timing_nodes'] != 5 or not cfg['probability_eviction'] or cfg['caps'] != [6]*26:
        raise ValueError('Expected original Top-6 single-prefetch scheduler')
    cfg.update(width=h, modes=modes, requests=len(ids), request_ids=ids, input_path=str(sb.hp.VALIDATION),
               input_sha256=schedule['input_sha256'], order_sha256=sb.prior.queue.order_sha256(schedule['ids']), trial_order_sha256=digest([(m,i) for m in modes for i in schedule['ids']]),
               decode_reference=str(sb.REFERENCE), queue_sources=schedule['sources'], span_arm=name,
               span_binding=digest(schedule), cache_extension=native['binary'], token_local_weights=False,
               suppress_offers=False, timing_probes=False)
    cfg['reference_files'].update({str(sb.BASE):schedule['baseline_sha256'],
                                   native['binary']:native['binary_sha256']})
    return cfg


class Requests(sb.Requests):
    progress = rebind(sb.Requests.progress, progress=progress)
    verify_smoke = rebind(sb.Requests.verify_smoke, ARMS=ARMS, accepted=accepted)

    def __init__(self, job):
        self.job, self.family, self.method = job, 'deepseek', job['arm']
        self.phase = job['phase']
        self.folder = ROOT/self.phase/self.method
        self.cfg = read_json(self.folder/'config.json')
        self.schedule = read_json(ROOT/'schedule.json')
        self.base = sb.hp.stream()[0][:len(self.schedule['ids'])]
        self.rows = self.base * len(self.cfg['modes'])
        self.full_index = {row['id']:i for i,row in enumerate(self.base)}
        if (job['binding'] != digest(self.cfg) or self.cfg['span_binding'] != digest(self.schedule)
                or [row['id'] for row in self.rows] != self.cfg['request_ids']
                or sha_file(sb.hp.VALIDATION) != self.cfg['input_sha256']
                or self.cfg['span_arm'] != self.phase+'/'+self.method):
            raise ValueError('Trial inputs changed')
        self.attempt = self.folder/'attempts'/job['attempt_nonce']
        self.index, self.pending = 0, self.rows

    def verify_record(self, record):
        row = self.index % len(self.base)
        if any(record[k]!=v for k,v in self.schedule['expect'][self.method][row].items()):
            raise ValueError(f'Forecast order or native route mismatch at {self.method}/{self.index}')
        wakes, direct = self.scheduler.native.event_wakes, self.scheduler.handoffs
        record.update(mode=self.mode, event_wakes=wakes-self.wakes, handoffs=direct-self.direct)
        self.wakes, self.direct = wakes, direct

    save = _derive(sb.Requests.save, (("    record['request_ms'] += record['drain_ms']",
        "    self.verify_record(record)\n    record['request_ms'] += record['drain_ms']"),), ROOT=ROOT)


def deep_engine(run, lifetime):
    from . import finemoe_residual_copies as cache
    lifetime.enter_context(sb.span.installed(run.cfg))
    lifetime.enter_context(patch.object(sb.prior.runtime, 'rolling_prompt', sb.full.repaired.rolling_prompt))
    runner = sb.full.repaired.previous.deep_adapter(lifetime)
    original = cache.install

    def install(path):
        native = original(path)
        dispatch.install(lifetime, native)
        sb.prior.runtime.install_engine(lifetime, native, 'B')
        run.extension = native
        return native

    def smoke(requests, engine, measure):
        from .finemoe_residual_runtime import shifted
        scheduler = requests.scheduler = engine.predictor
        scheduler.select('both')
        sb.smoke_prefix(requests, engine, measure)
        # Reuse the engine's post-smoke factory so each stream gets an identical fresh LRU.
        factory = shifted.predictor_for
        def capture(bank):
            requests.reference_bank = bank
            return factory(bank)
        lifetime.enter_context(patch.object(shifted, 'predictor_for', capture))

        def streams():
            for mode in requests.cfg['modes']:
                scheduler.select(mode)
                engine.cache.clear()
                scheduler.model = type(scheduler.model)(requests.cfg['rank6_score'], {})
                engine.residual_predictor.state = factory(requests.reference_bank).state
                requests.mode, requests.wakes, requests.direct = mode, 0, 0
                print(f'Start {mode} at {requests.index}', flush=True)
                yield from requests.base
        requests.pending = streams()

    lifetime.enter_context(patch.object(cache,'install',install))
    rebind(runner, expert_forward=sb.prior.runtime.expert_forward, smoke=smoke)(run,lifetime,budget)


execute = rebind(sb.execute, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION, Requests=Requests, deep_engine=deep_engine)


def build():
    from .finemoe_residual_copies import install
    from .finemoe_prefill_overlap_native import compile_cache
    from .test_retrace_decode_dispatch import run_tests
    run_tests()
    ref = read_json(sb.prior.ROOT/'native.json')
    source = Path(ref['binary']).parent
    if not ref['passed'] or sha_file(source/'build.json') != ref['build_sha256']:
        raise ValueError('Original Prefill B cache source changed')
    sb.prior.queue.checked_outputs(source, read_json(source/'build.json')['files'])
    (EXECUTION/'native').mkdir(exist_ok=True)
    binary = rebind(compile_cache, instrument=dispatch.instrument)(source, EXECUTION/'native'/uuid4().hex)
    module = install(binary)
    for symbol in ('prefetch_probability','acquire_prompt','begin_prompt_waits','end_prompt_waits'):
        if not hasattr(module, symbol):
            raise RuntimeError(f'Missing cache function {symbol}')
    atomic_json(ROOT/'native.json',dict(passed=True, binary=str(binary), binary_sha256=sha_file(binary),
        build_sha256=sha_file(binary.parent/'build.json'), source=sha_file(Path(dispatch.__file__))))


def report():
    table = {}
    for name, rows in collect(ARMS).items():
        table[name] = {}
        for mode in dispatch.MODES:
            batch = [r for r in rows if r['mode']==mode]
            if [r['id'] for r in batch] != read_json(ROOT/'schedule.json')['ids']:
                raise ValueError('Incomplete comparison')
            for key, enabled in [('event_wakes',('wake','both')),('handoffs',('direct','both'))]:
                if (sum(r[key] for r in batch)>0) != (mode in enabled):
                    raise ValueError(f'Unexpected {key} activity')
            table[name][mode] = {key:mean(r[key] for r in batch) for key in
                ('tpot_ms','request_ms','decode_prefetch_copies','decode_demand_copies','event_wakes','handoffs')}
    atomic_json(ROOT/'summary.json', table)


def run():
    sb.prior.queue.require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            sb.prior.queue.checked_outputs(ROOT,read_json(ROOT/'complete.json')['files'])
            return
        wait_for_space()
        schedule = plan()
        sb.hp.freeze(ROOT/'schedule.json',schedule)
        saved = EXECUTION/'source'
        saved.mkdir(exist_ok=True)
        for name in schedule['sources']:
            if not (saved/name).exists():
                copyfile(sb.SOURCE/name,saved/name)
        sb.prior.queue.checked_outputs(saved,schedule['sources'])
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf-8')
        progress('checking_cpu_contracts')
        native = cpu('dispatch-build',ROOT/'native.json',['python3','-B','-m',ENTRY,'build'])
        binary = Path(native['binary'])
        if (sha_file(binary)!=native['binary_sha256'] or native['source']!=schedule['sources'][Path(dispatch.__file__).name]
                or sha_file(binary.parent/'build.json')!=native['build_sha256']):
            raise ValueError('Dispatch extension changed')
        sb.prior.queue.checked_outputs(binary.parent,read_json(binary.parent/'build.json')['files'])
        for name in ARMS:
            phase, arm = name.split('/')
            cfg = configuration(name, schedule, native)
            sb.hp.freeze(ROOT/name/'config.json',cfg)
            if not accepted(phase,arm):
                run_arm(phase,arm,cfg)
            if not accepted(phase,arm):
                raise RuntimeError(f'Incomplete {name}')
        report()
        paths = ['schedule.json','native.json','summary.json','REPRODUCE.txt']
        paths += [f'{name}/{f}' for name in ARMS for f in ('config.json','measurement.json')]
        atomic_json(ROOT/'complete.json', dict(passed=True, at=now(), files={k:sha_file(ROOT/k) for k in paths},
                                              storage=budget()))
        progress('complete', requests=64)


def status():
    import json
    print(json.dumps(dict(unit=sb.prior.service_state(UNIT), progress=read_json(ROOT/'status.json')
            if (ROOT/'status.json').exists() else None), ensure_ascii=False))


main = rebind(sb.main, launch=launch, execute=execute, run=run, ROOT=ROOT, progress=progress,
              build=build, status=status, fit=report)

if __name__=='__main__':
    main()
