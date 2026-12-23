"""Add a0/e layer1 prediction; compare native LRU and original layers2..26."""
from pathlib import Path
from contextlib import contextmanager
import argparse, gzip, json, random, shutil, time, unittest
from .common import atomic_json, read_json, sha_file, digest, now, BusinessBusy, check_lease

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_first_layer_prefetch_v1')
EX = Path('/opt/moe/data/execution/deepseek_first_layer_prefetch_v1')
MODEL = BASE/'models/DeepSeek-V2-Lite-604d5664'
PARENT = ROOT.parent/'deepseek_speculating_experts_v1'
ARMS = ('lru', 'local_2_26', 'local_1_26')
FILES = ('moe_am/first_layer_prefetch.py', 'moe_am/first_layer_prefetch_core.py',
         'moe_am/first_layer_prefetch_runtime.py', 'moe_am/first_layer_prefetch_live.py',
         'moe_am/first_layer_prefetch_report.py', 'tests/test_first_layer_prefetch.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size = tree_bytes(ROOT)+tree_bytes(EX)
    total = tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free = shutil.disk_usage(ROOT.parent).free
    if size+additional > 128<<20 or total+additional > 36<<30 or free-additional < 20<<30:
        raise RuntimeError('Result budget or disk reserve reached')
    return dict(new_bytes=size, global_bytes=total, free_bytes=free)


def freeze():
    from .speculating_legacy_controls import config as parent
    prior = parent()
    cfg = dict(parent_identity=prior['identity'], sources={str(BASE/p): sha_file(BASE/p) for p in FILES},
        model_revision='604d5664dddd88a0433dbae533b7fe9472482de0', model_path=str(MODEL),
        arms=ARMS, first_query=['a0', 'current_token_embedding'], paired_values=['dense_m0', 'a1'],
        prediction='CPU joint0.5/0.5, two BF16 adds, BF16gamma/FP32Gate, one prediction/target',
        original_2_26='delegate unchanged native CPU matcher/causal online history',
        history=50, accuracy_requests=50, seed=17, timing_requests=5, rounds=3, formal_trials=45,
        gpu_sample_limit=13000000000, allocator_limit=11000000000, slots=256,
        first_pinned_bytes=64*3*2048*2, gpu_arena='same77-row capacity,53->56 written vectors/Token',
        old_first_accuracy_sha256=sha_file(ROOT.parent/'deepseek_local_split_v1/report/summary.csv'),
        inputs_sha256=sha_file(PARENT/'inputs.json'),
        artifact_limit=128<<20, global_limit=36<<30, disk_reserve=20<<30)
    cfg = json.loads(json.dumps(cfg));cfg['identity'] = digest(cfg)
    path = ROOT/'config.json'
    if path.exists():
        if read_json(path) != cfg:raise ValueError('New experiment frozen identity changed')
    else:
        ROOT.mkdir(parents=True, exist_ok=True);EX.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            p = EX/'source'/cfg['identity']/name;p.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(BASE/name, p)
        atomic_json(path, cfg)
    return cfg


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT = 128<<20;yield guard
    finally:shared.ROOT, shared.EXECUTION, shared.space = before


def save(path, value):
    from .fate_paper_run import save as original
    original(path, value)


def first_reference(rid):
    with gzip.open(ROOT/'accuracy'/(rid.replace(':', '_')+'.json.gz'), 'rt') as f:
        return {(r['step'], 1): r for r in json.load(f)}


def prepare(lease):
    import torch
    from .cpu_background_inputs import load_inputs
    from .cpu_klook_core import history_type
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .first_layer_prefetch_core import FirstLayerHistory
    from .five_core_evaluation import _tensor_sha
    from .five_core_evaluation import load_request_record
    from .speculating_report import write
    tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_first_layer_prefetch'))
    if not tests.wasSuccessful() or tests.skipped:raise RuntimeError('First-layer contracts failed')
    records, _, binding, precision, ref = load_inputs(dict(model_path=str(MODEL), lease_path=lease))
    clock = time.perf_counter()
    history = history_type(1, 6)(records, CpuGammaGate(CpuGateBank.from_checkpoint(MODEL)), lease_path=lease)
    first = FirstLayerHistory(history);setup_s = time.perf_counter()-clock
    summary = [];reconstruction = 0
    for rid, record in sorted(history.records.items()):
        record = load_request_record(record)
        check_lease(lease);path = ROOT/'accuracy'/(rid.replace(':', '_')+'.json.gz')
        rows = []
        request = first.for_request(record)
        for t in range(len(record['a'])):
            request.begin_token(t);request.reveal('e', record['embeddings'][t]);request.reveal('a0', record['a'][t, 0])
            z = record['embeddings'][t]+record['a'][t, 0]
            value = request.first(z, reference=True)
            truth = record['expert_ids'][t, 0].tolist();hit = len(set(truth)&set(value['ids']))
            rows.append(dict(id=rid, step=t, target_layer=1, candidate=value['candidate'], fallback_reason=value['fallback_reason'],
                predicted_experts=value['ids'], predicted_state_sha256=_tensor_sha(value['state']),
                truth=truth, recall=hit/6, exact=int(hit==6), scope='main' if t else 'cold'))
            request.reveal('m0', record['ffn'][t, 0]);request.reveal('a1', record['a'][t, 1]);request.finish_token()
            reconstruction += 1
        save(path, rows)
        import statistics
        for scope in ('main', 'cold'):
            part = [r for r in rows if r['scope'] == scope]
            summary.append(dict(id=rid, scope=scope, events=len(part), recall=statistics.mean(r['recall'] for r in part), exact=statistics.mean(r['exact'] for r in part)))
    (ROOT/'accuracy').mkdir(exist_ok=True);write(ROOT/'accuracy/by_request.csv', summary)
    atomic_json(ROOT/'accuracy/complete.json', dict(passed=True, requests=50, events=reconstruction,
        main_events=sum(r['events'] for r in summary if r['scope']=='main'), contracts=tests.testsRun,
        exhaustive_python_reference=True, dense0_reconstruction_checks=reconstruction, first_index_bytes=first.storage_bytes(),
        setup_seconds=setup_s, binding=binding, precision=precision, old_reference=ref,
        files={str(p):sha_file(p) for p in (ROOT/'accuracy').glob('*.json.gz')}))
    if torch.cuda.is_initialized():raise RuntimeError('CPU preparation initialized CUDA')
    return dict(passed=True, contracts=tests.testsRun, first_layer_events=reconstruction)


def measure(lease):
    import torch
    from .cache_ablation_gpu import _apply_precision, load_reference
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import run_request
    from .cpu_executor_system import native_counter_capture
    from .first_layer_prefetch_core import FirstLayerHistory
    from .first_layer_prefetch_runtime import FirstInputs, installed as first_installed
    from .first_layer_prefetch_live import run as extended_run
    from .cpu_incremental_live_audit import installed as evaluator_audit
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    _apply_precision(torch)
    samples = DeviceSamples(lambda: gpu_snapshot(lease), maximum=500000)
    guard = SampledMemoryGuard(samples, enforce_device_limit, lease, fault_path=ROOT/'memory_fault.json').start()
    ctx = None
    try:
        with execution('l1', torch), shared():
            ctx, layout, plan, cap, move, records, prepared, setup = build(dict(model_path=str(MODEL), mode='background', lease_path=lease), guard)
        ctx.first_history = FirstLayerHistory(ctx.cpu_history);ctx.first_inputs = FirstInputs(ctx.background_pool)
        setup.update(first_index_bytes=ctx.first_history.storage_bytes(), first_pinned_bytes=ctx.first_inputs.storage.untyped_storage().nbytes())
        atomic_json(ROOT/'setup.json', setup)
        items = read_json(PARENT/'inputs.json')['requests']
        references = {r['id']: load_reference(r) for r in items}
        first_refs = {r['id']:first_reference(r['id']) for r in items}

        def one(item, arm, maximum=65, audit=False):
            rid = item['id'];record, metadata = ctx.prepared[rid];record = load_request_record(record)
            with native_counter_capture(), execution('demand' if arm=='lru' else 'l1', torch), shared():
                if arm == 'local_1_26':
                    with first_installed(ctx), evaluator_audit(record, enabled=audit):
                        ref = {**references[rid], **first_refs[rid]}
                        ctx.first_audit_record = record if audit else None
                        try:
                            result = extended_run(ctx, layout, plan, cap, move, guard, record, metadata, mode='background', maximum=maximum, reference=ref, audit=audit)
                        finally:ctx.first_audit_record = None
                        if len(result['prediction_events']) != result['decode_steps']*26:raise ValueError('Missing extended prediction')
                    for row in result['prediction_events']:
                        ref = first_refs[rid] if row['layer']==1 else references[rid]
                        wanted = ref[row['step'], row['layer']]
                        if row['candidate'] != wanted['candidate'] or row['fallback_reason'] != wanted['fallback_reason'] or set(row['ids']) != set(wanted['predicted_experts']):
                            raise ValueError('Async prediction differs from its frozen same-device reference')
                else:
                    result = run_request(ctx, layout, plan, cap, move, guard, record, metadata,
                        arm='lru_demand' if arm=='lru' else 'lru_prefetch', maximum=maximum,
                        reference=None if arm=='lru' else references[rid], audit=audit)
            result.update(id=rid, method=arm)
            return result

        for item in items[:2]:
            for arm in ARMS:
                path = ROOT/'smoke'/(item['id'].split(':')[-1]+'_'+arm+'.json.gz')
                if not path.exists():save(path, one(item, arm, maximum=9, audit=True))
                print(json.dumps(dict(stage='smoke', id=item['id'], method=arm, passed=True)), flush=True)
        for arm in ARMS:
            path = ROOT/'warmup'/(arm+'.json.gz')
            if not path.exists():save(path, one(items[0], arm, maximum=9))
        order = list(ARMS);random.Random(17).shuffle(order)
        trials = [(n, item, arm) for n in range(3) for i, item in enumerate(items) for arm in order[(i+n)%3:]+order[:(i+n)%3]]
        for index, (n, item, arm) in enumerate(trials):
            path = ROOT/'timing'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
            if path.exists():continue
            budget(3<<20);guard();torch.cuda.reset_peak_memory_stats()
            result = one(item, arm);result.update(round=n, index=index)
            save(path, result)
            atomic_json(ROOT/'progress.json', dict(stage='timing', complete=index+1, total=45, at=now()))
            print(json.dumps(dict(stage='timing', complete=index+1, total=45, method=arm, request_ms=result['request_ms'])), flush=True)
        return dict(passed=True, smokes=6, formal=45)
    finally:
        if ctx is not None:close_persistent_slots(ctx)
        guard.stop();atomic_json(ROOT/'memory.json', dict(sampled_peak=guard.max_device_used_bytes, samples=samples.samples))


def worker(phase, lease):
    import torch
    torch.set_num_threads(1);cfg = freeze();check_lease(lease)
    if phase == 'prepare':result = prepare(lease)
    elif phase == 'measure':result = measure(lease)
    else:
        from .first_layer_prefetch_report import report
        result = report()
    if freeze() != cfg:raise ValueError('Frozen sources changed')
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], result=result, at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    from .speculating_experts import usable
    cfg = freeze();output = ROOT/'phases'/(phase+'.json');seal = ROOT/'receipts'/(phase+'.json');gpu = phase=='measure'
    if seal.exists():
        if read_json(seal)['output_sha256'] != sha_file(output):raise ValueError('Stage changed after sealing')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
            if not gpu:argv += ['CUDA_VISIBLE_DEVICES=']
            argv += ['python3', '-m', 'moe_am.first_layer_prefetch', phase, '--worker', '--lease-path', str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json', dict(phase='waiting_'+phase, at=now(), automatic_resume=False))
                previous = set((EX/'guard/attempts').glob('first-layer-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control():attempt = guard.run_gpu_container(monitor, argv, label='first-layer-'+phase)
                    else:attempt = run_cpu_container(monitor, argv, label='first-layer-'+phase)
                    break
                except (BusinessBusy, RuntimeError) as error:
                    new = set((EX/'guard/attempts').glob('first-layer-'+phase+'_*'))-previous
                    accepted = [a for a in new if output.exists() and usable(a, gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error, BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt, gpu):raise RuntimeError('Experimental worker release unverified')
    atomic_json(seal, dict(passed=True, identity=cfg['identity'], attempt=str(attempt), output_sha256=sha_file(output),
        terminal_sha256=sha_file(attempt/'terminal.json'), release_sha256=sha_file(attempt/'release.json')))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','measure','report','run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='status':print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else dict(phase='not_started')))
    elif a.command=='run':
        for stage in ('prepare','measure','report'):launch(stage)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=freeze()['identity'],resources=budget(),at=now(),automatic_resume=False))
        atomic_json(ROOT/'status.json',dict(phase='complete',at=now(),automatic_resume=False))
    else:launch(a.command)


if __name__=='__main__':main()
