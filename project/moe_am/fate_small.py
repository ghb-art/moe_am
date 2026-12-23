"""Same-round fixed-size Fate CPU prediction-core experiment."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import random
import shutil
import unittest
from .common import atomic_json, read_json, sha_file, digest, check_lease, now, BusinessBusy

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_fate_small_v1')
EX = Path('/opt/moe/data/execution/deepseek_fate_small_v1')
OLD = ROOT.parent/'deepseek_cache_reuse_ablation_v1'
MODEL = BASE/'models/DeepSeek-V2-Lite-604d5664'
ARMS = ('lru_demand', 'local_prefetch', 'fate_prefetch')
PHASES = ('prepare', 'smoke', 'timing', 'report')
CAP = 128 << 20


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size = tree_bytes(ROOT)+tree_bytes(EX)
    total = tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free = shutil.disk_usage(ROOT if ROOT.exists() else ROOT.parent).free
    if size+additional > CAP or total+additional > 36 << 30 or free-additional < 20 << 30:
        raise RuntimeError('Fate result/global/disk reserve reached')
    return dict(new_bytes=size, global_bytes=total, free_bytes=free)


def freeze():
    from .cache_ablation import freeze as parent
    parent_config = parent()
    files = [BASE/'moe_am'/('fate_small'+s+'.py') for s in ('', '_core', '_live', '_report')]
    files.append(BASE/'tests/test_fate_small.py')
    cfg = dict(sources={str(p): sha_file(p) for p in files}, parent_identity=parent_config['identity'],
        parent_complete_sha256=sha_file(OLD/'final_complete.json'), inputs_sha256=sha_file(OLD/'inputs.json'),
        model_revision='604d5664dddd88a0433dbae533b7fe9472482de0', arms=list(ARMS),
        requests=5, rounds=3, formal_trials=45, smoke_trials=6, seed=17, threads=1,
        slots=256, slot_payload_bytes=4429185024, GPU_sample_target_bytes=13000000000,
        prediction='Local: unchanged full50 joint; Fate: genuine source native Norm output to CPU FP32 next Gate/softmax/Top6, E1',
        cache='Same per-layer partitions, cold logical reset; prefill naturally fills',
        fate_commit='f7c0eebc9648b0335c2f18a85acf88a438096480',
        adaptation='Prediction core only: BF16 DeepSeekV2, fixedTop6, same256-layerLRU/cold logical reset; no ARC, quantization, shallow quotas or profiled TopN',
        common_fate_snapshot_bytes=6553600, common_fate_pinned_bytes=6553600,
        artifact_limit=CAP, global_limit=36<<30, disk_reserve=20<<30)
    cfg['identity'] = digest(cfg)
    path = ROOT/'config.json'
    if path.exists():
        if read_json(path) != cfg:raise RuntimeError('Frozen Fate sources changed')
    else:
        ROOT.mkdir(parents=True, exist_ok=True); EX.mkdir(parents=True, exist_ok=True)
        for p in files:
            dest = EX/'source'/cfg['identity']/p.relative_to(BASE)
            dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
        atomic_json(path, cfg)
    return cfg


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = CAP
            yield guard
    finally:shared.ROOT, shared.EXECUTION, shared.space = old


def measure(job, guard):
    from . import cache_ablation_gpu as gpu, cache_ablation_live as live
    from .fate_small_live import run_request as fate_run
    saved = gpu.ROOT, gpu.ARMS, gpu.plan, live.ARMS, live.run_request
    original = live.run_request
    phase = job['phase']

    def plan(ids, stage):
        if stage == 'smoke':return [(0, rid, a) for rid in ids[:2] for a in ARMS]
        if stage != 'pilot':raise ValueError('Unknown measurement stage')
        order = list(ARMS); random.Random(17).shuffle(order)
        return [(n, rid, a) for n in range(3) for i, rid in enumerate(ids)
                for a in order[(i+n)%3:]+order[:(i+n)%3]]

    def run_request(ctx, *args, **kwargs):
        if not hasattr(ctx, 'fate_gate'):prepare_references(ctx, ROOT/phase)
        if kwargs['maximum'] == 9:kwargs['audit'] = True
        if kwargs['arm'] == 'fate_prefetch':
            record = args[-2]
            kwargs['reference'] = ctx.fate_references[record['id']]
            result = fate_run(ctx, *args, **kwargs)
            result['fate_reference_sha256'] = ctx.fate_reference_shas[record['id']]
        else:result = original(ctx, *args, **kwargs)
        result['fate_common_buffers'] = dict(gpu=6553600, pinned=6553600)
        if kwargs['maximum'] == 9:
            atomic_json(ROOT/phase/('warmup_'+kwargs['arm']+'_'+result['request_id'].split(':')[-1]+'.json'),
                dict(passed=True, decode_steps=result['decode_steps'],
                     prediction_state_checks=result['audit_checks'], native_generation_verified=result['native_generation_verified']))
        return result

    gpu.ROOT, gpu.ARMS, gpu.plan = ROOT/phase, ARMS, plan
    live.ARMS, live.run_request = ARMS, run_request
    try:return gpu.run(dict(job, stage='smoke' if phase == 'smoke' else 'pilot'), guard)
    finally:gpu.ROOT, gpu.ARMS, gpu.plan, live.ARMS, live.run_request = saved


def prepare_references(ctx, destination):
    """Independent evaluator input replay; outside all measured request clocks."""
    import gzip
    import time
    import torch
    from safetensors import safe_open
    from .five_core_evaluation import _tensor_sha
    from .fate_small_core import FateGate
    from .fate_small_live import FateInputPool
    started = time.perf_counter()
    ctx.fate_gate = FateGate({l:ctx.cpu_history.gate.bank.layers[l][1] for l in range(2,27)})
    ctx.fate_pool = FateInputPool(torch, ctx.model_stream, ctx.copy_stream)
    ctx.fate_references, ctx.fate_reference_shas = {}, {}
    for item in read_json(ROOT/'inputs.json')['requests']:
        check_lease(ctx.lease_path)
        with safe_open(item['trace_path'], framework='pt', device='cpu') as f:
            residual = f.get_tensor('router_residual')
        refs, rows = {}, []
        with torch.inference_mode():
            for t in range(64):
                for l in range(2,27):
                    h = ctx.modules[l-1][3](residual[t,l-2].reshape(1,1,-1).to(ctx.model_stream.device)).detach().cpu()
                    value = ctx.fate_gate.predict(l,h)
                    row = dict(decode_step=t, target_layer=l, candidate=None, fallback_reason=None,
                        predicted_experts=value['ids'], predicted_state_sha256=_tensor_sha(h),
                        state_semantics='Real source post-attention native RMSNorm output, not residual zhat')
                    refs[t,l] = row; rows.append(row)
        directory=destination/'fate_reference'; directory.mkdir(exist_ok=True, parents=True)
        path=directory/(item['id'].split(':')[-1]+'.jsonl.gz')
        with path.open('wb') as f, gzip.GzipFile(fileobj=f, mode='wb', mtime=0) as gz:
            for row in rows:gz.write((json.dumps(row,separators=(',',':'))+'\n').encode())
        ctx.fate_references[item['id']] = refs;ctx.fate_reference_shas[item['id']] = sha_file(path)
    atomic_json(destination/'fate_setup.json', dict(passed=True, reference_events=8000,
        reference_shas=ctx.fate_reference_shas, setup_seconds=time.perf_counter()-started,
        shared_cpu_gate_weight_bytes=13107200, extra_gate_weight_copy_bytes=0,
        common_gpu_snapshot_bytes=6553600, common_pinned_bytes=6553600,
        fate_input_vectors_per_token=25, fate_input_bytes_per_token=102400))


def worker(phase, lease):
    import torch
    torch.set_num_threads(1)
    cfg = freeze(); check_lease(lease); budget(8<<20)
    if phase == 'prepare':
        suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_fate_small')
        tested = unittest.TextTestRunner(verbosity=2).run(suite)
        if not tested.wasSuccessful() or tested.skipped:raise RuntimeError('Fate CPU contracts failed')
        from .cache_ablation_gpu import load_reference
        inputs = read_json(OLD/'inputs.json')
        for row in inputs['requests']:
            check_lease(lease)
            for path, sha in (('trace_path', 'trace_sha256'), ('metadata_path', 'metadata_sha256')):
                if sha_file(row[path]) != row[sha]:raise RuntimeError('Original input asset changed')
            load_reference(row)
        for p in (ROOT, ROOT/'smoke', ROOT/'timing'):
            p.mkdir(exist_ok=True); shutil.copyfile(OLD/'inputs.json', p/'inputs.json')
        result = dict(passed=True, contracts=tested.testsRun, inputs_sha256=sha_file(ROOT/'inputs.json'))
    elif phase in ('smoke', 'timing'):
        from .cache_transfer_probe import enforce_device_limit
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        samples = DeviceSamples(lambda: gpu_snapshot(lease), maximum=500000)
        guard = SampledMemoryGuard(samples, enforce_device_limit, lease, fault_path=ROOT/'memory_fault.json').start()
        try:result = measure(dict(phase=phase, model_path=str(MODEL), lease_path=str(lease), identity=cfg['identity']), guard)
        finally:guard.stop()
    else:
        from .fate_small_report import report
        result = report()
    if not result['passed'] or freeze() != cfg:raise RuntimeError('Fate result/source identity changed')
    if phase in ('prepare', 'report') and torch.cuda.is_initialized():raise RuntimeError('CPU worker initialized CUDA')
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], phase=phase, result=result, at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    cfg = freeze(); budget(8<<20)
    seal, out = ROOT/'receipts'/(phase+'.json'), ROOT/'phases'/(phase+'.json')
    if seal.exists():
        value = read_json(seal)
        if value['identity'] != cfg['identity'] or value['output_sha256'] != sha_file(out):raise RuntimeError('Fate sealed phase changed')
        return
    gpu = phase in ('smoke', 'timing')
    with installed(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
            if not gpu:argv += ['CUDA_VISIBLE_DEVICES=']
            argv += ['python3', '-m', 'moe_am.fate_small', phase, '--worker', '--lease-path', str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json', dict(phase='waiting_'+phase, at=now(), automatic_resume=False))
                previous = set((EX/'guard/attempts').glob('fate-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control() as observations:
                            try:attempt = guard.run_gpu_container(monitor, argv, label='fate-'+phase)
                            finally:atomic_json(EX/(phase+'_exit.json'), observations)
                    else:attempt = run_cpu_container(monitor, argv, label='fate-'+phase)
                    break
                except BusinessBusy:monitor.rearm()
                except RuntimeError as error:
                    if not gpu or error.args != ('Container root PID is not in its cgroup',):raise
                    created = set((EX/'guard/attempts').glob('fate-'+phase+'_*'))-previous
                    if len(created) != 1 or not out.exists():raise
                    attempt = created.pop()
                    atomic_json(EX/(phase+'_exit_warning.json'), dict(attempt=str(attempt), warning=repr(error)))
                    break
    terminal, release = read_json(attempt/'terminal.json'), read_json(attempt/'release.json')
    if (terminal['ExitCode'] != 0 or terminal['Running'] or terminal['Pid'] != 0 or terminal['OOMKilled']
            or not release['released'] or gpu and not release.get('gpu_release', {}).get('verified')
            or read_json(out)['identity'] != cfg['identity'] or freeze() != cfg):
        raise RuntimeError('Fate result or resource release failed')
    atomic_json(seal, dict(passed=True, identity=cfg['identity'], attempt=str(attempt), output_sha256=sha_file(out),
        terminal_sha256=sha_file(attempt/'terminal.json'), release_sha256=sha_file(attempt/'release.json')))


def main():
    p = argparse.ArgumentParser(); p.add_argument('command', choices=(*PHASES, 'run', 'status'))
    p.add_argument('--worker', action='store_true'); p.add_argument('--lease-path'); a = p.parse_args()
    if a.worker:worker(a.command, a.lease_path)
    elif a.command == 'status':print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase': 'not_started'}))
    elif a.command == 'run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'final_complete.json', dict(passed=True, identity=freeze()['identity'], automatic_resume=False, at=now(), resources=budget()))
        atomic_json(ROOT/'status.json', dict(phase='complete', at=now(), automatic_resume=False))
    else:launch(a.command)


if __name__ == '__main__':main()
