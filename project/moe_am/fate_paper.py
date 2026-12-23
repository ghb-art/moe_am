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
ROOT = Path('/opt/moe/data/results/deepseek_fate_paper_v1')
EX = Path('/opt/moe/data/execution/deepseek_fate_paper_v1')
OLD = ROOT.parent/'deepseek_cache_reuse_ablation_v1'
MODEL = BASE/'models/DeepSeek-V2-Lite-604d5664'
ARMS = ('lod', 'lru', 'fate')
PHASES = ('prepare', 'measure', 'report')
CAP = 256 << 20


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
    files = [BASE/'moe_am'/('fate_paper'+tail+'.py') for tail in ('','_policy','_quant','_cache','_live','_run','_report')]
    files.append(BASE/'tests/test_fate_paper.py')
    files += sorted((BASE/'vendor/fate_paper_hqq').rglob('*.py'))
    cfg=dict(sources={str(p):sha_file(p) for p in files},parent_identity=parent_config['identity'],
        input_manifest_sha256=sha_file(OLD/'inputs.json'),model_revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        model='DeepSeek-V2-Lite (native Transformers, adapted model rather than original DeepSeekMoE16B)',
        runtime='Existing Torch2.11/cu130/Transformers5.14.1, eager, BF16 compute, greedy,batch1,seed17,4CPU quota/TorchBLAS1',
        arms=list(ARMS),requests=5,rounds=3,formal_trials=45,max_new_tokens=65,
        GPU_sample_target_bytes=13000000000,allocator_limit_bytes=11000000000,
        quantizer='Official HQQ0.2.8.post1 optimizeTrue, axis0, group64/32, packed INT4/INT2 with BF16 metadata',
        quantized_disk_copy=False,prefetch='real source Norm->asyncCPU nextGate; strictp75 then measured time-budget TopN',
        shallow='first4MoE layers priority, remainingcapacity evenly distributed',replacement='per-layer ARC with completion/lease protection',
        prefill='predicted Top6 Token workload picks low-popularity INT2, popularity-order transfers, ready-first native computation',
        request_lifetime='warm mappings within each5request block; blockinitialization+8decodewarmup separate,3rounds rotate methods',
        quality_calibration='MMLUdev32 seed17 from c30699e8356da336a370243923dbaf21066bb9fe; p0/.25/.5 vsBF16, largestobserved<=1pp loss',
        mmlu_parquet_sha256='2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f',
        dataset_model_hardware_adaptation='Fixed existing5GSM fullinputs andL20/13GB; not originalpaper exact model/hardware/promptlength',
        artifact_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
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




def worker(phase, lease):
    import torch
    torch.set_num_threads(1)
    cfg = freeze(); check_lease(lease); budget(8<<20)
    if phase == 'prepare':
        suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_fate_paper')
        tested = unittest.TextTestRunner(verbosity=2).run(suite)
        if not tested.wasSuccessful() or tested.skipped:raise RuntimeError('Fate CPU contracts failed')
        from .cache_ablation_gpu import load_reference
        inputs = read_json(OLD/'inputs.json')
        for row in inputs['requests']:
            check_lease(lease)
            for path, sha in (('trace_path', 'trace_sha256'), ('metadata_path', 'metadata_sha256')):
                if sha_file(row[path]) != row[sha]:raise RuntimeError('Original input asset changed')
            load_reference(row)
        for p in (ROOT,):
            p.mkdir(exist_ok=True); shutil.copyfile(OLD/'inputs.json', p/'inputs.json')
        prepare_calibration()
        result = dict(passed=True, contracts=tested.testsRun, inputs_sha256=sha_file(ROOT/'inputs.json'))
    elif phase == 'measure':
        from .cache_transfer_probe import enforce_device_limit
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        samples = DeviceSamples(lambda: gpu_snapshot(lease), maximum=500000)
        guard = SampledMemoryGuard(samples, enforce_device_limit, lease, fault_path=ROOT/'memory_fault.json').start()
        try:
            from .fate_paper_run import run
            result = run(dict(phase=phase, model_path=str(MODEL), lease_path=str(lease), identity=cfg['identity']), guard)
        finally:guard.stop()
    else:
        from .fate_paper_report import report
        result = report(ROOT)
    if not result['passed'] or freeze() != cfg:raise RuntimeError('Fate result/source identity changed')
    if phase in ('prepare', 'report') and torch.cuda.is_initialized():raise RuntimeError('CPU worker initialized CUDA')
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], phase=phase, result=result, at=now()))


def prepare_calibration():
    import io,urllib.request,hashlib
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    revision='c30699e8356da336a370243923dbaf21066bb9fe'
    u='https://huggingface.co/datasets/cais/mmlu/resolve/'+revision+'/all/dev-00000-of-00001.parquet'
    path=ROOT/'mmlu_dev.parquet'
    if not path.exists() or sha_file(path)!='2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f':
        raise ValueError('The pinned small MMLU dev file must be fetched before the network-isolated CPU worker')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    if any(len(tokenizer.encode(' '+k,add_special_tokens=False))!=1 for k in 'ABCD'):
        raise ValueError('MMLU answer encoding must be single Token')
    records=[]
    for index,r in enumerate(pq.read_table(path).to_pylist()):
        prompt=r['question']+'\n'+'\n'.join(f'{chr(65+i)}. {x}' for i,x in enumerate(r['choices']))+'\nAnswer:'
        if len(tokenizer.encode(prompt,add_special_tokens=True))<=512:
            records.append(dict(id='mmlu:dev:'+str(index),subject=r['subject'],prompt=prompt,answer=chr(65+r['answer'])))
    chosen=random.Random(17).sample(records,32)
    atomic_json(ROOT/'mmlu.json',dict(source=u,revision=revision,parquet_sha256=sha_file(path),seed=17,items=chosen))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    cfg = freeze(); budget(8<<20)
    if phase=='prepare' and not (ROOT/'mmlu_dev.parquet').exists():
        import urllib.request,hashlib
        u='https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/dev-00000-of-00001.parquet'
        raw=urllib.request.urlopen(u,timeout=30).read(1<<20)
        if hashlib.sha256(raw).hexdigest()!=cfg['mmlu_parquet_sha256']:raise ValueError('MMLU source identity changed')
        (ROOT/'mmlu_dev.parquet').write_bytes(raw)
    seal, out = ROOT/'receipts'/(phase+'.json'), ROOT/'phases'/(phase+'.json')
    if seal.exists():
        value = read_json(seal)
        if value['identity'] != cfg['identity'] or value['output_sha256'] != sha_file(out):raise RuntimeError('Fate sealed phase changed')
        return
    gpu = phase == 'measure'
    with installed(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
            if not gpu:argv += ['CUDA_VISIBLE_DEVICES=']
            argv += ['python3', '-m', 'moe_am.fate_paper', phase, '--worker', '--lease-path', str(monitor.path)]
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
