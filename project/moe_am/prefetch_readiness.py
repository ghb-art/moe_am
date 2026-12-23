"""Supplemental all-copy readiness diagnostic; sealed timings are read-only."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import csv
import gzip
import json
import shutil
import statistics
import time
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_readiness_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_readiness_v1')
PRIOR=ROOT.parent/'deepseek_cache_reuse_ablation_v1'
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
CAP=64<<20
PHASES=('prepare','measure','report')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage(ROOT if ROOT.exists() else ROOT.parent).free
    if size+additional>CAP or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('Readiness diagnostic storage reserve reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def freeze():
    from .cache_ablation import freeze as original
    parent=original()
    if not read_json(PRIOR/'final_complete.json')['passed']:raise RuntimeError('Parent not complete')
    files=[BASE/'moe_am/prefetch_readiness.py',BASE/'moe_am/prefetch_ready_probe.py',
           BASE/'tests/test_prefetch_ready_probe.py']
    value=dict(sources={str(p):sha_file(p) for p in files},parent_identity=parent['identity'],
        parent_complete_sha256=sha_file(PRIOR/'final_complete.json'),
        inputs_sha256=sha_file(PRIOR/'inputs.json'),requests=5,rounds=3,arm='lru_prefetch',
        checkpoint='Native Top-6 IDs delivered to CPU; batch protected, before first demand acquire',
        denominator='Every physically started prefetch, regardless of native selection',
        readiness='Same copy still mapped in its slot/generation, no busy reservation, copy Event complete',
        threads=1,GPU_sample_target_bytes=13000000000,slots=256,performance_comparison=False)
    value['identity']=digest(value)
    path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise RuntimeError('Readiness source identity changed')
    else:
        ROOT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
        for p in files:
            dest=EX/'source'/value['identity']/p.relative_to(BASE)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        atomic_json(path,value)
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def measure(job,guard):
    from . import cache_ablation_gpu as gpu,cache_ablation_live as live
    from .prefetch_ready_probe import installed
    old_root,old_arms,old_plan,old_live=gpu.ROOT,gpu.ARMS,gpu.plan,live.run_request
    def plan(ids,stage):
        if stage!='pilot':raise ValueError('One supplemental stage only')
        return [(n,rid,'lru_prefetch') for n in range(3) for rid in ids]
    def run_request(ctx,*args,**kwargs):
        if kwargs['maximum']==9:kwargs['audit']=True
        with installed(ctx) as probe:
            result=old_live(ctx,*args,**kwargs)
            observation=probe.finish(result['decode_steps'])
        actual=[r for r in result['transfers'] if r['kind']=='prefetch' and r['phase']=='decode']
        if ({(r['step'],r['layer'],r['expert']) for r in actual}
                !={(r['step'],r['layer'],r['expert']) for r in observation['events']}
                or len(actual)!=observation['total']):
            raise RuntimeError('Physical prefetch denominator differs from readiness observations')
        result['readiness']=observation
        if kwargs['maximum']==9:
            atomic_json(ROOT/'audited_warmup.json',dict(passed=True,decode_steps=result['decode_steps'],
                prediction_state_checks=result['audit_checks'],
                real_residual_checks=result['queue']['residual_audit_events'],
                all_prefetches_observed=observation['total']))
        return result
    gpu.ROOT,gpu.ARMS,gpu.plan,live.run_request=ROOT,('lru_prefetch',),plan,run_request
    try:return gpu.run(dict(job,stage='pilot'),guard)
    finally:gpu.ROOT,gpu.ARMS,gpu.plan,live.run_request=old_root,old_arms,old_plan,old_live


def report():
    rows=[];events=[];evidence={}
    stage=read_json(ROOT/'gpu/pilot/complete.json')
    if stage['trials']!=15 or not stage['resources_closed']:raise RuntimeError('Measurement incomplete')
    for proof in stage['trial_receipts']:
        p=Path(proof['path']);receipt=read_json(p);d=p.parent
        if sha_file(d/'trial.json')!=receipt['trial_sha256'] or sha_file(d/'events.json.gz')!=receipt['events_sha256']:
            raise RuntimeError('Committed diagnostic files changed')
        raw=read_json(d/'trial.json');o=raw['readiness']
        if raw['decode_steps']!=64 or raw['prediction_reference_checks']!=1600:
            raise RuntimeError('Original prediction coverage changed')
        if o['ready']+o['not_ready']!=o['total'] or len(o['checkpoints'])!=1600:
            raise RuntimeError('All-copy readiness accounting differs')
        counts={}
        for event in o['events']:
            counts[event['reason']]=counts.get(event['reason'],0)+1
            events.append(dict(request_id=raw['request_id'],round=raw['round'],**event))
        rows.append(dict(request_id=raw['request_id'],round=raw['round'],total=o['total'],
            ready=o['ready'],not_ready=o['not_ready'],ready_fraction=o['ready']/o['total'],
            not_ready_fraction=o['not_ready']/o['total'],
            copy_complete=sum(e['copy_complete']is True for e in o['events']),
            copy_complete_unknown=sum(e['copy_complete']is None for e in o['events']),
            maximum_snapshot_us=max((c['finished_ns']-c['started_ns'])/1000 for c in o['checkpoints']),
            **{'reason_'+k:v for k,v in counts.items()}))
        evidence[str(p)]=sha_file(p)
    ids=read_json(ROOT/'inputs.json')['request_ids']
    if {(r['request_id'],r['round'])for r in rows}!={(rid,n)for rid in ids for n in range(3)}:
        raise RuntimeError('Incomplete5x3 panel')
    summary={k:statistics.mean(r[k] for r in rows) for k in
             ('total','ready','not_ready','ready_fraction','not_ready_fraction','copy_complete','copy_complete_unknown')}
    summary.update(ready_share_of_all_copies=summary['ready']/summary['total'],
        not_ready_share_of_all_copies=summary['not_ready']/summary['total'],trials=15,unique_requests=5,
        selection_used_for_classification=False,old_1986_reclassified=False,
        checkpoint=read_json(ROOT/'config.json')['checkpoint'],
        timing_results_are_diagnostic_only=True)
    out=ROOT/'report';out.mkdir(exist_ok=True)
    for name,data in (('by_request_round.csv',rows),('all_prefetch_readiness.csv',events)):
        fields=list(dict.fromkeys(k for r in data for k in r))
        with (out/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(data)
    atomic_json(out/'summary.json',summary)
    text=f'''本次补测只统计全部已启动预取的就绪状态，不依据是否被原生Top-6选中分组。

沿用原5道GSM8K、每题3轮；原模型、LRU、预测器与历史库保持一致。统一检查点为真实Top-6已交付CPU、完整需求批次保护建立后、第一次按需获取之前。就绪要求复制完成且同一物理槽/世代仍映射该专家、没有未完成提交预留。读取Event只query，不新增同步等待。

平均每请求全部预取{summary['total']:.3f}次，其中已就绪{summary['ready']:.3f}次，未就绪{summary['not_ready']:.3f}次。按全部物理预取计的就绪率{summary['ready_share_of_all_copies']:.4%}。逐请求比例平均{summary['ready_fraction']:.4%}。

旧实验的1986次无法回溯精确重分类，本报告是新增同设置诊断。快照查询会轻微扰动调度，因此本轮耗时不作为优化或加速结果；旧正式计时原样保留。快照是短暂查询窗口而非理想同时采样，窗口长度保存在CSV。未就绪包括复制未完、逻辑提交未完、或复制已完成但已不再驻留；不将它们全部等同于GPU停顿。

复现：python3 -m moe_am.prefetch_readiness run
'''
    (out/'summary.md').write_text(text)
    result=dict(passed=True,summary=summary,inputs=evidence,
        outputs={p.name:sha_file(p)for p in out.iterdir() if p.name!='complete.json'})
    atomic_json(out/'complete.json',result);return result


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=freeze();check_lease(lease);budget(8<<20)
    if phase=='prepare':
        suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_prefetch_ready_probe')
        tests=unittest.TextTestRunner(verbosity=2).run(suite)
        if not tests.wasSuccessful() or tests.skipped:raise RuntimeError('Readiness contracts failed')
        shutil.copyfile(PRIOR/'inputs.json',ROOT/'inputs.json')
        result=dict(passed=True,contracts=tests.testsRun,inputs_sha256=sha_file(ROOT/'inputs.json'))
    elif phase=='measure':
        from .cache_transfer_probe import enforce_device_limit
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
        guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'memory_fault.json').start()
        try:result=measure(dict(model_path=str(MODEL),lease_path=str(lease),identity=cfg['identity']),guard)
        finally:guard.stop()
    else:result=report()
    if not result['passed'] or freeze()!=cfg:raise RuntimeError('Supplemental result or source identity differs')
    if phase!='measure' and torch.cuda.is_initialized():raise RuntimeError('CPU phase initialized CUDA')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    cfg=freeze();budget(8<<20);seal=ROOT/'receipts'/(phase+'.json');out=ROOT/'phases'/(phase+'.json')
    if seal.exists():
        receipt=read_json(seal)
        if receipt['identity']!=cfg['identity'] or receipt['output_sha256']!=sha_file(out):raise RuntimeError('Phase seal changed')
        return
    gpu=phase=='measure'
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_readiness',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json',dict(phase='waiting_'+phase,at=now(),automatic_resume=False))
                previous=set((EX/'guard/attempts').glob('ready-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control() as observations:
                            try:attempt=guard.run_gpu_container(monitor,argv,label='ready-'+phase)
                            finally:atomic_json(EX/(phase+'_exit.json'),observations)
                    else:attempt=run_cpu_container(monitor,argv,label='ready-'+phase)
                    break
                except BusinessBusy:monitor.rearm()
                except RuntimeError as error:
                    if not gpu or error.args!=('Container root PID is not in its cgroup',):raise
                    created=set((EX/'guard/attempts').glob('ready-'+phase+'_*'))-previous
                    if len(created)!=1 or not out.exists():raise
                    attempt=created.pop()
                    atomic_json(EX/(phase+'_exit_warning.json'),dict(attempt=str(attempt),warning=repr(error)));break
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    if (terminal.get('ExitCode')!=0 or terminal.get('Running')is not False or terminal.get('Pid')!=0
            or terminal.get('OOMKilled') or release.get('released')is not True
            or gpu and release.get('gpu_release',{}).get('verified')is not True
            or read_json(out)['identity']!=cfg['identity'] or freeze()!=cfg):
        raise RuntimeError('Supplemental result or resource release failed')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path',type=Path)
    args=parser.parse_args()
    if args.worker:worker(args.command,args.lease_path)
    elif args.command=='status':print(json.dumps(read_json(ROOT/'status.json')if(ROOT/'status.json').exists()else{'phase':'not_started'}))
    elif args.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=freeze()['identity'],at=now(),automatic_resume=False,resources=budget()))
        atomic_json(ROOT/'status.json',dict(phase='complete',at=now(),automatic_resume=False))
    else:launch(args.command)


if __name__=='__main__':main()
