"""Same eight-request comparison, retaining CPU/score changes without a budget.

The completed full-combination trial remains untouched. This separate driver
uses its real CPU equivalence/smoke receipts and CPU binary read-only; it adds
24 real timing requests, three explicit warmups and 16 independent diagnostics.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import sys

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_ready_bench as base

BASE=base.BASE; MODEL=base.MODEL; CATEGORIES=base.CATEGORIES
ROOT=base.ROOT.parent/'deepseek_wildchat_ready_score_v1'
EX=base.EX.parent/'deepseek_wildchat_ready_score_v1'
PHASES=('timing','diagnose','report')


def require(ok,message):
    if not ok: raise ValueError(message)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=sum(tree_bytes(p) for p in (ROOT,EX,base.ROOT,base.EX))
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent);free=shutil.disk_usage('/opt/moe/data').free
    require(size+additional<=128<<20 and total+additional<=36<<30 and free-additional>=20<<30,
            'Combined new128MiB/global36GiB/free20GiB limit')
    return dict(combined_new_bytes=size,global_bytes=total,free_bytes=free)


def config():
    parent=base.config();source=Path(__file__).resolve();build=base.EX/'scored_route_build/build.json'
    base.accepted('audit',parent);base.accepted('accuracy',parent);base.accepted('smoke',parent)
    settings=dict(parent['settings'],new_missing_prefetch_cap=None,window='disabled',gate_budget=False)
    value=dict(parent,sources={str(source):sha_file(source)},retained={**parent['sources'],**parent['retained']},
        parent_identity=parent['identity'],run_scope='CPU exact-mask reuse and true score order; no copy/window budget',
        settings=settings,real_smoke_requests=0,reused_real_smoke_requests=6,
        shared_scored_build_path=str(build),shared_scored_build_sha256=sha_file(build),
        reused_accuracy_path=str(base.ROOT/'accuracy/complete.json'),
        reused_accuracy_sha256=sha_file(base.ROOT/'accuracy/complete.json'),
        reused_smoke_path=str(base.ROOT/'smoke/complete.json'),reused_smoke_sha256=sha_file(base.ROOT/'smoke/complete.json'),
        combined_artifact_limit=128<<20)
    value.pop('identity',None);value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen score-only configuration changed')
    else:
        budget(1<<20);atomic_json(path,value)
        dest=EX/'source'/value['identity']/source.name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,dest)
        atomic_json(ROOT/'reused_sources.json',{key:value[key] for key in (
            'parent_identity','shared_scored_build_path','shared_scored_build_sha256',
            'reused_accuracy_path','reused_accuracy_sha256','reused_smoke_path','reused_smoke_sha256')})
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=128<<20;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


@contextmanager
def no_budget():
    from . import wildchat_ready_schedule as schedule, wildchat_ready_live as live
    from .wildchat_ready_cpu import load
    original_schedule,original_load=schedule.installed,live._load_scored
    def installed(enabled=True,**kwargs):
        require('gate_budget' not in kwargs or kwargs['gate_budget'] is False,'Score-only may not enable a budget')
        return original_schedule(enabled=enabled,**dict(kwargs,gate_budget=False))
    def shared_load(experiment,build=False):
        require(not build and Path(experiment.EX)==EX,'Only read-only shared CPU binary load is allowed')
        return load(base.EX/'scored_route_build')
    schedule.installed,live._load_scored=installed,shared_load
    try:yield
    finally:schedule.installed,live._load_scored=original_schedule,original_load


def report():
    from .wildchat_ready_report import load_trials,performance,readiness,paired,csv_bytes
    cfg=config();parent=base.config()
    accuracy=base.accepted('accuracy',parent);base.accepted('smoke',parent)
    timing,trials=load_trials(ROOT,'timing',24,cfg['trial_ids'])
    diagnostic,probed=load_trials(ROOT,'diagnose',16,cfg['trial_ids'])
    require(len(timing['warmups'])==3,'Keep the three separate warmups explicit')
    requests,summary,copies,copy_summary=performance(trials)
    ready_requests,ready_summary,reasons=readiness(probed)
    differences=[paired(requests,metric,baseline) for baseline in ('reference','demand')
                 for metric in ('request_ms','decode_ms_per_token')]
    selected=[x for x in ready_requests if x['scope']=='nonresident4_26' and x['segment']=='main_exclude_decode0']
    ready_diff=[paired(selected,metric,'reference') for metric in (
        'predicted_all6_ready_rate','native_all6_ready_rate','native_expert_ready_rate')]
    text=['WildChat八题：保留CPU与同次Top-k得分排序，关闭过于保守的复制/窗口预算','',
        '本轮独立24次正式请求、3次预热、16次就绪诊断；旧full-combination数据不混入本轮性能差值。',
        '80题124175事件一致性、6次真实smoke和CPU二进制仅只读复用；来源SHA见reused_sources.json。',
        '现有SubmittedBatchAdmission、原预测Top6、FIFO64、560槽与原生模型数学保持。',
        'gate_budget=False；scheduler元数据copy_cap=2仅是未启用参数，不限制本轮实际每目标预取数。',
        '方法 | 请求ms | decode ms/Token | CPU-ready ms | demand复制 | prefetch复制']
    fmt=lambda v:'未测' if v is None else f'{v:.3f}'
    for row in summary:text.append(' | '.join([row['arm']]+[fmt(row[k]) for k in (
        'request_ms','decode_ms_per_token','cpu_ready_ms_mean','demand_copies','prefetch_copies')]))
    text+=['','optimized减对照；负时间差更快。2000次整请求配对bootstrap：']
    for row in differences:text.append(f"{row['baseline']} {row['metric']}: {fmt(row['delta'])}，95% [{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}]")
    text+=['','独立就绪诊断，物理4–26层、排除decode0：']
    for row in ready_summary:
        if row['scope']=='nonresident4_26' and row['segment']=='main_exclude_decode0':
            text.append(f"{row['arm']}: 预测全6 ready {fmt(100*row['predicted_all6_ready_rate'])}%；真实全6 ready {fmt(100*row['native_all6_ready_rate'])}%；真实逐专家ready {fmt(100*row['native_expert_ready_rate'])}%")
    text+=['','八题单轮，区间仅描述本批条件差异，不含跨轮波动；未据结果调参。',
        '诊断不混正式延迟。检查点为native ID已到CPU、batch保护后且首次需求获取前的顺序非阻塞观察。',
        '全ready包括原缓存命中；物理copy四态不按是否选中筛除。CPU-ready包含队列/D2H/计算；复制CUDA区间不等于主路径等待，各分项不相加。']
    folder=ROOT/'report';folder.mkdir(exist_ok=True)
    artifacts={'request_results.csv':csv_bytes(requests),'summary.csv':csv_bytes(summary),
        'paired_differences.csv':csv_bytes(differences),'copy_by_request.csv':csv_bytes(copies),
        'copy_summary.csv':csv_bytes(copy_summary),'readiness_by_request.csv':csv_bytes(ready_requests),
        'readiness_summary.csv':csv_bytes(ready_summary),'readiness_paired_differences.csv':csv_bytes(ready_diff),
        'copy_readiness_reasons.csv':csv_bytes(reasons),'RESULTS.txt':('\n'.join(text)+'\n').encode()}
    for name,data in artifacts.items():
        p=folder/name
        if p.exists():require(p.read_bytes()==data,'Refuse to overwrite a different report')
        else:p.write_bytes(data)
    result=dict(passed=True,identity=cfg['identity'],formal_requests=24,diagnostic_requests=16,
        reused_accuracy_receipt_sha256=sha_file(base.ROOT/'receipts/accuracy.json'),
        reused_smoke_receipt_sha256=sha_file(base.ROOT/'receipts/smoke.json'),
        outputs={name:sha_file(folder/name) for name in artifacts},at=now())
    atomic_json(folder/'complete.json',result);return result


def accepted(phase,cfg):
    from .speculating_experts import usable
    receipt=read_json(ROOT/'receipts'/(phase+'.json'));path=ROOT/'phases'/(phase+'.json')
    value=read_json(path);attempt=Path(receipt['attempt'])
    require(value['passed'] and receipt['passed'] and value['identity']==receipt['identity']==cfg['identity']
        and receipt['output_sha256']==sha_file(path) and usable(attempt,phase!='report')
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json'),'Actual normal exit/release required')
    return value


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    if phase=='report':value=report()
    else:
        from .wildchat_ready_live import run
        with no_budget():value=run(phase,lease,sys.modules[__name__])
    require(value['passed'] and config()==cfg,'Score-only result/source identity changed')
    budget(1<<20);atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES,'Unknown score-only phase');cfg=config()
    require(read_json(base.ROOT/'complete.json')['passed'],'Finish the original combination before this separate trial')
    for name in base.PHASES:base.accepted(name,base.config())
    for before in PHASES[:PHASES.index(phase)]:accepted(before,cfg)
    if (ROOT/'receipts'/(phase+'.json')).exists():accepted(phase,cfg);return
    gpu=phase!='report';path=ROOT/'phases'/(phase+'.json')
    atomic_json(ROOT/'status.json',dict(stage='waiting_admission',phase=phase,at=now()))
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        kind=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with kind(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.wildchat_ready_score',phase,'--worker','--lease-path',str(monitor.path)]
            if gpu:
                with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                    attempt=guard.run_gpu_container(monitor,argv,label='wildchat-ready-score-'+phase)
            else:attempt=run_cpu_container(monitor,argv,label='wildchat-ready-score-'+phase)
    require(usable(attempt,gpu) and read_json(path)['passed'],'Score-only phase failed or release unknown')
    atomic_json(ROOT/'receipts'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],attempt=str(attempt),
        output_sha256=sha_file(path),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:worker(args.command,args.lease_path)
    elif args.command=='status':print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'stage':'not_started'}))
    elif args.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],automatic_resume=False,at=now()))
        atomic_json(ROOT/'status.json',dict(stage='complete',at=now()))
    else:launch(args.command)


if __name__=='__main__':main()
