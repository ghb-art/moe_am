"""Unrun, independent two-arm CUDA-activity diagnostic over sealed v4/v5.

The shared worker's internal 'timing' stage is used ONLY to obtain its existing
8-decode warmup. Its fixed request list is scoped to the first of the original
five IDs, then the one diagnostic request is capped at8 decode and profiled.
These profiled request durations are never formal performance measurements.
No controller/worker or model/cache/predictor implementation is duplicated.
"""
import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import shutil

from .common import atomic_json,digest,now,read_json,sha_file
from .gamma_async_report import REQUEST_IDS as ORIGINAL_REQUEST_IDS
from .cpu_dma_trace import MAX_BYTES
from . import cpu_specialized as campaign

ROOT=Path('/opt/moe/data/results/deepseek_cpu_dma_diagnostic_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_cpu_dma_diagnostic_v1')
FILES=('cpu_dma_diagnostic.py','cpu_dma_trace.py')
TESTS=('tests.test_cpu_dma_diagnostic','tests.test_cpu_dma_trace')
PARENTS=('moe_am.cpu_borrow_system','moe_am.cpu_executor_system')


def selected():
    value=read_json(ROOT/'base_selection.json')
    if value.get('parent_module') not in PARENTS:raise ValueError('Select one completed v4/v5 system module')
    parent=importlib.import_module(value['parent_module'])
    arms=value.get('lru_arm'),value.get('cpu_arm')
    if parent.mode_for(arms[0])!='demand' or parent.mode_for(arms[1])!='background':
        raise ValueError('Select one measured LRU arm and one measured CPU-background arm')
    return value,parent,arms


def evidence():
    value,parent,arms=selected()
    config_path=parent.ROOT/'run_config.json';summary_path=parent.ROOT/'report/summary.json'
    config,summary=read_json(config_path),read_json(summary_path)
    if (value.get('parent_config_sha256')!=sha_file(config_path)
            or value.get('parent_summary_sha256')!=sha_file(summary_path)
            or summary.get('passed') is not True or summary.get('complete') is not True
            or summary.get('identity')!=config.get('identity')
            or summary.get('config_sha256')!=sha_file(config_path)
            or summary.get('native_generation_and_routing_equal') is not True
            or summary.get('cpu_prediction_candidate_fallback_and_ids_equal') is not True
            or not set(arms)<={row['arm'] for row in summary['groups']}):
        raise ValueError('Selected final measured parent report/config is incomplete or changed')
    for name,wanted in config['sources'].items():
        if sha_file(campaign.source_path(name))!=wanted:raise ValueError('Selected parent source changed: '+name)
    inherited=parent.evidence()
    if inherited!=config['parent_evidence']:raise ValueError('Selected parent dependency evidence changed')
    return {'selection':value,'selection_sha256':sha_file(ROOT/'base_selection.json'),
        'parent_identity':config['identity'],'parent_config_sha256':sha_file(config_path),
        'parent_summary_sha256':sha_file(summary_path),'parent_sources':config['sources'],
        'parent_evidence':inherited,'original_five_request_ids':list(ORIGINAL_REQUEST_IDS),
        'profile_request_id':ORIGINAL_REQUEST_IDS[0],'profile_only':True,
        'internal_worker_stage':'timing solely to reuse existing8-decode warmup; never formal timing',
        'warmup_decode_steps':8,'capture_decode_steps':8,'max_trace_bytes_per_arm':MAX_BYTES}


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>512<<20:
        raise RuntimeError('DMA diagnostic exceeds512MiB total artifacts')
    if shutil.disk_usage('/opt/moe/data').free<(20<<30)+additional:raise RuntimeError('20GiB disk reserve reached')
    v2_budget(additional,limit_bytes=32<<30)


def freeze():
    parent=evidence();sources=campaign.sources();_,_,arms=selected()
    content={'sources':sources,'parent_evidence':parent,'arms':list(arms),'profile_only':True,
        'requests_per_arm':1,'warmup_requests_per_arm':1,'rounds':1,'threads':1,
        'slots':256,'sample_limit':13_000_000_000,'stop_after_this_campaign':True}
    identity=digest(content);path=ROOT/'run_config.json'
    if path.exists():
        if read_json(path).get('identity')!=identity:raise ValueError('Frozen DMA diagnostic identity changed')
    else:
        space(1<<20);ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
        atomic_json(path,{'identity':identity,**content,'at':now()})
        for name in (*FILES,*TESTS):
            destination=EXECUTION/'source'/name
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(campaign.source_path(name),destination)
    return identity


@contextmanager
def capture_first(arm,attempt_nonce):
    """Wrap existing trial calls; do not add a manual request inside a trial."""
    from . import cpu_background_live as live,gamma_async_report as ids
    from .cpu_dma_trace import Context,parse_trace
    previous,previous_ids=live.run,ids.REQUEST_IDS
    if tuple(previous_ids)!=tuple(ORIGINAL_REQUEST_IDS):raise ValueError('Original fixed five-request list changed')
    ids.REQUEST_IDS=ORIGINAL_REQUEST_IDS[:1]
    calls=0;capture_path=ROOT/arm/'captures'/attempt_nonce
    def trial(ctx,*args,**kwargs):
        nonlocal calls
        calls+=1
        record=args[5] if len(args)>5 else kwargs.get('record')
        if record is None or record.get('id')!=ORIGINAL_REQUEST_IDS[0]:
            raise ValueError('DMA diagnostic must use the original first timing request')
        if calls==1:
            if kwargs.get('maximum')!=9:raise ValueError('Existing8-decode warmup must precede profiling')
            result=previous(ctx,*args,**kwargs)
            if result.get('decode_steps')!=8:raise ValueError('Existing warmup did not complete eight decode')
            return result
        if calls!=2:raise ValueError('Only one warmup and one profile request are allowed')
        options=dict(kwargs);options['maximum']=9
        with Context(ctx.model,capture_path) as capture:result=previous(ctx,*args,**options)
        if result.get('decode_steps')!=8 or not capture.result.get('passed'):
            raise ValueError('DMA capture did not cover eight real decode forwards')
        parsed=parse_trace(capture_path/'trace.json')
        if not parsed['passed']:raise ValueError('Trace lacks actual Kineto device activity')
        space(1<<20)
        atomic_json(capture_path/'activity.json',parsed)
        result.update(profile_only=True,formal_performance_measurement=False,
            dma_capture=str(capture_path),dma_capture_sha256=sha_file(capture_path/'capture.json'),
            dma_trace_sha256=sha_file(capture_path/'trace.json'),dma_activity_sha256=sha_file(capture_path/'activity.json'))
        return result
    live.run=trial
    try:
        yield
        if calls!=2:raise ValueError('Incomplete warmup/profile request pair')
    finally:live.run=previous;ids.REQUEST_IDS=previous_ids


def worker(job):
    _,parent,arms=selected()
    if job.get('stage')!='timing' or job.get('arm') not in arms or job.get('round')!=0:
        raise ValueError('Diagnostic worker only accepts its two fixed profile-only jobs')
    space(MAX_BYTES+(2<<20))
    with capture_first(job['arm'],job['attempt_nonce']):return parent.worker(job)


def report_worker():
    config=read_json(ROOT/'run_config.json');rows=[]
    if config['parent_evidence']!=evidence():raise ValueError('Diagnostic parent evidence changed before publication')
    for arm in config['arms']:
        mode=selected()[1].mode_for(arm)
        base=ROOT/arm/'timing'/mode/'0';seal=read_json(base/'release_complete.json')
        complete=read_json(base/'complete.json');trial_path=base/ORIGINAL_REQUEST_IDS[0].replace(':','_')/'trial.json'
        trial=read_json(trial_path);marker=read_json(trial_path.parent/'complete.json')
        identity=campaign.group_identity(config['identity'],'timing',arm,0)
        if (not seal.get('passed') or not complete.get('passed') or complete.get('requests')!=1
                or seal.get('identity')!=identity or complete.get('identity')!=identity
                or seal.get('report_sha256')!=sha_file(base/'complete.json')
                or marker.get('passed') is not True or marker.get('identity')!=identity
                or marker.get('trial_sha256')!=sha_file(trial_path)
                or marker.get('events_sha256')!=sha_file(trial_path.parent/'events.json.gz')
                or not trial.get('profile_only') or trial.get('decode_steps')!=8):
            raise ValueError('Complete validated diagnostic request and owned release are required')
        path=Path(trial['dma_capture']);trace=path/'trace.json';activity=path/'activity.json'
        if (sha_file(trace)!=trial['dma_trace_sha256'] or sha_file(activity)!=trial['dma_activity_sha256']
                or sha_file(path/'capture.json')!=trial['dma_capture_sha256']):raise ValueError('DMA artifact identity changed')
        rows.append({'arm':arm,'mode':mode,'request_id':ORIGINAL_REQUEST_IDS[0],
            'trial_sha256':sha_file(trial_path),'trace_sha256':sha_file(trace),
            'capture':read_json(path/'capture.json'),'activity':read_json(activity),
            'release_sha256':sha_file(base/'release_complete.json')})
    out=ROOT/'report';out.mkdir(parents=True,exist_ok=True);space(1<<20)
    summary={'passed':True,'complete':True,'profile_only':True,'identity':config['identity'],
        'config_sha256':sha_file(ROOT/'run_config.json'),'parent_evidence':evidence(),'groups':rows,
        'interpretation':'Independent intrusive8-decode CUDA activity slices after warmup; not formal timings or full-request bandwidth attribution. Separate traces are never clock-merged.','at':now()}
    atomic_json(out/'summary.json',summary)
    text=['# 独立DMA／kernel活动诊断','','仅在已完成的v4/v5设置上进行；每组先预热8次decode，再独立采集固定首题8次decode。',
        '内部复用旧worker的timing阶段是为了使用其预热逻辑；这些请求不属于正式计时结果。',
        '采集前排空prefill GPU尾部，profiler结束还会同步；该扰动及CPU尾部晚交付限制均保留在capture.json。',
        '仅比较同一trace、同一device的真实CUDA memcpy与kernel区间；不将区间和当主墙钟，不跨片段拼接时钟。','']
    for row in rows:
        text.append(f"- {row['arm']}：真实CUDA活动{row['activity']['device_activity_events']}条，详细DMA字节、并集及重叠见activity.json。")
    (out/'summary.md').write_text('\n'.join(text)+'\n')


def status(phase=None,**fields):
    if phase is not None:atomic_json(ROOT/'status.json',{'phase':phase,'profile_only':True,**fields,'at':now()})
    return read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started','profile_only':True}


@contextmanager
def scope():
    from . import gamma_async_guard as guard,c4_guarded_docker_v1 as docker,cpu_fast_pipeline as budget
    _,parent,arms=selected()
    values={'ROOT':ROOT,'EXECUTION':EXECUTION,'ARMS':arms,'FILES':FILES,'TESTS':TESTS,
        'mode_for':parent.mode_for,'space':space,'evidence':evidence,'execution':parent.execution,
        'decorate_trial':parent.decorate_trial,'freeze':freeze,'status':status}
    previous={name:getattr(campaign,name) for name in values}
    gpu,cpu,old_space=guard.run_gpu_container,docker.run_cpu_container,budget.space
    def redirect(argv):return ['moe_am.cpu_dma_diagnostic' if value=='moe_am.cpu_specialized' else value for value in argv]
    def gpu_run(monitor,argv,**kwargs):return gpu(monitor,redirect(argv),**kwargs)
    def cpu_run(monitor,argv,**kwargs):return cpu(monitor,redirect(argv),**kwargs)
    for name,value in values.items():setattr(campaign,name,value)
    guard.run_gpu_container,docker.run_cpu_container,budget.space=gpu_run,cpu_run,space
    try:yield
    finally:
        for name,value in previous.items():setattr(campaign,name,value)
        guard.run_gpu_container,docker.run_cpu_container,budget.space=gpu,cpu,old_space


def run():
    evidence();freeze()
    proof=read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if proof.get('passed') is not True or proof.get('sources')!=campaign.sources():campaign.tests()
    campaign.launch([('timing',arm,0) for arm in selected()[2]])
    campaign.report()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','worker','report_worker','status'))
    parser.add_argument('--job');args=parser.parse_args()
    if args.command=='status':print(json.dumps(status(),ensure_ascii=False))
    else:
        with scope():
            if args.command=='worker':worker(read_json(args.job))
            else:globals()[args.command]()
