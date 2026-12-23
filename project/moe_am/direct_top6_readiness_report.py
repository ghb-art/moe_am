"""Request-equal Top6 readiness diagnostics, without a performance comparison.

The two checkpoints are sequential CPU observations. No native Top6 selection
is used to filter predicted experts or physical prefetch copies. Missing and
unknown predictions remain in the denominator of full-Top6 readiness.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import random
import statistics

from .common import atomic_json, now, sha_file
from . import prefetch_multihop_report as old
from .prefetch_inline_report import native_entry_proof

CHECKPOINTS=('gate_pre_cpu_cutoff','native_ids_ready_before_demand')
PRIMARY=CHECKPOINTS[1]
STATUSES=('cached_ready','transfer_inflight','queued_or_missing',
          'evicted_after_completed','unknown','nopred')
COPY_STATUSES=('ready','incomplete','lost','unknown')
SEGMENTS=('all','decode0','decode1plus')
SCOPES=('all_targets','nonresident_targets')
TARGETS=tuple(range(2,27))
DEPTH=3
K=6
SEED=17
BOOTSTRAP_REPEATS=2000
require=old.require


def _segment(step,segment):
    return segment=='all' or (step==0 if segment=='decode0' else step>=1)


def validate_observation(observation):
    """Flatten complete snapshots while preserving each physical-copy identity."""
    rid,steps=observation['request_id'],observation['steps']
    require(type(steps) is int and 0<=steps<=64 and observation['k']==K
        and observation['prefix_readiness'] is True and observation['diagnostic_only'] is True
        and observation['synchronization_used'] is False
        and observation['actual_selection_used_for_classification'] is False,
        'Expected nonblocking, unfiltered Top6 diagnostic observations')
    expected={(cp,step,layer) for cp in CHECKPOINTS for step in range(steps) for layer in TARGETS}
    checks={(row['checkpoint'],row['step'],row['layer']):row for row in observation['checkpoints']}
    require(len(checks)==len(observation['checkpoints']) and set(checks)==expected,
        'Missing or duplicate actual Token/layer/checkpoint')
    predictions=defaultdict(list);copies=defaultdict(list);copy_ids={cp:set() for cp in CHECKPOINTS};identity={}
    for row in observation['predictions']:
        marker=row['checkpoint'],row['step'],row['layer']
        require(marker in expected and row['request_id']==rid and row['status'] in STATUSES,
            'Foreign or invalid predicted-expert observation')
        predictions[marker].append(row)
    require(set(predictions)==expected,'Missing ranked Top6 observations')
    require(type(observation['actual_prefetch_copies']) is int and observation['actual_prefetch_copies']>=0,
        'Invalid actual physical prefetch count')
    for row in observation['copies']:
        marker=row['checkpoint'],row['step'],row['layer'];cp,index=row['checkpoint'],row['physical_copy_id']
        require(marker in expected and row['request_id']==rid and row['status'] in COPY_STATUSES
            and type(index) is int and index>=0 and index not in copy_ids[cp],
            'Foreign, duplicate or invalid physical-copy checkpoint record')
        copy_ids[cp].add(index)
        value=tuple(row.get(key) for key in ('step','layer','expert','submit_ns','generation','slot_index'))
        require(index not in identity or identity[index]==value,'Physical-copy identity changed between checkpoints')
        identity[index]=value;copies[marker].append(row)
    require(copy_ids[CHECKPOINTS[0]]==copy_ids[CHECKPOINTS[1]]
        and len(identity)==observation['actual_prefetch_copies'],
        'Every actual started prefetch copy needs exactly one observation at each checkpoint')
    events=[]
    for marker,check in sorted(checks.items()):
        rows=predictions[marker];counts=Counter(row['status'] for row in rows)
        require(check['request_id']==rid and check['k']==K and len(rows)==K
            and sorted(row['rank'] for row in rows)==list(range(1,K+1))
            and type(check['prediction_present']) is bool
            and 0<=check['started_ns']<=check['finished_ns'],
            'Invalid six-rank checkpoint or observation interval')
        if check['prediction_present']:
            require(counts['nopred']==0 and len({row['expert'] for row in rows})==K
                and all(type(row['expert']) is int and 0<=row['expert']<64 for row in rows),
                'A published prediction must contain six unique actual IDs')
        else:
            require(counts['nopred']==K and all(row['expert'] is None for row in rows),
                'An absent prediction was backfilled with later information')
        ready=counts['cached_ready']==K
        require(check['all_prefix_ready'] is ready,'Full Top6 ready flag differs from observed expert states')
        actual=check['actual_ids']
        require((actual is None) if marker[0]==CHECKPOINTS[0] else
            (len(actual)==len(set(actual))==6 and all(type(v) is int and 0<=v<64 for v in actual)),
            'Checkpoint boundary must distinguish pre-Gate publication from native CPU IDs')
        copied=Counter(row['status'] for row in copies[marker])
        events.append(dict(request_id=rid,checkpoint=marker[0],step=marker[1],layer=marker[2],
            all_top6_cached_ready=ready,prediction_present=check['prediction_present'],
            **{status:counts[status] for status in STATUSES},
            **{'copy_'+status:copied[status] for status in COPY_STATUSES},
            snapshot_us=(check['finished_ns']-check['started_ns'])/1000))
    if 'coverage' in observation:
        for cp in CHECKPOINTS:
            declared=observation['coverage'][cp]
            predicted=Counter(row['status'] for row in observation['predictions'] if row['checkpoint']==cp)
            physical=Counter(row['status'] for row in observation['copies'] if row['checkpoint']==cp)
            require(declared['checkpoints']==steps*len(TARGETS)
                and Counter(declared['prediction_status_counts'])==predicted
                and Counter(declared['copy_status_counts'])==physical,'Probe coverage receipt differs from raw observations')
    return events


def readiness_for_case(raw,kind):
    observation=raw.get('prefetch_readiness')
    if kind in ('smoke','warmup'):
        require(observation is None,'Smoke and warmup retain correctness audits without readiness probes')
        return None
    require(kind=='diagnose' and isinstance(observation,dict)
        and observation['request_id']==raw['id'] and observation['steps']==raw['decode_steps'],
        'Missing or foreign diagnostic readiness data')
    validate_observation(observation)
    # This retained raw validator additionally checks actual ranked IDs,
    # native-ID boundary and transport-record indices. It does not filter by
    # whether an expert was selected by the native Gate.
    from .prefetch_fused_grid_report import readiness_summary
    readiness_summary(raw,DEPTH,K)
    return observation


def _summary(rows):
    count=len(rows);ready=sum(row['all_top6_cached_ready'] for row in rows)
    counts={name:sum(row[name] for row in rows) for name in STATUSES}
    copied={name:sum(row['copy_'+name] for row in rows) for name in COPY_STATUSES}
    return dict(events=count,all_top6_cached_ready=ready,all_prefix_ready=ready,
        pooled_all_top6_cached_ready_fraction=ready/count if count else None,
        prediction_absent_events=sum(not row['prediction_present'] for row in rows),
        unknown_events=sum(row['unknown']>0 for row in rows),
        expert_intents=K*count,ready_experts=counts['cached_ready'],
        expert_ready_fraction=counts['cached_ready']/(K*count) if count else None,**counts,
        physical_copy_count=sum(copied.values()),**{'copy_'+name:copied[name] for name in COPY_STATUSES},
        snapshot_us_mean=statistics.mean(row['snapshot_us'] for row in rows) if count else None,
        snapshot_us_p95=old.quantile([row['snapshot_us'] for row in rows],.95),
        snapshot_us_max=max((row['snapshot_us'] for row in rows),default=None))


def _interval(values):
    if not values:return None,None
    rng=random.Random(SEED)
    boot=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(BOOTSTRAP_REPEATS))
    return boot[49],boot[1949]


def _request_equal(rows,request_ids,*,bootstrap=False):
    whole=_summary(rows);parts=[_summary([row for row in rows if row['request_id']==rid]) for rid in request_ids]
    present=[row for row in parts if row['events']]
    fractions=[row['pooled_all_top6_cached_ready_fraction'] for row in present]
    low,high=_interval(fractions) if bootstrap else (None,None)
    whole.update(requests_total=len(request_ids),valid_requests=len(present),requests=len(present),
        request_equal_all_top6_cached_ready_fraction=statistics.mean(fractions) if fractions else None,
        request_equal_all_prefix_ready_fraction=statistics.mean(fractions) if fractions else None,
        all_top6_ready_low95=low,all_top6_ready_high95=high,
        bootstrap_repeats=BOOTSTRAP_REPEATS if bootstrap else 0,bootstrap_seed=SEED if bootstrap else None,
        request_equal_expert_ready_fraction=statistics.mean(row['expert_ready_fraction'] for row in present) if present else None,
        request_equal_prediction_absent_fraction=statistics.mean(row['prediction_absent_events']/row['events'] for row in present) if present else None,
        request_equal_unknown_event_fraction=statistics.mean(row['unknown_events']/row['events'] for row in present) if present else None,
        **{'request_equal_copy_'+name:statistics.mean(row['copy_'+name] for row in present) if present else None for name in COPY_STATUSES})
    return whole


def aggregate_observations(observations):
    require(observations and len({row['request_id'] for row in observations})==len(observations),
        'Need distinct complete diagnostic requests')
    events=[event for observation in observations for event in validate_observation(observation)]
    ids=[row['request_id'] for row in observations]
    summary=[];by_request=[];by_layer=[];by_request_layer=[];by_rank=[];copy_reasons=[]
    for cp in CHECKPOINTS:
        for segment in SEGMENTS:
            common=[row for row in events if row['checkpoint']==cp and _segment(row['step'],segment)]
            for layer in TARGETS:
                part=[row for row in common if row['layer']==layer]
                labels=dict(checkpoint=cp,segment=segment,layer=layer,is_nonresident=layer>DEPTH)
                by_layer.append(dict(**labels,**_request_equal(part,ids)))
                for rid in ids:
                    own=[row for row in part if row['request_id']==rid]
                    by_request_layer.append(dict(request_id=rid,**labels,**_summary(own)))
            for scope in SCOPES:
                part=[row for row in common if scope=='all_targets' or row['layer']>DEPTH]
                labels=dict(checkpoint=cp,scope=scope,segment=segment)
                summary.append(dict(**labels,**_request_equal(part,ids,bootstrap=True)))
                for rid in ids:
                    by_request.append(dict(request_id=rid,**labels,**_summary([row for row in part if row['request_id']==rid])))
                selected=[row for observation in observations for row in observation['predictions']
                    if row['checkpoint']==cp and _segment(row['step'],segment)
                    and (scope=='all_targets' or row['layer']>DEPTH)]
                for rank in range(1,K+1):
                    rows=[row for row in selected if row['rank']==rank];counts=Counter(row['status'] for row in rows)
                    by_rank.append(dict(**labels,rank=rank,intents=len(rows),**{name:counts[name] for name in STATUSES}))
                reasons=Counter((row['status'],row['reason']) for observation in observations for row in observation['copies']
                    if row['checkpoint']==cp and _segment(row['step'],segment)
                    and (scope=='all_targets' or row['layer']>DEPTH))
                copy_reasons.extend(dict(**labels,status=status,reason=reason,physical_copies=count)
                    for (status,reason),count in sorted(reasons.items()))
    return dict(summary=summary,by_request=by_request,by_layer=by_layer,by_request_layer=by_request_layer,
        by_rank=by_rank,copy_reasons=copy_reasons,events=events,
        physical_prefetch_copies=sum(row['actual_prefetch_copies'] for row in observations))


def _write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        # A valid run can issue zero physical prefetch copies.
        keys=list(rows[0]) if rows else ['checkpoint','scope','segment','status','reason','physical_copies']
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def entry_proof(raw,cfg):
    native_entry_proof(raw,cfg)
    proof=raw['native_entry_coverage'];path=Path(__file__).with_name('direct_top6_readiness_runtime.py')
    require(proof['readiness_CPU_checkpoint_kind_adapter'] is True
        and proof['readiness_kind_only_AST_reversion_verified'] is True
        and proof['readiness_kind_adapter_source_path']==str(path)
        and proof['readiness_kind_adapter_source_sha256']==cfg['sources'][str(path)]==sha_file(path),
        'Diagnostic-kind adapter must bind the actual new runtime while retaining original native coverage')


def report():
    from . import direct_top6_readiness_bench as experiment
    from .direct_top6_readiness_runtime import validate_saved
    from .prefetch_fused_grid_report import _setup
    from .prefetch_lossless_log import decode,SCHEMA
    inputs={};root=experiment.ROOT;cfg=old._configuration(root,inputs)
    audit=experiment.sealed_phase('audit',cfg)['result']
    require(audit['passed'] and audit['cuda_initialized'] is False and audit['tests']>0,'Released CPU protocol audit required')
    stage=experiment.sealed_phase('diagnose',cfg)['result']
    for phase in ('audit','diagnose'):
        for directory in ('receipts','phases'):
            path=root/directory/(phase+'.json');inputs[str(path)]=sha_file(path)
    fresh=old._read(cfg['pilot_manifest'],inputs);items=fresh['requests'];ids=fresh['request_ids']
    require(sha_file(cfg['pilot_manifest'])==cfg['pilot_manifest_sha256'] and ids==cfg['request_ids']
        and tuple(ids)==tuple(experiment.REQUEST_IDS) and ids==[item['id'] for item in items]
        and len(ids)==len(set(ids))==10,'All fixed ten diagnostic requests are required')
    method=dict(name='native',lead=DEPTH,k=K,candidate=True)
    require(stage['passed'] and stage['requests']==len(stage['outputs'])==13 and stage['formal_requests']==0
        and stage['rounds']==1 and stage['methods']==[method] and stage['request_ids']==ids
        and stage['resident_depth']==DEPTH and stage['slots']==418,'Only13 real requests, zero formal benchmarks, lead3/Top6/418 slots')
    truths={item['id']:old._truth(item,inputs) for item in items}
    refs={rid:experiment.prediction_reference(DEPTH,rid) for rid in ids}
    expected=[('smoke',rid,8) for rid in ids[:2]]+[('warmup',ids[0],8)]+[('diagnose',rid,64) for rid in ids]
    observations=[];files=[];checks=0;native_entries=0
    for item,(kind,rid,steps) in zip(stage['outputs'],expected):
        path=Path(item['path']);require(path.is_relative_to(root/'diagnose') and sha_file(path)==item['sha256'],'Committed raw path/SHA differs')
        packed=old._zipped(path,inputs);require(packed.get('schema')==SCHEMA,'Lossless diagnostic raw required')
        raw=decode(packed)
        require((item['kind'],item['id'],item['method'])==(kind,rid,'native')
            and (raw['grid_kind'],raw['id'],raw['method'])==(kind,rid,'native')
            and raw['grid_identity']==cfg['identity'] and raw['decode_steps']==steps
            and raw['performance_comparison'] is False and raw['profiling'] is None,
            'Diagnostic case identity changed or performance timing was substituted')
        entry_proof(raw,cfg);native_entries+=raw['native_entry_coverage']['actual_entries']
        checks+=validate_saved(raw,steps=steps,method=method,depth=DEPTH,reference=refs[rid],truth=truths[rid],audit=kind!='diagnose')
        observation=readiness_for_case(raw,kind)
        if kind=='diagnose':observations.append(observation)
        files.append(dict(path=str(path),kind=kind,id=rid,steps=steps,sha256=sha_file(path)))
    require(checks==16600 and len(observations)==10 and native_entries==17264,
        'All13 requests/16600 original Direct references/17264 native entries required')
    result=aggregate_observations(observations)
    for row in result['summary']:
        layers=25 if row['scope']=='all_targets' else 23
        tokens={'all':64,'decode0':1,'decode1plus':63}[row['segment']]
        require(row['events']==10*layers*tokens and row['valid_requests']==10,'Readiness denominator differs from fixed10 full64D')
    resources=_setup(root,'diagnose',DEPTH,inputs)
    experiment.budget(1<<20);destination=root/'report';destination.mkdir(parents=True,exist_ok=True)
    for name in ('summary','by_request','by_layer','by_request_layer','by_rank','copy_reasons'):
        _write(destination/(name+'.csv'),result[name])
    primary=next(row for row in result['summary'] if row['checkpoint']==PRIMARY and row['scope']=='nonresident_targets' and row['segment']=='all')
    payload=dict(passed=True,identity=cfg['identity'],at=now(),diagnostic_only=True,performance_benchmark=False,
        requests=10,decode_steps=640,smoke_requests=2,warmup_requests=1,actual_reference_checks=checks,
        actual_native_entry_requests=13,actual_native_entries=native_entries,native_entry_timing_collected=False,
        resident_depth=DEPTH,expert_slots=418,k=K,primary_checkpoint=PRIMARY,observations=result['summary'],
        actual_physical_prefetch_copies=result['physical_prefetch_copies'],
        classification_filtered_by_native_Top6=False,unknown_and_nopred_retained_in_denominator=True,
        aggregation='Mean within request, then equal requests;2000 whole-request bootstrap resamples,seed17. Token pairs are not independent samples.',
        checkpoint_semantics={CHECKPOINTS[0]:'CPU Gate pre-hook cutoff, not GPU Gate completion',
            PRIMARY:'Native CPU Top6 IDs available, batch protected, before first demand acquire'},
        resources=resources,files=files,inputs=inputs,CPU_protocol_tests=audit['tests'])
    atomic_json(destination/'summary.json',payload)
    lines=['DeepSeek 最新版：提前三层、Top6就绪诊断','',
        '固定10题各64次真实decode；2次8步smoke和1次8步预热不进入比例。无正式性能计时。',
        '目标物理层2–26；非驻留目标层4–26为主要观察范围。前3层常驻，不能用其必然就绪掩盖后层搬运。',
        '全部Top6就绪要求6个预测专家均为cached_ready，包含原本已缓存的专家；不按是否被真实Top6选中过滤。',
        '缺预测与未知始终保留在目标事件分母，分别单列。比例先请求内平均，再对请求等权。','',
        '检查点 | 范围 | decode区间 | 全Top6就绪/事件 | 请求等权比例[95%区间] | 缺预测 | 含未知事件 | 物理复制 ready/incomplete/lost/unknown']
    for row in result['summary']:
        lines.append('%s | %s | %s | %d/%d | %.4f%% [%.4f%%, %.4f%%] | %d | %d | %d/%d/%d/%d'%(
            row['checkpoint'],row['scope'],row['segment'],row['all_top6_cached_ready'],row['events'],
            100*row['request_equal_all_top6_cached_ready_fraction'],100*row['all_top6_ready_low95'],100*row['all_top6_ready_high95'],
            row['prediction_absent_events'],row['unknown_events'],*(row['copy_'+name] for name in COPY_STATUSES)))
    lines+=['','gate_pre_cpu_cutoff是CPU Gate前钩子，不是GPU Gate完成；另一检查点在原生ID可供CPU调度之后、首次按需获取之前。',
        '顺序Event.query快照具有开始/结束区间；不额外等待复制完成，不将其伪装成单一GPU时间戳。',
        '物理预取复制每个检查点只计一次；复用同一在途复制不重复计数。两个检查点观察同一批复制，不能相加当搬运总次数。',
        'ready=完成且原有效世代仍在槽中；incomplete=尚未完成或检查点后才提交；lost=完成但原副本失去驻留；unknown=查询失败或发布竞态等无法判定。',
        '专家当前已就绪与某次原物理副本已丢失可同时发生，不能混为同一口径。',
        '本轮探针会扰动时序，就绪率不能等同于预测准确率或推理加速；本报告不替换任何已封存性能结论。']
    (destination/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    outputs={str(path):sha_file(path) for path in destination.iterdir() if path.is_file()}
    atomic_json(root/'verification.json',dict(passed=True,identity=cfg['identity'],actual_reference_checks=checks,
        diagnostic_requests=10,summary=result['summary'],inputs=inputs,outputs=outputs,resources=experiment.budget()))
    return dict(passed=True,summary_sha256=sha_file(destination/'summary.json'),
        verification_sha256=sha_file(root/'verification.json'),actual_reference_checks=checks,primary=primary,
        diagnostic_only=True,performance_benchmark=False)
