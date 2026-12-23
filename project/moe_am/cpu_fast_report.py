"""Read-only measurement audit and paired report for CPU execution variants."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import random
import statistics

from .common import atomic_json,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_cpu_fast_v1')
HISTORY=Path('/opt/moe/data/results/deepseek_cpu_background_v1/report/summary.json')
MODES=('demand','background')
MEAN_KEYS=('request_ms','text_ready_ms','tail_drain_ms','prefill_ms','decode_ms','decode_steps',
           'decode_ms_token','cpu_rss_bytes','cpu_pss_bytes','gpu_allocated_bytes','gpu_reserved_bytes',
           'pinned_expert_payload_bytes','pinned_input_payload_bytes','gpu_input_payload_bytes',
           'decode_h2d_count','decode_demand_copies','decode_prefetch_copies','decode_h2d_bytes',
           'prefill_h2d_count','prefill_h2d_bytes','total_h2d_count','total_h2d_bytes',
           'decode_h2d_stream_ms','decode_acquire_wall_ms','decode_acquire_ms_token')
PEAK_KEYS=('sampled_gpu_peak_bytes','gpu_peak_allocated_bytes','gpu_peak_reserved_bytes')


def paired_ci(values):
    if len(values)!=5 or not all(math.isfinite(v) for v in values):
        raise ValueError('Five finite request-paired values required')
    rng=random.Random(17)
    draws=sorted(statistics.mean(rng.choice(values) for _ in values) for _ in range(2000))
    return [draws[49],draws[1949]]


def _percentile(values,fraction):
    if not values:return None
    values=sorted(values)
    return values[round(fraction*(len(values)-1))]


def _finite(row,keys):
    for key in keys:
        value=row[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('Non-finite or negative measured '+key)


def _expected_ids():
    from .gamma_async_report import REQUEST_IDS
    if len(REQUEST_IDS)!=5 or len(set(REQUEST_IDS))!=5:
        raise ValueError('Frozen five timing request IDs required')
    return tuple(sorted(REQUEST_IDS))


def _load_trial(marker,setup,identity,mode,rnd):
    proof=read_json(marker);path=marker.parent/'trial.json';events=marker.parent/'events.json.gz'
    if (proof.get('passed') is not True or proof.get('identity')!=identity
            or sha_file(path)!=proof.get('trial_sha256') or sha_file(events)!=proof.get('events_sha256')):
        raise ValueError('Timing trial identity or output SHA differs: '+str(marker))
    row=read_json(path)
    if row.get('mode')!=mode or row.get('request_id')!=proof.get('id'):
        raise ValueError('Timing trial coordinates differ')
    row=dict(row,round=rnd)
    with gzip.open(events,'rt') as stream:detail=json.load(stream)
    predictions=detail['prediction_events'];gates=detail['gate_events'];transfers=detail['transfers']
    if type(row['decode_steps']) is not int or row['decode_steps']<1:
        raise ValueError('A measured request must contain real decode')
    expected=row['decode_steps']*25 if mode!='demand' else 0
    if len(predictions)!=expected or len(gates)!=expected:
        raise ValueError('Prediction event coverage differs')
    for key in ('generated_token_ids','stop_reason','native_expert_sha256'):
        if not row.get(key):raise ValueError('Missing native result '+key)
    if len(row['generated_token_ids'])!=row['decode_steps']+1:
        raise ValueError('Generated/decode count differs')
    samples={}
    for name,left in (('id_ready_ms','enqueued_ns'),('worker_ms','worker_started_ns')):
        values=[(event['cpu_result_ready_ns']-event[left])/1e6 for event in predictions]
        if any(not math.isfinite(value) or value<0 for value in values):
            raise ValueError('Invalid CPU-ready timing interval')
        samples[name]=values
    samples['queue_ms']=[event['queue_wait_ns']/1e6 for event in predictions]
    row['late_fraction']=sum(bool(event['deadline_passed']) for event in gates)/len(gates) if gates else None
    allocation=setup['allocation'];slots=allocation['gpu_slot_count'];payload=allocation['gpu_slot_payload_bytes']
    if slots!=256 or payload!=4_429_185_024 or payload%slots:
        raise ValueError('Fixed256-slot expert payload changed')
    expert_bytes=payload//slots
    if any(t['kind'] not in ('demand','prefetch') or t['phase'] not in ('decode','prefill') for t in transfers):
        raise ValueError('Unknown transfer classification')
    decode=[t for t in transfers if t['phase']=='decode'];prefill=[t for t in transfers if t['phase']=='prefill']
    row.update(decode_ms_token=row['decode_ms']/row['decode_steps'],
        decode_h2d_count=len(decode),decode_demand_copies=sum(t['kind']=='demand' for t in decode),
        decode_prefetch_copies=sum(t['kind']=='prefetch' for t in decode),
        decode_h2d_bytes=len(decode)*expert_bytes,prefill_h2d_count=len(prefill),
        prefill_h2d_bytes=len(prefill)*expert_bytes,total_h2d_count=len(transfers),
        total_h2d_bytes=len(transfers)*expert_bytes,
        decode_h2d_stream_ms=sum(t['gpu_stream_ms'] for t in decode),
        decode_acquire_wall_ms=sum(t['acquire_wall_ns'] for t in detail['demand_events'] if t['phase']=='decode')/1e6,
        pinned_expert_payload_bytes=setup['pinned_expert_bytes'],
        pinned_input_payload_bytes=setup['pinned_snapshot_bytes'],gpu_input_payload_bytes=setup['gpu_snapshot_bytes'])
    row['decode_acquire_ms_token']=row['decode_acquire_wall_ms']/row['decode_steps']
    _finite(row,(*MEAN_KEYS,*PEAK_KEYS))
    if row['sampled_gpu_peak_bytes']>=13_000_000_000:
        raise ValueError('Measured GPU sampling target exceeded')
    return row,samples,{'trial':str(path),'trial_sha256':proof['trial_sha256'],
                        'events':str(events),'events_sha256':proof['events_sha256']}


def collect(root,variant):
    """Require six sealed groups before publishing a comparison."""
    root=Path(root);expected_ids=_expected_ids();missing=[];verified=[];trials=[];samples=[]
    config_path=root/'run_config.json'
    if not config_path.exists():return {'complete':False,'missing':['run_config.json'],'trials':[]}
    config=read_json(config_path)
    for mode in MODES:
        for rnd in range(3):
            base=root/variant/'timing'/mode/str(rnd);seal=base/'release_complete.json'
            if not seal.exists():missing.append(str(seal.relative_to(root)));continue
            identity=digest({'identity':config['identity'],'stage':'timing','variant':variant,'mode':mode,'round':rnd})
            release=read_json(seal);group_path=base/'complete.json';group=read_json(group_path)
            if (release.get('passed') is not True or release.get('identity')!=identity
                    or release.get('report_sha256')!=sha_file(group_path)
                    or group.get('passed') is not True or group.get('identity')!=identity
                    or group.get('resources_closed') is not True or group.get('stage')!='timing'
                    or group.get('mode')!=mode or group.get('round')!=rnd or group.get('requests')!=5):
                raise ValueError('Timing completion or resource release differs: '+str(base))
            attempt=Path(release['attempt']);outer=read_json(attempt/'complete.json');released=read_json(attempt/'release.json')
            if (outer.get('passed') is not True or outer.get('exit_code')!=0
                    or released.get('released') is not True or released.get('gpu_release',{}).get('verified') is not True
                    or outer.get('container_id')!=released.get('container_id')):
                raise ValueError('Actual container exit or owned GPU release differs')
            setup=read_json(base/'setup.json')
            markers=sorted(base.glob('*/complete.json'))
            if len(markers)!=5:raise ValueError('Sealed group must contain exactly five trials')
            group_ids=[]
            for marker in markers:
                row,sample,receipt=_load_trial(marker,setup,identity,mode,rnd)
                trials.append(row);samples.append({'mode':mode,**sample});verified.append(receipt)
                group_ids.append(row['request_id'])
            if tuple(sorted(group_ids))!=expected_ids:raise ValueError('Frozen request set differs')
    if missing:return {'complete':False,'missing':missing,'sealed_trial_count':len(trials),'trials':[]}
    if len(trials)!=30:raise ValueError('Thirty formal trials required')
    for rid in expected_ids:
        part=[r for r in trials if r['request_id']==rid]
        for key in ('generated_token_ids','stop_reason','native_expert_sha256'):
            if any(row[key]!=part[0][key] for row in part[1:]):
                raise ValueError('Methods or repetitions changed native '+key)
    return {'complete':True,'trials':trials,'samples':samples,'verified':verified,
            'config_sha256':sha_file(config_path),'request_ids':expected_ids}


def aggregate(data):
    by_request=[];groups=[]
    for mode in MODES:
        for rid in data['request_ids']:
            part=[t for t in data['trials'] if t['mode']==mode and t['request_id']==rid]
            if len(part)!=3:raise ValueError('Three repetitions per request required')
            row={'mode':mode,'request_id':rid,**{k:statistics.mean(t[k] for t in part) for k in MEAN_KEYS},
                 **{k:max(t[k] for t in part) for k in PEAK_KEYS},
                 'late_fraction':statistics.mean(t['late_fraction'] for t in part) if mode!='demand' else None}
            by_request.append(row)
        rows=[r for r in by_request if r['mode']==mode]
        row={'mode':mode,**{k:statistics.mean(r[k] for r in rows) for k in MEAN_KEYS},
             **{k:max(r[k] for r in rows) for k in PEAK_KEYS},
             'late_fraction':statistics.mean(r['late_fraction'] for r in rows) if mode!='demand' else None}
        for metric in ('id_ready_ms','worker_ms','queue_ms'):
            values=[v for sample in data['samples'] if sample['mode']==mode for v in sample[metric]]
            row[metric+'_mean']=statistics.mean(values) if values else None
            for name,fraction in (('p50',.5),('p95',.95)):
                row[metric+'_'+name]=_percentile(values,fraction)
        groups.append(row)
    left={r['request_id']:r for r in by_request if r['mode']=='background'}
    right={r['request_id']:r for r in by_request if r['mode']=='demand'}
    paired={}
    for metric in ('request_ms','decode_ms_token','prefill_ms','text_ready_ms','tail_drain_ms',
                   'decode_h2d_count','decode_acquire_ms_token'):
        values=[left[rid][metric]-right[rid][metric] for rid in data['request_ids']]
        paired[metric]={'mean':statistics.mean(values),'95ci':paired_ci(values)}
    return by_request,groups,paired


def _history():
    if not HISTORY.exists():return {'available':False,'path':str(HISTORY),'scope':'Historical context only; not paired to this run'}
    data=read_json(HISTORY)
    if not data.get('passed') or data.get('trials')!=45:
        raise ValueError('Historical published45-trial report is invalid')
    return {'available':True,'path':str(HISTORY),'sha256':sha_file(HISTORY),
            'scope':'Historical context only; optimized same-variantLRU is the primary comparison',
            'groups':[{k:r[k] for k in ('mode','request_ms','decode_ms_token')} for r in data['groups']]}


def report(variant='cache',root=ROOT):
    if variant not in ('runner','cache'):raise ValueError('Unknown optimization variant')
    root=Path(root);data=collect(root,variant)
    from .cpu_fast_pipeline import space
    space(2<<20);out=root/'report';out.mkdir(parents=True,exist_ok=True)
    result={'passed':False,'complete':False,'variant':variant,'at':now(),'source_sha256':sha_file(__file__)}
    if not data['complete']:
        result.update(status='incomplete',missing=data['missing'],sealed_trial_count=data.get('sealed_trial_count',0))
        text='# CPU执行开销优化：'+variant+'\n\n正式配对测量尚未完整，未发布性能结论。\n'
        fields=['mode','request_ms','decode_ms_token']
        with (out/(variant+'.csv')).open('w',newline='') as stream:csv.DictWriter(stream,fieldnames=fields).writeheader()
    else:
        by_request,groups,paired=aggregate(data)
        delta=paired['request_ms'];baseline=next(g for g in groups if g['mode']=='demand')['request_ms']
        result.update(passed=True,complete=True,status='measured',trials=30,requests=5,rounds=3,
            groups=groups,by_request=by_request,background_minus_lru=paired,
            native_generation_and_routing_equal=True,config_sha256=data['config_sha256'],verified=data['verified'],
            historical_context=_history(),request_delta_percent=100*delta['mean']/baseline,
            faster_than_lru_with_ci=delta['95ci'][1]<0)
        with (out/(variant+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(groups[0]));writer.writeheader();writer.writerows(groups)
        with (out/(variant+'_by_request.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(by_request[0]));writer.writeheader();writer.writerows(by_request)
        lines=['# CPU执行开销优化：'+variant,'',
            '同一优化版本的LRU与后台预取配对比较；固定5请求，每请求各3轮。原生路由、生成Token和停止原因一致。','',
            '| 方法 | 完整请求ms | decode ms/Token | prefill ms | 尾排空ms | ID mean/P95 ms |',
            '|---|---:|---:|---:|---:|---:|']
        for row in groups:
            pred='未运行' if row['id_ready_ms_mean'] is None else f"{row['id_ready_ms_mean']:.3f}/{row['id_ready_ms_p95']:.3f}"
            lines.append(f"| {row['mode']} | {row['request_ms']:.2f} | {row['decode_ms_token']:.3f} | {row['prefill_ms']:.2f} | {row['tail_drain_ms']:.3f} | {pred} |")
        lines.extend(['',f"后台预取−同版本LRU：{delta['mean']:.2f} ms（{result['request_delta_percent']:+.2f}%），2000次请求配对bootstrap95%区间[{delta['95ci'][0]:.2f}, {delta['95ci'][1]:.2f}] ms。",
            '区间上界低于0，支持本轮更快。' if result['faster_than_lru_with_ci'] else '尚未证明后台预取比同版本LRU更快。','',
            'CSV包含物理H2D次数／字节、需求获取累计墙钟、CPU RSS/PSS、pinned输入与专家payload、GPU allocated/reserved及采样峰值。',
            '需求等待和H2D区间可能重叠，不相加作为端到端开销。预测事件分位数描述实测事件分布，主请求统计先平均三轮再请求等权。',
            '历史45次结果仅供背景参照，不与本轮混合或作为配对基线。13GB为采样目标。'])
        text='\n'.join(lines)+'\n'
    (out/(variant+'.md')).write_text(text)
    atomic_json(out/(variant+'.json'),result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=('runner','cache'),default='cache')
    args=parser.parse_args();value=report(args.variant)
    print(json.dumps({k:v for k,v in value.items() if k not in ('verified','by_request')},ensure_ascii=False))
