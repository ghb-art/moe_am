"""Summarize the completed one-thread background-prefetch request comparison."""
import csv
import gzip
import json
import random
import statistics
from pathlib import Path

from .common import atomic_json,digest,now,read_json,sha_file
from .cpu_background_accuracy import ROOT,space

PROFILE_EXECUTION=Path('/opt/moe/data/execution/deepseek_cpu_background_v1')


def ci(values):
    if len(values)!=5:raise ValueError('Five paired requests required')
    rng=random.Random(17)
    draws=sorted(statistics.mean(rng.choice(values) for _ in values) for _ in range(2000))
    return [draws[49],draws[1949]]


def profile_evidence(allow_missing_profile=False):
    profile_root=ROOT/'profile/background/0'
    seal=profile_root/'release_complete.json'
    if not seal.exists():
        if not allow_missing_profile:
            raise ValueError('Independent profile or GPU release incomplete')
        attempts=sorted((PROFILE_EXECUTION/'guard/attempts').glob('cpu-background-profile-recovery_*'),
                        key=lambda path:path.stat().st_mtime)
        failure={'reason':'No accepted independent profile; no profiler device/thread/overlap proof is claimed'}
        if attempts:
            attempt=attempts[-1];completed=attempt/'complete.json';release=attempt/'release.json'
            if completed.exists():
                data=read_json(completed)
                failure.update(attempt=str(attempt),exit_code=data.get('exit_code'),
                    attempt_complete_sha256=sha_file(completed))
            if release.exists():
                data=read_json(release)
                failure.update(released=data.get('released'),
                    gpu_release_verified=data.get('gpu_release',{}).get('verified'),
                    release_sha256=sha_file(release))
        return {'measured':False,'profile_sha256':None,'failure':failure,
                'h2d_audit':{'status':'not_measured_profile_unavailable','prefetch_copies':None,
                    'demand_submission_threads':None,'prefetch_submission_threads':None}}
    if not read_json(seal).get('passed'):
        raise ValueError('Independent profile or GPU release incomplete')
    profiles=list(profile_root.glob('*/profile.json'))
    if len(profiles)!=1:raise ValueError('One short profile required')
    profile=read_json(profiles[0])
    if not profile.get('cpu_math_device_check_passed'):raise ValueError('CPU arithmetic device check failed')
    profile_marker=read_json(profiles[0].parent/'complete.json')
    profile_events=profiles[0].parent/'events.json.gz'
    if sha_file(profile_events)!=profile_marker['events_sha256']:
        raise ValueError('Profile event output hash differs')
    with gzip.open(profile_events,'rt') as stream:profile_detail=json.load(stream)
    profile_prefetch=[r for r in profile_detail['transfers'] if r['kind']=='prefetch']
    demand_threads={r.get('submission_thread') for r in profile_detail['transfers'] if r['kind']=='demand'}
    prefetch_threads={r.get('submission_thread') for r in profile_prefetch}
    h2d_status='not_measured_no_prefetch'
    if profile_prefetch:
        if None in demand_threads or None in prefetch_threads or not demand_threads:
            h2d_status='not_measured_missing_thread_ids'
        elif demand_threads & prefetch_threads:
            raise ValueError('Profile observed speculative H2D on the model thread')
        else:h2d_status='verified_background_submission'
    h2d_audit={'status':h2d_status,'prefetch_copies':len(profile_prefetch),
               'demand_submission_threads':sorted(t for t in demand_threads if t is not None),
               'prefetch_submission_threads':sorted(t for t in prefetch_threads if t is not None)}
    return {'measured':True,'profile_sha256':sha_file(profiles[0]),'failure':None,'h2d_audit':h2d_audit}


def verify_native_results(trials):
    from .gamma_async_report import REQUEST_IDS
    if len(trials)!=45 or set(r['request_id'] for r in trials)!=set(REQUEST_IDS):
        raise ValueError('Expected45 trials of the frozen five timing requests')
    for rid in REQUEST_IDS:
        rows=[r for r in trials if r['request_id']==rid]
        if any(sum(r['mode']==mode for r in rows)!=3 for mode in ('demand','owner','background')):
            raise ValueError('Incomplete repeated native request')
        for key in ('generated_token_ids','stop_reason','native_expert_sha256'):
            if not rows[0].get(key) or any(row[key]!=rows[0][key] for row in rows[1:]):
                raise ValueError('Native result differs across methods or repetitions: '+key)


def report(allow_missing_profile=False):
    evidence=profile_evidence(allow_missing_profile)
    h2d_audit=evidence['h2d_audit']
    accuracy_path=ROOT/'accuracy/summary.json';accuracy=read_json(accuracy_path)
    if (not accuracy.get('passed') or accuracy.get('requests')!=50 or accuracy.get('events')!=80000
            or accuracy.get('mismatch_events')!=0):raise ValueError('Incomplete strict CPU accuracy')
    measured=accuracy['results']['request_equal_layer_equal']
    quality={'scope':'50-request offline CPU replay; main excludes first decode',
             'requests':50,'events':accuracy['main_events'],
             'recall_at_6':measured['a_recall'],'exact_set_hit':measured['a_exact'],
             'accuracy_sha256':sha_file(accuracy_path)}
    trials=[]
    configuration=read_json(ROOT/'run_config.json')
    for mode in ('demand','owner','background'):
        for rnd in range(3):
            base=ROOT/'timing'/mode/str(rnd)
            identity=digest({'run':configuration['identity'],'stage':'timing','mode':mode,'round':rnd})
            seal=read_json(base/'release_complete.json');group=read_json(base/'complete.json')
            if (seal.get('passed') is not True or seal.get('identity')!=identity
                    or seal.get('report_sha256')!=sha_file(base/'complete.json')
                    or group.get('passed') is not True or group.get('resources_closed') is not True
                    or group.get('identity')!=identity or group.get('requests')!=5):
                raise ValueError('Incomplete timing group')
            setup=read_json(base/'setup.json')
            markers=sorted(base.glob('*/complete.json'))
            if len(markers)!=5:raise ValueError('A complete timing group must contain five requests')
            for marker in markers:
                proof=read_json(marker);path=marker.parent/'trial.json';events=marker.parent/'events.json.gz'
                if (proof.get('passed') is not True or proof.get('identity')!=identity
                        or sha_file(path)!=proof['trial_sha256'] or sha_file(events)!=proof['events_sha256']):
                    raise ValueError('Timing output hash differs')
                row=read_json(path);row['round']=rnd
                if row['mode']!=mode or row['request_id']!=proof['id']:
                    raise ValueError('Timing request coordinates differ')
                with gzip.open(events,'rt') as stream:detail=json.load(stream)
                predictions=detail['prediction_events'];gates=detail['gate_events']
                row['id_ready_ms']=[(e['cpu_result_ready_ns']-e['enqueued_ns'])/1e6 for e in predictions]
                row['worker_ms']=[(e['cpu_result_ready_ns']-e['worker_started_ns'])/1e6 for e in predictions]
                row['queue_ms']=[e['queue_wait_ns']/1e6 for e in predictions]
                row['late_fraction']=sum(e['deadline_passed'] for e in gates)/len(gates) if gates else None
                row['decode_h2d_count']=sum(e['phase']=='decode' for e in detail['transfers'])
                row['decode_demand_copies']=sum(e['phase']=='decode' and e['kind']=='demand' for e in detail['transfers'])
                row['decode_prefetch_copies']=sum(e['phase']=='decode' and e['kind']=='prefetch' for e in detail['transfers'])
                row['decode_h2d_stream_ms']=sum(e['gpu_stream_ms'] for e in detail['transfers'] if e['phase']=='decode')
                row['decode_acquire_wall_ms']=sum(e['acquire_wall_ns'] for e in detail['demand_events'] if e['phase']=='decode')/1e6
                row['pinned_expert_payload_bytes']=setup['pinned_expert_bytes']
                row['pinned_input_payload_bytes']=setup['pinned_snapshot_bytes']
                row['gpu_input_payload_bytes']=setup['gpu_snapshot_bytes']
                trials.append(row)
    verify_native_results(trials)
    by_request=[]
    keys=('request_ms','text_ready_ms','tail_drain_ms','prefill_ms','cpu_rss_bytes','cpu_pss_bytes',
          'gpu_allocated_bytes','gpu_reserved_bytes','decode_h2d_count','decode_demand_copies',
          'decode_prefetch_copies','decode_h2d_stream_ms','decode_acquire_wall_ms',
          'pinned_expert_payload_bytes','pinned_input_payload_bytes','gpu_input_payload_bytes')
    for mode in ('demand','owner','background'):
        for rid in sorted({t['request_id'] for t in trials}):
            part=[t for t in trials if t['mode']==mode and t['request_id']==rid]
            if len(part)!=3:raise ValueError('Incomplete repeated request')
            row={'mode':mode,'request_id':rid,**{k:statistics.mean(t[k] for t in part) for k in keys}}
            row['decode_ms_token']=statistics.mean(t['decode_ms']/t['decode_steps'] for t in part)
            row['sampled_gpu_peak_bytes']=max(t['sampled_gpu_peak_bytes'] for t in part)
            row['gpu_peak_allocated_bytes']=max(t['gpu_peak_allocated_bytes'] for t in part)
            row['gpu_peak_reserved_bytes']=max(t['gpu_peak_reserved_bytes'] for t in part)
            row['late_fraction']=statistics.mean(t['late_fraction'] for t in part) if mode!='demand' else None
            by_request.append(row)
    groups=[]
    for mode in ('demand','owner','background'):
        rows=[r for r in by_request if r['mode']==mode];part=[t for t in trials if t['mode']==mode]
        row={'mode':mode,**{k:statistics.mean(r[k] for r in rows) for k in (*keys,'decode_ms_token')}}
        row['sampled_gpu_peak_bytes']=max(r['sampled_gpu_peak_bytes'] for r in rows)
        row['gpu_peak_allocated_bytes']=max(r['gpu_peak_allocated_bytes'] for r in rows)
        row['gpu_peak_reserved_bytes']=max(r['gpu_peak_reserved_bytes'] for r in rows)
        row['late_fraction']=statistics.mean(r['late_fraction'] for r in rows) if mode!='demand' else None
        row['offline_recall_at_6']=quality['recall_at_6'] if mode!='demand' else None
        row['offline_exact_set_hit']=quality['exact_set_hit'] if mode!='demand' else None
        for metric in ('id_ready_ms','worker_ms','queue_ms'):
            values=sorted(v for t in part for v in t[metric])
            row[metric+'_mean']=statistics.mean(values) if values else None
            row[metric+'_p50']=values[round(.5*(len(values)-1))] if values else None
            row[metric+'_p95']=values[round(.95*(len(values)-1))] if values else None
        groups.append(row)
    paired={}
    for a,b in (('background','owner'),('owner','demand'),('background','demand')):
        left={r['request_id']:r for r in by_request if r['mode']==a}
        right={r['request_id']:r for r in by_request if r['mode']==b}
        paired[a+'_minus_'+b]={}
        for metric in ('request_ms','decode_ms_token','text_ready_ms','tail_drain_ms'):
            values=[left[r][metric]-right[r][metric] for r in sorted(left)]
            paired[a+'_minus_'+b][metric]={'mean':statistics.mean(values),'95ci':ci(values)}
    space(4<<20);out=ROOT/'report';out.mkdir(parents=True,exist_ok=True)
    for name,rows in (('by_request.csv',by_request),('summary.csv',groups)):
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# CPU后台预测与预取','',
           '本轮三组均在独立worker中固定Torch/BLAS单线程，四CPU配额；原四线程数据仅作历史参考。',
           '真实生成与原生路由逐请求一致，固定五请求、每组三轮；请求包含输入准备、prefill、decode和尾排空。','',
           '| 方法 | 请求 ms | decode ms/Token | 尾排空 ms | CPU RSS GiB | GPU采样峰值 GB |',
           '|---|---:|---:|---:|---:|---:|']
    for r in groups:
        lines.append(f"| {r['mode']} | {r['request_ms']:.2f} | {r['decode_ms_token']:.3f} | {r['tail_drain_ms']:.3f} | {r['cpu_rss_bytes']/(1<<30):.2f} | {r['sampled_gpu_peak_bytes']/1e9:.3f} |")
    delta=paired['background_minus_owner']['request_ms']
    lines.extend(['',f"50条CPU离线主集 Recall@6 {quality['recall_at_6']*100:.4f}%，完整集合命中率 {quality['exact_set_hit']*100:.4f}%（78,750事件）；两种CPU执行方式的严格预测一致性验证通过。",
        '', '| 方法 | 提交至CPU ID mean/P50/P95 ms | worker开始至ID mean ms | 晚交付比例 |',
        '|---|---:|---:|---:|'])
    for r in groups:
        if r['mode']=='demand':continue
        lines.append(f"| {r['mode']} | {r['id_ready_ms_mean']:.3f}/{r['id_ready_ms_p50']:.3f}/{r['id_ready_ms_p95']:.3f} | {r['worker_ms_mean']:.3f} | {r['late_fraction']*100:.3f}% |")
    lines.extend(['',f"后台版本相对主线程接收版本：完整请求差值 {delta['mean']:.2f} ms，95%请求配对区间 {delta['95ci']}。",
        '预测结果提交至CPU ID的时延包含输入D2H和排队；分项与模型可能重叠，不直接相加作为请求开销。',
        'worker开始至ID包含D2H等待、包装与计算，未记录线程CPU忙算时钟；在线提交/维护未单独导出，其成本包含在真实请求和decode墙钟中。',
        '晚交付比例沿用各组协调器的deadline_passed记录；事件分位数为该组已测事件的分布描述。',
        'CSV同时报告GPU allocated/reserved稳态与峰值、CPU RSS/PSS、pinned专家/输入payload及物理copy次数；pinned payload不等于主机allocator总占用或峰值。',
        '全部数学线程数在进程启动时固定，未在请求或方法间动态切换。',
        '13 GB是保守分配器加设备采样目标，不是瞬时硬上限。'])
    if evidence['measured']:
        lines.extend(['', '独立8步profile已核对预测数学运算仅接收CPU输入、模型线程不执行预测；GPU kernel重叠率未定量汇总。',
            f"Profile实际预取{h2d_audit['prefetch_copies']}笔，H2D提交线程核对状态：{h2d_audit['status']}；未观测到预取时不据此宣称后台提交已验证。"])
    else:
        failure=evidence['failure'];exit_code=failure.get('exit_code')
        lines.extend(['', '独立profiler未完成，GPU算子／提交线程及重叠证据未测；此报告仅发布已完成的45次真实请求测量。',
            f"最近一次profiler恢复worker退出码：{exit_code if exit_code is not None else '未记录'}；没有生成有效profile收据。",
            '该退出码本身不能证明新的具体故障原因。80,000事件CPU离线回放的一致性证据单独保留，不能替代真实profiler验收。'])
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    result={'passed':True,'trials':45,'requests':5,'rounds':3,'threads':1,'groups':groups,'paired':paired,
            'offline_accuracy':quality,'profile_h2d_submission':h2d_audit,
            'independent_profile_measured':evidence['measured'],'profile_failure':evidence['failure'],
            'status':'complete' if evidence['measured'] else 'timing_complete_profile_unmeasured',
            'native_generation_and_routing_equal':True,
            'profile_sha256':evidence['profile_sha256'],'source_sha256':sha_file(__file__),'at':now()}
    atomic_json(out/'summary.json',result);return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--allow-missing-profile',action='store_true')
    args=parser.parse_args();print(json.dumps(report(args.allow_missing_profile),ensure_ascii=False))
