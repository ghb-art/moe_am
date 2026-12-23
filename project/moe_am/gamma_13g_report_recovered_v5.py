"""CPU-only, receipt-verified report for the sampled-target 13G experiment."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import statistics
import uuid
from collections import defaultdict

from .common import atomic_json, check_lease, now, read_json, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_gamma_13g_micro_v3')
V2=Path('/opt/moe/data/results/deepseek_gamma_13g_system_v2')
PRIOR=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
METHODS=('Pure','A-S','B-S','B-A','B-C')


def verify_memory_trials(trials):
    if len(trials)!=75:raise ValueError('Expected all 75 same-worker request trials')
    for t in trials:
        mem=t.get('sampled_memory') or {};cache=t.get('cache') or {}
        if (type(mem.get('device_samples')) is not int or mem['device_samples']<1
                or type(mem.get('process_samples')) is not int or mem['process_samples']<1
                or type(mem.get('max_device_used_bytes')) is not int
                or not 0<=mem['max_device_used_bytes']+(1<<20)<=13_000_000_000
                or type(mem.get('max_compute_process_sum_bytes')) is not int
                or not 0<=mem['max_compute_process_sum_bytes']<=13_000_000_000
                or cache.get('slots')!=256 or cache.get('cold_at_prefill') is not True
                or cache.get('policy')!='demand_only_lru'):
            raise ValueError('Per-request sampled memory or cold LRU evidence differs')
        stats=cache.get('stats') or {}
        if stats.get('prefetch_started')!=0 or stats.get('prefetch_skipped')!=0:
            raise ValueError('Unexpected predicted expert prefetch')
    return True


def verify_dispatch_audits(trials):
    for t in trials:
        audit=t.get('dispatch_audit') or {};count=audit.get('model_forwards_checked')
        if type(count) is not int or count!=t.get('decode_forwards',-1)+1:
            raise ValueError('Dispatch audit must cover prefill and every real decode forward')
        for key in ('before_ns','after_ns'):
            values=audit.get(key)
            if (not isinstance(values,list) or len(values)!=count
                    or any(type(x) is not int or x<0 for x in values)):
                raise ValueError('Dispatch audit timing coverage differs: '+key)
    return True


def verify_micro(summary,identity):
    expected={(rid,step,layer) for rid,step in (('gsm8k:test:642',54),('gsm8k:test:642',48),
                                               ('gsm8k:test:426',54)) for layer in (23,2,14,26)}
    rows=summary.get('summaries') or []
    methods={'full_eager','gamma_eager','full_graph','gamma_graph'}
    found={(x.get('request_id'),x.get('decode_step'),x.get('target_layer'),x.get('method')) for x in rows}
    if (summary.get('passed') is not True or summary.get('identity')!=identity
            or summary.get('rounds_per_coordinate_method')!=1000
            or summary.get('warmups_per_coordinate_method')!=25 or summary.get('seed')!=17
            or len(rows)!=48 or found!={(rid,step,layer,m) for rid,step,layer in expected for m in methods}
            or any((x.get('gpu_us') or {}).get('count')!=1000
                   or (x.get('cpu_submit_to_ready_us') or {}).get('count')!=1000 for x in rows)):
        raise ValueError('Microbenchmark 12-state × 4-method coverage differs')
    return True


def verify_micro_validation(validation):
    expected={(rid,step,layer,variant)
              for rid,step in (('gsm8k:test:642',54),('gsm8k:test:642',48),('gsm8k:test:426',54))
              for layer in (23,2,14,26) for variant in ('native','gamma_only')}
    rows=validation.get('events') or []
    keys={(r.get('request_id'),r.get('decode_step'),r.get('target_layer'),r.get('variant')) for r in rows}
    if validation.get('passed') is not True or len(rows)!=24 or keys!=expected:
        raise ValueError('Missing eager/graph reference validation coverage')
    for row in rows:
        values=[row.get(k) for k in ('eager_ids','graph_ids','reference_ids')]
        if (any(not isinstance(x,list) or len(x)!=6 or len(set(x))!=6 for x in values)
                or set(values[0])!=set(values[1]) or set(values[0])!=set(values[2])
                or not isinstance(row.get('state_sha256'),str) or len(row['state_sha256'])!=64
                or not isinstance(row.get('graph_vs_eager_logits'),dict)
                or row['graph_vs_eager_logits'].get('both_finite') is not True):
            raise ValueError('Invalid graph replay validation record')
    return True


def _summary_path(receipt, root):
    matches=[root/rel for rel in receipt['outputs'] if rel.endswith('/summary.json')]
    if len(matches)!=1:raise ValueError('Expected exactly one micro summary')
    return matches[0]


def verify_recovered_request(config, audit, request_path):
    """Retain the original failed guard and bind the separately audited data."""
    guard=audit.get('host_guard') or {};checked=audit.get('checked') or {}
    if (audit.get('passed') is not True or audit.get('identity')!=config.get('source_v2_identity')
            or audit.get('worker_complete_sha256')!=sha_file(request_path)
            or config.get('source_v2_request_audit_sha256')!=sha_file(V2/'recovery'/'request_audit.json')
            or checked.get('trials')!=75 or checked.get('events')!=96000
            or guard.get('outer_guard_attempt_passed') is not False
            or guard.get('outer_guard_error')!='Container root PID is not in its cgroup'
            or guard.get('worker_exit_code')!=0 or guard.get('worker_oom_killed') is not False
            or guard.get('gpu_release_verified') is not True
            or guard.get('final_lease_observed_minus_commit_seconds',0)<=0):
        raise ValueError('Original failed guard or independent request audit binding differs')
    for path,digest in (guard.get('files') or {}).items():
        p=Path(path)
        if not p.is_file() or p.is_symlink() or sha_file(p)!=digest:
            raise ValueError('Original guard audit source changed: '+path)
    return True


def validate_profile_audit(profile_audit,identity,worker_complete_sha256):
    if (profile_audit.get('passed') is not True or profile_audit.get('stage')!='profile_independent_audit'
            or profile_audit.get('identity')!=identity
            or profile_audit.get('worker_complete_sha256')!=worker_complete_sha256
            or profile_audit.get('guard',{}).get('outer_guard_passed') is not False
            or profile_audit.get('guard',{}).get('worker_exit_code')!=0
            or profile_audit.get('guard',{}).get('gpu_release_verified') is not True
            or profile_audit.get('checked',{}).get('outputs')!=26
            or profile_audit.get('checked',{}).get('trials')!=5
            or profile_audit.get('checked',{}).get('predictions')!=800):
        raise ValueError('Independent profile audit is missing or does not match the failed guard')
    return True


def summarize_accuracy(events, truth):
    """Main decode only; each request and target layer gets equal weight."""
    buckets=defaultdict(list)
    for e in events:
        if e.get('decode_step')==0:continue
        key=(e['request_id'],e['decode_step'],e['target_layer']);real=truth.get(key)
        predicted=e.get('predicted_ids')
        if (real is None or not isinstance(predicted,list) or len(set(predicted))!=6 or len(set(real))!=6):
            raise ValueError('Missing true routing or invalid predicted experts')
        hit=len(set(predicted)&set(real));buckets[(e['method'],e['request_id'],e['target_layer'])].append(
            (hit/6,float(set(predicted)==set(real))))
    result=[]
    for method in METHODS[1:]:
        requests=sorted({rid for m,rid,layer in buckets if m==method})
        if len(requests)!=5:raise ValueError('Expected five real-model accuracy requests')
        for rid in requests:
            layers=[buckets[(method,rid,l)] for l in range(2,27)]
            if any(len(x)!=189 for x in layers):raise ValueError('Expected 63 steps × 3 rounds per layer')
            result.append({'method':method,'request_id':rid,
                'recall':statistics.mean(statistics.mean(x[0] for x in layer) for layer in layers),
                'exact':statistics.mean(statistics.mean(x[1] for x in layer) for layer in layers)})
    return result


def run(job):
    from .gamma_async_report import write_report, summarize_trials, summarize_delivery, quantile, _trial_index
    from .gamma_13g_guard_v3 import run_budget
    from .gamma_13g_system_v3 import verify_stage
    from .gamma_13g_system_v2 import verify_stage as verify_v2_stage
    from .gamma_13g_profile_recovery_v3 import verify_audit as verify_profile_audit
    if (not isinstance(job,dict) or job.get('stage')!='recovered_report_v5' or job.get('gpu') is not False
            or not job.get('identity') or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()):
        raise ValueError('Expected guarded CPU-only 13G report job')
    identity=job['identity'];check_lease(job['lease_path'])
    config=read_json(job['run_config_path']);v2_identity=config['source_v2_identity']
    audit=read_json(V2/'recovery'/'request_audit.json')
    verify_recovered_request(config,audit,V2/'request'/'complete.json')
    profile_audit=verify_profile_audit()
    profile_audit_path=ROOT/'recovery'/'profile_audit.json'
    validate_profile_audit(profile_audit,identity,sha_file(ROOT/'profile'/'complete.json'))
    receipts={s:verify_v2_stage(s,v2_identity) for s in ('smoke','request')}
    receipts.update({s:verify_stage(s,identity) for s in ('micro','profile')})
    if any(x is None for x in receipts.values()):raise ValueError('All four completed stages are required')
    existing=ROOT/'recovered_report_v5'/'complete.json'
    if existing.exists():raise FileExistsError('Existing report retained; no overwrite')
    request=receipts['request'];base=(V2/request['attempt']).resolve()
    if not base.is_relative_to((V2/'request'/'attempts').resolve()):raise ValueError('Unsafe request attempt path')
    trials=read_json(base/'trials.json');_trial_index(trials);verify_memory_trials(trials);verify_dispatch_audits(trials)
    events=[];found=set()
    for marker in (base/'trials').glob('*/complete.json'):
        trial_path=marker.parent/'trial.json';event_path=marker.parent/'events.jsonl.gz'
        mem_path=marker.parent/'memory_samples.json';entry=read_json(marker)
        if any(str(p.relative_to(V2)) not in request['outputs'] for p in (marker,trial_path,event_path,mem_path)):
            raise ValueError('Trial or memory sample absent from committed request stage')
        if (entry.get('identity')!=v2_identity or entry.get('passed') is not True
                or sha_file(trial_path)!=entry.get('trial_sha256') or sha_file(event_path)!=entry.get('events_sha256')):
            raise ValueError('Trial receipt differs')
        t=read_json(trial_path);key=(t['request_id'],t['round'],t['method'])
        if key in found:raise ValueError('Duplicate request trial')
        found.add(key)
        with gzip.open(event_path,'rt',encoding='utf-8') as f:
            events.extend(json.loads(line) for line in f if line.strip())
    if found!=set(_trial_index(trials)) or len(events)!=96_000:
        raise ValueError('Request or event completeness differs')
    micro=read_json(_summary_path(receipts['micro'],ROOT));verify_micro(micro,identity)
    validation_paths=[ROOT/rel for rel in receipts['micro']['outputs'] if rel.endswith('/validation.json')]
    if len(validation_paths)!=1 or sha_file(validation_paths[0])!=micro.get('validation_sha256'):
        raise ValueError('Micro graph validation receipt missing or changed')
    verify_micro_validation(read_json(validation_paths[0]))
    profile_paths=[ROOT/rel for rel in receipts['profile']['outputs'] if rel.endswith('/profile_analysis.json')]
    if len(profile_paths)!=1:raise ValueError('Expected profile analysis output')
    profile=read_json(profile_paths[0])
    profile_rows=profile.get('profiles')
    if not isinstance(profile_rows,list) or len(profile_rows)!=5 or {r.get('method') for r in profile_rows}!=set(METHODS):
        raise ValueError('Five profile arms required')
    from .gamma_async_accuracy import request_key
    from .gamma_async_full_accuracy import _rows as accuracy_rows
    truth={}
    for rid in sorted({t['request_id'] for t in trials}):
        path=PRIOR/'accuracy'/'full_devices'/'requests'/request_key(rid)/'events.jsonl.gz'
        r=read_json(path.parent/'complete.json')
        if r.get('passed') is not True or sha_file(path)!=r.get('events_sha256'):
            raise ValueError('Prior real-route truth changed')
        for row in accuracy_rows(path):truth[(rid,row['decode_step'],row['target_layer'])]=row['truth_ids']
    accuracy=summarize_accuracy(events,truth)
    # Prior comparison is independently SHA-bound but uses a different
    # hardware placement and no demand-LRU; never pool it as one experiment.
    prior=read_json(PRIOR/'report'/'complete.json')
    if prior.get('passed') is not True:raise ValueError('Old report not complete')
    old_paths=[rel for rel in prior['outputs'] if rel.endswith('/timing_summary.json')]
    if len(old_paths)!=1:raise ValueError('Old timing summary missing')
    old_path=PRIOR/old_paths[0]
    if old_path.is_symlink() or sha_file(old_path)!=prior['outputs'][old_paths[0]]:
        raise ValueError('Old timing summary changed')
    old=read_json(old_path)['timing']
    run_budget(additional=128<<20);attempt=ROOT/'recovered_report_v5'/'attempts'/uuid.uuid4().hex
    output=attempt/'result';write_report(output,trials=trials,events=events,profiles=None)
    timing=summarize_trials(trials);delivery=summarize_delivery(events,trials)
    with (output/'nvml_by_request.csv').open('x',encoding='utf-8',newline='') as f:
        fields=['request_id','round','method','device_samples','process_samples','max_device_used_bytes',
                'max_compute_process_sum_bytes','scope']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for t in trials:w.writerow({**{k:t[k] for k in ('request_id','round','method')},**t['sampled_memory']})
    with (output/'dispatch_audit_by_request.csv').open('x',encoding='utf-8',newline='') as f:
        fields=['request_id','round','method','model_forwards_checked','before_total_ms','after_total_ms','scope']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for t in trials:
            dispatch_audit=t['dispatch_audit']
            w.writerow({**{k:t[k] for k in ('request_id','round','method')},
                        'model_forwards_checked':dispatch_audit['model_forwards_checked'],
                        'before_total_ms':sum(dispatch_audit['before_ns'])/1e6,'after_total_ms':sum(dispatch_audit['after_ns'])/1e6,
                        'scope':dispatch_audit.get('scope','')})
    with (output/'micro_summary.csv').open('x',encoding='utf-8',newline='') as f:
        fields=['request_id','decode_step','target_layer','method','gpu_mean_us','gpu_p95_us',
                'cpu_mean_us','cpu_p95_us']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in micro['summaries']:
            w.writerow({**{k:row[k] for k in ('request_id','decode_step','target_layer','method')},
                'gpu_mean_us':row['gpu_us']['mean'],'gpu_p95_us':row['gpu_us']['p95'],
                'cpu_mean_us':row['cpu_submit_to_ready_us']['mean'],
                'cpu_p95_us':row['cpu_submit_to_ready_us']['p95']})
    with (output/'accuracy_13g_by_request.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['method','request_id','recall','exact']);w.writeheader();w.writerows(accuracy)
    fixed=read_json(PRIOR/'accuracy'/'fixed_gpu'/'complete.json')
    full=read_json(PRIOR/'accuracy'/'full_devices'/'complete.json')
    fixed_path=PRIOR/'accuracy'/'fixed_gpu'/'summary.json';full_path=PRIOR/'accuracy'/'full_devices'/'summary.json'
    if sha_file(fixed_path)!=fixed.get('summary_sha256') or sha_file(full_path)!=full.get('summary_sha256'):
        raise ValueError('Prior 50-request accuracy summaries changed')
    atomic_json(output/'accuracy_50_saved_trace.json',{
        'scope':'Prior 50-request replay; 13G synthetic actor replay and 5 real requests match same-device IDs.',
        'fixed_gpu':read_json(fixed_path)['gpu_fullrms_vs_gpu_gamma'],
        'cpu_gpu_full':read_json(full_path)['comparison'],
        'fixed_sha256':sha_file(fixed_path),'full_sha256':sha_file(full_path)})
    counts={m:{s:0 for s in ('on_time','late','uncertain','unmeasured')} for m in METHODS[1:]}
    for e in delivery['events']:counts[e['method']][e['classification']]+=1
    latencies={m:[e['submit_to_cpu_id_ns']/1000 for e in delivery['events']
                  if e['method']==m and e.get('submit_to_cpu_id_ns') is not None] for m in METHODS[1:]}
    if any(len(v)!=24_000 for v in latencies.values()):raise ValueError('CPU-ready event timing incomplete')
    lines=['# DeepSeek 13G 采样目标：五组系统对照','',
        '重要限制：75 次请求的外层守护记录为失败，原因是 Container root PID is not in its cgroup；精确触发原因未证明。worker 正常退出并由独立审计核对结果和 GPU 释放，不将该审计表述为原守护成功。',
        '最后保存的业务租约快照在结果提交后约 1.6 秒观测，无法独立重建提交瞬间的租约状态；原 worker 在提交前执行租约检查。',
        'v2 micro 失败记录保留；本报告使用独立身份的 v3 micro，未伪造 v2 成功收据。',
        'v3 profile 同样在 worker 成功退出后遭遇外层 guard 失败，具体原因未证实；GPU 释放及其输出已独立审计。没有创建或伪造 profile guard 成功收据，重叠结果属于单次短程分析。',
        '有限频率 NVML 采样与 11 GB allocator 上限/2 GB 外部预留是运行目标，不构成全进程瞬时硬上限。',
        '真实模型使用 CPU 路由专家和每请求冷启动 256 槽按需 LRU；禁止根据预测预取。',
        '共 5 条请求、5 组、每组 3 轮，同一 worker；请求内先平均三轮，再对五请求等权。',
        '各组生成 Token、停止原因、原生路由路径均通过既有校验。','',
        '| 组别 | 13G真实请求 Recall@6 | 13G完整命中 | 13G 请求均值 ms | 相对本轮 Pure | CPU提交→ID均值/P95 μs | 旧全GPU请求 ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        a=timing['arms'][m];b=old['arms'][m]
        rows=[r for r in accuracy if r['method']==m]
        rec='—' if not rows else f"{100*statistics.mean(r['recall'] for r in rows):.4f}%"
        exact='—' if not rows else f"{100*statistics.mean(r['exact'] for r in rows):.4f}%"
        latency='—' if m=='Pure' else f"{statistics.mean(latencies[m]):.2f}/{quantile(latencies[m],.95):.2f}"
        lines.append(f"| {m} | {rec} | {exact} | {a['request_complete_ms']['mean']:.2f} | {a['relative_to_pure_percent']:+.2f}% | {latency} | {b['request_complete_ms']['mean']:.2f} |")
    for row in profile_rows:
        if row['method'] not in ('B-A','B-C'):continue
        key='gpu_overlap' if row['method']=='B-A' else 'cpu_gpu_core_overlap'
        value=row.get(key)
        if isinstance(value,dict) and isinstance(value.get('overlap_fraction_of_compared'),(float,int)):
            overlap=f"{100*value['overlap_fraction_of_compared']:.2f}%"
        else:overlap='未测（'+str(row.get('reason') or row.get('cpu_gpu_reason') or '证据不足')+'）'
        lines.append(f"\n{row['method']} 的短程 profile 计算重叠：{overlap}。")
    lines += ['', '旧全 GPU 测量使用不同模型/专家驻留与无 LRU 的执行方式；跨轮差异仅作描述，不能归因于单个因素。',
              '主请求墙钟从输入准备起至 GPU 完成、文本可交付及预测队列排空；冷 LRU 建立和真实专家传输发生在 generate 内并计入。',
              'GPU/CPU 异步事件能否按时由经过时钟误差界的事件统计决定；无真实专家预取。',
              '全部组包含相同的 LRU dispatch 前后审计；B-A 保留 PacketObserver 原有额外检查，额外检查没有单独计时，不能将全部差异直接归因于异步计算。',
              '50 条已存轨迹用于同设备串行/异步因果回放；实际13G真实模型只覆盖两条 smoke 和五条正式请求。',
              'micro 是12个真实预测态、四条 Gate 路径的独立分析，不包含完整模型、历史检索或 LRU 竞争；长尾坐标为事后选择。','',
              '本轮 profile 的流重叠测量及未测原因见独立 profile_analysis.json；不得直接用旧全GPU重叠率。',
              '微基准、每请求 NVML、dispatch 审计、五请求准确率、交付与逐层 slack 分别见同目录 CSV；详细微基准原始结果和阶段 SHA 见 micro/complete.json。']
    (output/'summary_13g.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic_json(output/'report_metadata.json',{'identity':identity,'scope':'CPU report; no model execution',
        'source_v2_identity':v2_identity,'v2_request_audit_sha256':sha_file(V2/'recovery'/'request_audit.json'),
        'v2_outer_guard_passed':False,'v2_outer_guard_error':audit['host_guard']['outer_guard_error'],
        'v3_profile_outer_guard_passed':False,'v3_profile_audit_sha256':sha_file(profile_audit_path),
        'v3_profile_guard':profile_audit['guard'],
        'v2_guard_exact_cause_proven':False,'v2_final_lease_observed_after_commit_seconds':audit['host_guard']['final_lease_observed_minus_commit_seconds'],
        'source_sha256':sha_file(__file__),'completed_at':now(),'prior_timing_sha256':sha_file(old_path),
        'prior_placement':'full GPU, no demand LRU; descriptive cross-run comparison only',
        'sampling_limitation':'No instantaneous hard GPU memory guarantee',
        'main_request_count':5,'rounds_per_request':3,'timing_trials':75,'prediction_events':len(events),
        'timeliness_counts':counts,'micro_summary_sha256':sha_file(_summary_path(receipts['micro'],ROOT)),
        'profile_analysis_sha256':sha_file(profile_paths[0]),'profile_summary':profile})
    outputs={str(p.relative_to(ROOT)):sha_file(p) for p in output.iterdir() if p.is_file()}
    check_lease(job['lease_path']);run_budget(additional=1<<20)
    complete={'passed':True,'stage':'recovered_report_v5','identity':identity,'attempt':str(attempt.relative_to(ROOT)),'outputs':outputs}
    atomic_json(existing,complete);return complete


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',required=True)
    print(json.dumps(run(read_json(p.parse_args().job)),ensure_ascii=False))


if __name__=='__main__':main()
