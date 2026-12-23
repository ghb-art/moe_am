"""Read-only comparison of two independently audited, failed-guard workers.

The default worker's output is accepted only through an independent read-only
evidence audit.  That audit is never relabelled as successful outer guarding.
PASSIVE also requires an independent audit, not a fabricated guard receipt.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import csv
import hashlib
import json
from pathlib import Path
import statistics

from .common import atomic_json, now, read_json, sha_file
from .gamma_tail_analysis_v1 import (read_rows, quantile, union_length,
                                     intersection, summarize_spans)

ROOT = Path('/opt/moe/data/results/gamma_tail_wait_passive_v2')
DEFAULT_ROOT = Path('/opt/moe/data/results/gamma_tail_wait_policy_v1')
POLICIES = ('default', 'passive')
REQUESTS = ('gsm8k:test:642', 'gsm8k:test:426')
THRESHOLDS_MS = (1, 5, 10, 100)
TRIAL_FILES = ('trial.json', 'events.jsonl.gz', 'event_diagnosis.jsonl.gz',
               'spans.jsonl.gz', 'gc.jsonl.gz', 'resources.jsonl.gz')


def object_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'),
                     ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def distributions(values, prefix):
    result = {prefix+'_count': len(values), prefix+'_mean_ms': None,
              prefix+'_p50_ms': None, prefix+'_p99_ms': None, prefix+'_max_ms': None}
    if values:
        result.update({prefix+'_mean_ms': statistics.mean(values),
                       prefix+'_p50_ms': quantile(values, .5),
                       prefix+'_p99_ms': quantile(values, .99),
                       prefix+'_max_ms': max(values)})
    for threshold in THRESHOLDS_MS:
        result[prefix+f'_gt_{threshold}ms'] = sum(x > threshold for x in values)
    return result


def semantic_fingerprint(trial, events):
    """Timing and policy labels deliberately do not enter semantic hashes."""
    rows = []
    seen = set()
    for event in events:
        key = (event['decode_step'], event['target_layer'])
        if key in seen:
            raise ValueError('Duplicate prediction coordinates')
        seen.add(key)
        ids = event['predicted_ids']
        if not isinstance(ids, list) or len(ids) != 6 or len(set(ids)) != 6:
            raise ValueError('Expected six unique predicted expert IDs')
        rows.append({'key': key, 'candidate': event['candidate'],
                     'fallback_reason': event['fallback_reason'], 'ids': ids})
    expected = {(t, layer) for t in range(trial['decode_forwards']) for layer in range(2, 27)}
    if seen != expected:
        raise ValueError('Prediction event coverage differs from decode')
    rows.sort(key=lambda x: x['key'])
    return {'generation_sha256': object_sha({'tokens': trial['generated_token_ids'],
             'stop_reason': trial['stop_reason'], 'text_sha256': trial['model_text_sha256'],
             'native_expert_sha256': trial['native_expert_sha256']}),
            'candidate_top6_sha256': object_sha(rows), 'events': len(rows)}


def counter_delta(first, last):
    if first.keys() != last.keys():
        raise ValueError('Counter fields changed')
    out = {k: last[k]-first[k] for k in first}
    if any(x < 0 for x in out.values()):
        raise ValueError('Counter reset/decrease is not a valid delta')
    return out


def bracket(samples, times, start, end):
    """A resource interval is broader than its event and labelled as such."""
    i, j = bisect_right(times, start)-1, bisect_left(times, end)
    if i < 0 or j >= len(samples):
        return {'resource_bracket_available': False}
    a, b = samples[i], samples[j]
    out = {'resource_bracket_available': True, 'resource_window_ms': (times[j]-times[i])/1e6,
           'resource_leading_ms': (start-times[i])/1e6, 'resource_trailing_ms': (times[j]-end)/1e6,
           'resource_window_nr_throttled': b['cpu_stat']['nr_throttled']-a['cpu_stat']['nr_throttled'],
           'resource_window_throttled_ms': (b['cpu_stat']['throttled_usec']-a['cpu_stat']['throttled_usec'])/1000,
           'resource_window_runqueue_wait_ms': (b['main_runqueue_wait_ns']-a['main_runqueue_wait_ns'])/1e6}
    if any(out[k] < 0 for k in ('resource_window_nr_throttled', 'resource_window_throttled_ms',
                              'resource_window_runqueue_wait_ms')):
        raise ValueError('Resource counter reset')
    return out


def event_rows(events, spans, collections, resources, identity):
    by_key = {}
    for span in spans:
        if span.get('event') is not None:
            by_key.setdefault(tuple(span['event']), []).append(span)
    times = [r['at_ns'] for r in resources]
    if times != sorted(set(times)):
        raise ValueError('Resource samples are not strictly monotonic')
    out = []
    for event in events:
        key = (event['decode_step'], event['target_layer'])
        selected = by_key.get(key, [])
        outer = [s for s in selected if s['name'] == 'e0_to_cpu_ready']
        if len(outer) != 1:
            raise ValueError('Need one E0 span per event')
        outer = outer[0]
        start, end = outer['start_ns'], outer['end_ns']
        overlapping = [g for g in collections if intersection(start, end, g['start_ns'], g['end_ns'])]
        ready_ms = (event['cpu_id_ready_ns']-event['cpu_e0_submit_ns'])/1e6
        if ready_ms < 0 or end <= start or outer['thread_cpu_ns'] < 0:
            raise ValueError('Invalid event timing')
        row = {**identity, 'decode_step': key[0], 'target_layer': key[1],
            'cpu_ready_ms': ready_ms, 'instrumented_e0_wall_ms': (end-start)/1e6,
            'main_thread_cpu_ms': outer['thread_cpu_ns']/1e6,
            'main_cpu_wall_ratio': outer['thread_cpu_ns']/(end-start),
            'gpu_e0_to_start_ms': (event['gpu_prediction_start_offset_ns']-event['gpu_e0_offset_ns'])/1e6,
            'gpu_start_to_done_ms': (event['gpu_prediction_done_offset_ns']-event['gpu_prediction_start_offset_ns'])/1e6,
            'gc_overlap_ms': union_length([(max(start,g['start_ns']), min(end,g['end_ns'])) for g in overlapping])/1e6,
            'gc_generations': ','.join(str(n) for n in sorted({g['generation'] for g in overlapping})),
            'gc_main_thread_overlap': any(g['tid'] == outer['tid'] for g in overlapping)}
        for label in ('cuda_event_record', 'cuda_stream_wait_event', 'online_stage',
                      'branch_reveal', 'graph_first_and_delivery', 'id_delivery'):
            same = [s for s in selected if s['name'] == label]
            row[label+'_max_ms'] = max((s['wall_ns']/1e6 for s in same), default=None)
        row.update(bracket(resources, times, start, end))
        out.append(row)
    return out


def verify_inputs(controller=None, passive_audit_module=None):
    if controller is None:
        from . import gamma_tail_wait_passive_v2 as controller
    if passive_audit_module is None:
        from . import gamma_tail_passive_audit_v3 as passive_audit_module
    if controller.ROOT.resolve() != ROOT.resolve():
        raise ValueError('Recovered analysis root differs')
    contract = controller.verify_contract()
    audit = controller.verify_default_evidence()
    identity = contract['identity']
    # This is an audit acceptance, not a call that manufactures a default
    # controller receipt.  Its exact failed-guard fields are retained below.
    if (audit.get('passed') is not True or audit.get('original_guard_passed') is not False
            or audit.get('checked_trials') != 6 or audit.get('checked_events') != 9600
            or audit.get('worker_exit_code') != 0 or audit.get('worker_oom_killed') is not False
            or audit.get('gpu_release_verified') is not True or audit.get('business_revoked') is not False):
        raise ValueError('Independent default evidence audit required')
    passive_audit = passive_audit_module.verify_audit()
    if (passive_audit.get('passed') is not True or passive_audit.get('original_guard_passed') is not False
            or passive_audit.get('checked_trials') != 6 or passive_audit.get('checked_events') != 9600
            or passive_audit.get('worker_exit_code') != 0 or passive_audit.get('worker_oom_killed') is not False
            or passive_audit.get('gpu_release_verified') is not True or passive_audit.get('business_revoked') is not False):
        raise ValueError('Independent PASSIVE evidence audit required')
    passive = controller.verify_stage(identity)
    if passive is None:
        raise ValueError('Completed PASSIVE worker required independently of its failed guard')
    default = read_json(DEFAULT_ROOT/'default/complete.json')
    stages = {'default':default, 'passive':passive}
    sources = {}
    for evidence in (audit,passive_audit):
        for path,wanted in evidence.get('bindings',{}).get('files',{}).items():
            if sha_file(path) != wanted:
                raise ValueError('Failed-guard evidence SHA changed')
            sources[path] = wanted
    for policy, marker in stages.items():
        base = DEFAULT_ROOT if policy == 'default' else ROOT
        for rel, wanted in marker['outputs'].items():
            path = base/rel
            if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
                raise ValueError('Recovered analysis source SHA mismatch')
            sources[str(path)] = wanted
        sources[str(base/policy/'complete.json')] = sha_file(base/policy/'complete.json')
    for path in (ROOT/'system_config.json',ROOT/'receipts/contracts.json',ROOT/'recovery/default_evidence.json',
                 ROOT/'recovery/passive_evidence_v3.json',DEFAULT_ROOT/'system_config.json',
                 DEFAULT_ROOT/'receipts/contracts.json'):
        sources[str(path)] = sha_file(path)
    for name,wanted in contract['sources'].items():
        sources[str(ROOT/'source_snapshot'/name)] = wanted
    return identity, stages, sources


def bound_trials(policy, marker):
    base = DEFAULT_ROOT if policy == 'default' else ROOT
    attempt = (base/marker['attempt']).resolve()
    if attempt.parent != base/policy/'attempts':
        raise ValueError('Unexpected worker attempt path')
    dirs = sorted(attempt.glob('trial_*'))
    identities = []
    for directory in dirs:
        for name in TRIAL_FILES:
            path = directory/name
            if str(path.relative_to(base)) not in marker['outputs']:
                raise ValueError('Trial input was not SHA-bound')
        data = read_json(directory/'trial.json')
        if data['policy'] != policy:
            raise ValueError('Trial policy differs')
        identities.append((data['request_id'], data['round']))
    expected = {(r,n) for r in REQUESTS for n in range(3)}
    if len(dirs) != 6 or set(identities) != expected:
        raise ValueError('Need six distinct complete trials per policy')
    return dirs


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def run():
    identity, stages, sources = verify_inputs()
    output = ROOT/'analysis_v3'
    if output.exists():
        raise ValueError('Analysis output exists; never overwrite prior results')
    output.mkdir()
    events_out, trials, spans_out, semantic = [], [], [], []
    for policy in POLICIES:
        for directory in bound_trials(policy, stages[policy]):
            data = read_json(directory/'trial.json'); trial = data['trial']
            ident = {k: data[k] for k in ('policy', 'request_id', 'round')}
            events = read_rows(directory/'events.jsonl.gz')
            spans = read_rows(directory/'spans.jsonl.gz')
            collections = read_rows(directory/'gc.jsonl.gz')
            resources = read_rows(directory/'resources.jsonl.gz')
            detail = event_rows(events, spans, collections, resources, ident)
            events_out.extend(detail)
            fp = semantic_fingerprint(trial, events)
            semantic.append({**ident, **fp})
            delta = counter_delta(data['cpu_before']['cpu_stat'], data['cpu_after']['cpu_stat'])
            row = {**ident, 'request_complete_ms': trial['request_complete_ms'],
                   'inclusive_wrapper_ms': data['inclusive_wrapper_ms'], 'decode_ms': trial['decode_ms'],
                   'prefill_ms': trial['prefill_ms'], 'tail_drain_ms': trial['tail_drain_ms'],
                   'decode_forwards': trial['decode_forwards'],
                   'gc_count': len(collections), 'gc_gen2_count': sum(g['generation']==2 for g in collections),
                   'gc_total_ms': sum((g['end_ns']-g['start_ns'])/1e6 for g in collections),
                   'events_overlapping_gc': sum(e['gc_overlap_ms'] > 0 for e in detail),
                   'main_runqueue_wait_ms': (resources[-1]['main_runqueue_wait_ns']-resources[0]['main_runqueue_wait_ns'])/1e6,
                   'main_runtime_ms': (resources[-1]['main_runtime_ns']-resources[0]['main_runtime_ns'])/1e6,
                   **{'cgroup_'+k: v for k,v in delta.items()}, **trial['memory'],
                   **distributions([e['cpu_ready_ms'] for e in detail], 'cpu_ready'),
                   **distributions([e['instrumented_e0_wall_ms'] for e in detail], 'outer')}
            if delta != data['cpu_stat_delta']:
                raise ValueError('Saved CPU delta differs from source counters')
            trials.append(row)
            spans_out.extend(summarize_spans(ident, spans, collections))
    checks = []
    for rid in REQUESTS:
        for rnd in range(3):
            a, b = [next(x for x in semantic if (x['policy'],x['request_id'],x['round'])==(p,rid,rnd))
                    for p in POLICIES]
            match = all(a[k] == b[k] for k in ('generation_sha256','candidate_top6_sha256','events'))
            checks.append({'request_id': rid, 'round': rnd, 'all_semantics_equal': match,
                           'default_generation_sha256': a['generation_sha256'],
                           'passive_generation_sha256': b['generation_sha256'],
                           'default_candidate_top6_sha256': a['candidate_top6_sha256'],
                           'passive_candidate_top6_sha256': b['candidate_top6_sha256']})
    if not all(c['all_semantics_equal'] for c in checks):
        atomic_json(output/'semantic_failure.json', {'checks': checks})
        raise ValueError('Policy changed native generation or prediction semantics')
    request_rows = []
    numeric = ('request_complete_ms','inclusive_wrapper_ms','decode_ms','prefill_ms','tail_drain_ms',
               'main_runqueue_wait_ms','main_runtime_ms','cgroup_usage_usec','cgroup_nr_throttled',
               'cgroup_throttled_usec','cpu_ready_mean_ms','cpu_ready_p50_ms','cpu_ready_p99_ms','cpu_ready_max_ms',
               'cpu_rss_bytes','cpu_pss_bytes','gpu_allocated_bytes','gpu_reserved_bytes',
               'gpu_peak_allocated_bytes','gpu_peak_reserved_bytes')
    for rid in REQUESTS:
        row = {'request_id': rid, 'rounds_per_policy': 3}
        for metric in numeric:
            means = {p:statistics.mean(t[metric] for t in trials if t['policy']==p and t['request_id']==rid)
                     for p in POLICIES}
            row.update({p+'_'+metric:means[p] for p in POLICIES})
            row['passive_minus_default_'+metric] = means['passive']-means['default']
        request_rows.append(row)
    summaries = []
    for policy in POLICIES:
        selected = [r for r in trials if r['policy']==policy]
        pooled = [e for e in events_out if e['policy']==policy]
        summary = {'policy':policy, 'requests':2, 'rounds':3,
                   'aggregation':'request-equal after three-round mean; pooled event quantiles supplementary',
                   **{metric: statistics.mean(r[metric] for r in selected) for metric in numeric},
                   **distributions([e['cpu_ready_ms'] for e in pooled], 'pooled_cpu_ready'),
                   'events_overlapping_gc':sum(r['events_overlapping_gc'] for r in selected),
                   'max_sampled_device_used_bytes': stages[policy]['memory_policy']['max_sampled_device_used_bytes']}
        summaries.append(summary)
    write_csv(output/'event_diagnosis.csv',events_out)
    write_csv(output/'trial_summary.csv',trials)
    write_csv(output/'profile_call_spans.csv',spans_out)
    write_csv(output/'semantic_pairs.csv',checks)
    write_csv(output/'paired_by_request.csv',request_rows)
    write_csv(output/'policy_summary.csv',summaries)
    atomic_json(output/'default_evidence_reference.json',read_json(ROOT/'recovery/default_evidence.json'))
    atomic_json(output/'passive_evidence_reference.json',read_json(ROOT/'recovery/passive_evidence_v3.json'))
    atomic_json(output/'source_manifest.json',{'identity':identity, 'files':sources,
        'analysis_source_sha256':sha_file(__file__), 'tests_sha256':sha_file(Path(__file__).parents[1]/'tests/test_gamma_tail_wait_analysis_v3.py')})
    a,b=summaries
    lines=['# OpenMP 等待策略恢复分析：default 与 PASSIVE','',
        'default 与 PASSIVE 的原外层GPU守护均记录为失败；分别独立的只读审计核验已提交输出、正常worker退出和GPU释放，不将审计表述为任何原GPU守护通过。',
        '两次独立新 worker，各含相同两请求、三轮；模型、四线程和4 CPU配额、历史规模、13 GB采样目标及预测运算保持一致。',
        'default 先运行、PASSIVE 后运行，进程执行顺序与时间环境没有随机交叉；以下是本机诊断，不能据两请求推广总体或认定旧三次长尾根因。','',
        '|策略|CPU-ready均值 μs|池化P50/P99 μs|最大 ms|>1/5/10/100ms次数|完整请求 ms|含维护/审计wrapper ms|CPU用量 s|节流累计 ms|主线程runqueue ms|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"|{r['policy']}|{r['cpu_ready_mean_ms']*1000:.2f}|{r['pooled_cpu_ready_p50_ms']*1000:.2f}/{r['pooled_cpu_ready_p99_ms']*1000:.2f}|{r['pooled_cpu_ready_max_ms']:.3f}|"+
            '/'.join(str(r[f'pooled_cpu_ready_gt_{n}ms']) for n in THRESHOLDS_MS)+
            f"|{r['request_complete_ms']:.2f}|{r['inclusive_wrapper_ms']:.2f}|{r['cgroup_usage_usec']/1e6:.3f}|{r['cgroup_throttled_usec']/1000:.3f}|{r['main_runqueue_wait_ms']:.3f}|")
    request_delta=b['request_complete_ms']-a['request_complete_ms']
    lines.extend(['',f"PASSIVE−default 完整请求差值为 {request_delta:+.2f} ms（{request_delta/a['request_complete_ms']*100:+.2f}%）；这是三轮先在请求内平均、再对两请求等权的观察差值。",
        '即使等待策略减少CPU配额节流或预测长尾，也必须同时看完整请求延迟；本轮不据此把全局PASSIVE当成提速设置。',
        '本轮没有直接测量OpenMP线程唤醒和每个同步屏障的成本，不能把完整请求额外耗时全部归因为唤醒开销。'])
    lines.extend(['','CPU-ready以原接口CPU实际收到ID为终点。wrapper另包含冷LRU、旧trial结果审计和诊断维护，不是无探针生产请求延迟。',
        '资源采样约20ms，事件所列节流和runqueue差值取包围窗口，不能将窗口内全部用量严格归属一个短事件；嵌套callspan不能相加当独立分解。',
        'GC event=None表示回收发生在未标记的预测区间之外；GC总时长不等于预测中断时长。仪器自身会改变分配与GC触发位置。',
        '两策略六对请求/轮次的生成Token、停止原因、文本、原生路由SHA、候选、回退和预测Top6逐坐标哈希均一致。',
        '逐请求三轮均值与配对差值见paired_by_request.csv；仅两请求，不报告泛化bootstrap显著性。',
        'RSS/PSS、GPU allocated/reserved/峰值见policy_summary和trial_summary。NVML为有限频率采样，13 GB不是瞬时硬上限。',
        'GPU Event区间可能包含主机迟交付下一个marker造成的设备空档，不能把这种区间直接当gamma kernel计算时间。'])
    (output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    outputs={p.name:sha_file(p) for p in output.iterdir() if p.is_file()}
    receipt={'passed':True,'identity':identity,'stage':'wait_policy_readonly_analysis',
             'trial_count':12,'paired_semantics_equal':True,'outputs':outputs,'completed_at':now()}
    atomic_json(output/'complete.json',receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(run(),ensure_ascii=False))


if __name__=='__main__':
    main()
