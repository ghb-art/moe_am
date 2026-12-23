"""CPU-only assembly of sealed system results, replay quality and DMA slices.

Never launches a worker or parses a large profiler trace. Existing reports
remain unchanged. Run explicitly after the independent DMA report publishes.
"""
import csv
import json
from pathlib import Path

from .common import atomic_json, digest, now, read_json, sha_file
from .cpu_iteration_analysis import load_iteration

ROOT = Path('/opt/moe/data/results/deepseek_cpu_executor_v5')
DMA = Path('/opt/moe/data/results/deepseek_cpu_dma_diagnostic_v1')
QUALITY = Path('/opt/moe/data/results/deepseek_cpu_borrow_v4/replay')
COMMANDS = {'system': 'PYTHONPATH=/opt/moe/project python3 -m moe_am.cpu_executor_system run',
            'diagnostic': 'PYTHONPATH=/opt/moe/project python3 -m moe_am.cpu_dma_diagnostic run',
            'final_report': 'PYTHONPATH=/opt/moe/project python3 -m moe_am.cpu_specialized_final_report'}


def check_sources(value, checked):
    if not isinstance(value, dict): return
    for key, child in value.items():
        if key in ('sources', 'parent_sources'):
            for name, expected in child.items():
                path = (Path('/opt/moe/project')/(name.replace('.', '/')+'.py') if name.startswith('tests.')
                        else Path('/opt/moe/project')/name if name.startswith('moe_am/') else Path(__file__).with_name(name))
                if sha_file(path) != expected: raise ValueError('Frozen source SHA differs: '+name)
                checked[str(path)] = expected
        elif isinstance(child, dict): check_sources(child, checked)


def bound(root, evidence):
    config_path, path = root/'run_config.json', root/'report/summary.json'
    config, summary = read_json(config_path), read_json(path)
    if (summary.get('passed') is not True or summary.get('complete') is not True
            or summary.get('identity') != config.get('identity')
            or summary.get('config_sha256') != sha_file(config_path)): raise ValueError('Unsealed report/config: '+str(root))
    check_sources(config, evidence['sources'])
    for item in (config_path, path): evidence['inputs'][str(item)] = sha_file(item)
    publication = root/'report/publication.json'
    if publication.exists():
        proof = read_json(publication)
        if proof.get('passed') is not True or proof.get('summary_sha256') != sha_file(path): raise ValueError('Publication SHA differs')
        evidence['inputs'][str(publication)] = sha_file(publication)
    return config, summary


def assemble():
    evidence = {'inputs': {}, 'sources': {str(Path(__file__)): sha_file(__file__)}}
    _, system = bound(ROOT/'system', evidence)
    analysis_path = ROOT/'iteration_analysis/summary.json'; analysis = read_json(analysis_path)
    if (analysis.get('passed') is not True or analysis.get('cross_iteration_statistics_performed') is not False
            or analysis.get('source_sha256') != sha_file(Path(__file__).with_name('cpu_iteration_analysis.py'))): raise ValueError('Iteration analysis source/scope differs')
    evidence['inputs'][str(analysis_path)] = sha_file(analysis_path)
    iterations = {}
    for row in analysis['iterations']:
        if not row.get('available'): continue
        fresh = load_iteration(row['name'], row['root'])
        keys = ('summary_sha256', 'config_sha256', 'by_request_sha256', 'raw_manifest_sha256', 'contrasts', 'interactions')
        if not fresh.get('available') or digest({k: row[k] for k in keys}) != digest({k: fresh[k] for k in keys}): raise ValueError('Saved iteration inputs/statistics changed')
        iterations[row['name']] = fresh
    if not {'v3', 'v4', 'v5'} <= set(iterations) or iterations['v5']['summary_sha256'] != sha_file(ROOT/'system/report/summary.json'): raise ValueError('Complete v3/v4/v5 analysis required')
    qc, quality = read_json(QUALITY/'config.json'), read_json(QUALITY/'summary.json')
    seal = read_json(QUALITY/'release_complete.json'); check_sources(qc, evidence['sources'])
    from .cpu_borrow_replay import verified_binding, completed
    quality_binding = verified_binding()
    if not completed(quality_binding): raise ValueError('Borrowed replay adapter/release proof differs')
    if (quality.get('passed') is not True or quality.get('identity') != qc.get('identity')
            or quality.get('requests') != 50 or quality.get('events') != 80000 or quality.get('mismatch_events') != 0
            or quality.get('main_events') != 78750 or quality.get('max_query_abs_error') != 0
            or quality.get('max_selected_score_abs_error') != 0 or quality.get('top6_order_differences') != 0
            or any(quality.get('differences', {}).values()) or seal.get('passed') is not True
            or quality.get('binding_sha256') != digest(quality_binding) or seal.get('binding_sha256') != digest(quality_binding)
            or seal.get('report_sha256') != sha_file(QUALITY/'summary.json')): raise ValueError('Fresh80000-event CPU quality audit differs')
    from .gamma_async_accuracy import request_key
    if len(quality['request_receipts']) != 50: raise ValueError('Missing CPU replay requests')
    for rid, expected in quality['request_receipts'].items():
        path = QUALITY/'requests'/request_key(rid)/'complete.json'; marker = read_json(path)
        if sha_file(path) != expected or marker.get('passed') is not True or sha_file(path.parent/'events.jsonl.gz') != marker.get('events_sha256'): raise ValueError('CPU replay request SHA differs')
    for path in (QUALITY/'config.json', QUALITY/'summary.json', QUALITY/'release_complete.json'): evidence['inputs'][str(path)] = sha_file(path)
    q = quality['results']['request_equal_layer_equal']; quality_row = {'requests': 50, 'events': 80000, 'main_events': 78750, 'differences': 0, 'recall': q['b_recall'], 'exact': q['b_exact']}
    dc, diagnostic = bound(DMA, evidence); diagnostic_rows = []
    if not diagnostic.get('profile_only') or not dc.get('profile_only'): raise ValueError('DMA must remain profile-only')
    for row in diagnostic['groups']:
        base = DMA/row['arm']/'timing'/row['mode']/'0'; trial_path = base/row['request_id'].replace(':', '_')/'trial.json'
        trial = read_json(trial_path); capture = Path(trial['dma_capture']); activity_path = capture/'activity.json'
        if (sha_file(trial_path) != row['trial_sha256'] or trial.get('decode_steps') != 8 or not trial.get('profile_only')
                or sha_file(activity_path) != trial['dma_activity_sha256'] or sha_file(capture/'capture.json') != trial['dma_capture_sha256']
                or trial['dma_trace_sha256'] != row['trace_sha256'] or sha_file(base/'release_complete.json') != row['release_sha256']): raise ValueError('DMA small-artifact SHA differs')
        activity, captured = read_json(activity_path), read_json(capture/'capture.json')
        if digest(activity) != digest(row['activity']) or digest(captured) != digest(row['capture']) or not captured.get('prefill_gpu_drain_completed') or captured.get('decode_forwards_covered') != 8: raise ValueError('DMA coverage differs')
        if len(activity['devices']) != 1: raise ValueError('One captured device required; traces cannot be clock-merged')
        device = activity['devices'][0]; htod = device['directions']['HtoD']; kernels = device['selected_kernels']; overlap = device['htod_selected_kernel_overlap_ms']
        diagnostic_rows.append({'arm': row['arm'], 'decode_steps': 8, 'h2d_union_ms': htod['interval_union_ms'], 'kernel_union_ms': kernels['interval_union_ms'],
            'overlap_ms': overlap, 'activity_span_ms': device['activity_span_ms'], 'kernel_count': kernels['events'],
            'h2d_overlap_percent': 100*overlap/htod['interval_union_ms'], 'h2d_span_percent': 100*htod['interval_union_ms']/device['activity_span_ms']})
        for path in (trial_path, activity_path, capture/'capture.json'): evidence['inputs'][str(path)] = sha_file(path)
    labels = {'demand': 'LRU原提交', 'reference': 'CPU后台原提交', 'demand_native': 'LRU C++提交', 'specialized': 'CPU后台C++提交'}
    fields = ('actual_trial_wall_ms', 'request_ms', 'decode_ms_token', 'id_ready_ms_event_mean', 'id_ready_ms_p95', 'cpu_rss_bytes', 'cpu_pss_bytes',
              'gpu_allocated_bytes', 'gpu_reserved_bytes', 'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes', 'sampled_gpu_peak_bytes', 'decode_h2d_count', 'decode_demand_copies', 'decode_prefetch_copies')
    main = [{'arm': row['arm'], 'method': labels[row['arm']], **{k: row[k] for k in fields}, 'quality': '无预测' if row['arm'].startswith('demand') else f"50题CPU主集Recall={100*q['b_recall']:.5f}%,完整命中={100*q['b_exact']:.5f}%"} for row in system['groups']]
    return {'passed': True, 'at': now(), 'system_identity': system['identity'], 'quality': quality_row, 'main': main, 'diagnostic': diagnostic_rows,
            'contrasts': iterations['v5']['contrasts'], 'system_paired': system['paired'], 'interactions': iterations['v5']['interactions'], 'v4_contrasts': iterations['v4']['contrasts'],
            'validated_iteration_manifests': {k: {'raw_receipts': v['raw_trial_receipts_checked'], 'raw_events': v['raw_event_hashes_checked'], 'sha256': v['raw_manifest_sha256']} for k, v in iterations.items()},
            'evidence': evidence, 'commands': COMMANDS, 'commands_sha256': digest(COMMANDS), 'raw_dma_trace_rehashed': False,
            'dma_trace_scope': 'Source report already verified trace hashes; final assembly reads only small capture/activity metadata, never large trace JSON.'}


def report():
    value = assemble()
    from .cpu_executor_system import space
    space(1 << 20); out = ROOT/'final_report'; out.mkdir(parents=True, exist_ok=True)
    for name in ('main', 'diagnostic'):
        with (out/(name+'.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(value[name][0])); writer.writeheader(); writer.writerows(value[name])
    groups = {r['arm']: r for r in value['main']}; bg, lru = groups['specialized'], groups['demand_native']
    change = value['contrasts']['specialized_minus_reference']['actual_trial_wall_ms']
    fair = value['system_paired']['specialized_minus_demand_native']['actual_trial_wall_ms']; copies = 100*(bg['decode_h2d_count']/lru['decode_h2d_count']-1)
    text = ['# CPU预测、GPU推理与后台预取专项结果', '', f"C++专家提交后台版完整请求{bg['actual_trial_wall_ms']:.2f} ms，原后台{groups['reference']['actual_trial_wall_ms']:.2f} ms；差{change['mean']:+.2f} ms，95%区间[{change['95ci'][0]:+.2f}, {change['95ci'][1]:+.2f}]。",
        f"与同C++提交LRU {lru['actual_trial_wall_ms']:.2f} ms相比，差{fair['mean']:+.2f} ms，95%区间[{fair['95ci'][0]:+.2f}, {fair['95ci'][1]:+.2f}]；尚未证明预取使端到端更快。", '',
        f"复用v4的50题／80000事件精确回放收据，零差异；主集78750事件Recall@6 {100*value['quality']['recall']:.5f}%，完整集合命中{100*value['quality']['exact']:.5f}%。v5未改CPU预测数学，另由真实smoke与正式请求核对。",
        f"后台CPU收到ID的平均/P95为{bg['id_ready_ms_event_mean']:.4f}/{bg['id_ready_ms_p95']:.4f} ms，包含排队、输入交付及预测，不是纯计算。decode为{bg['decode_ms_token']:.3f} ms/Token，同C++ LRU为{lru['decode_ms_token']:.3f}。",
        f"后台实际搬运{bg['decode_h2d_count']:.3f}专家/请求，其中按需{bg['decode_demand_copies']:.3f}、预取{bg['decode_prefetch_copies']:.3f}；LRU按需{lru['decode_demand_copies']:.3f}。按需减少，但总搬运{copies:+.2f}%。", '',
        '| 方法 | 完整请求ms | decode ms/Token | CPU ID mean/P95 ms | CPU RSS/PSS GiB | GPU allocated/reserved GiB | GPU采样峰值GB |', '|---|---:|---:|---:|---:|---:|---:|']
    for row in value['main']:
        ready = '无预测' if row['id_ready_ms_event_mean'] is None else f"{row['id_ready_ms_event_mean']:.3f}/{row['id_ready_ms_p95']:.3f}"
        text.append(f"| {row['method']} | {row['actual_trial_wall_ms']:.2f} | {row['decode_ms_token']:.3f} | {ready} | {row['cpu_rss_bytes']/(1<<30):.2f}/{row['cpu_pss_bytes']/(1<<30):.2f} | {row['gpu_allocated_bytes']/(1<<30):.2f}/{row['gpu_reserved_bytes']/(1<<30):.2f} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
    text += ['', '独立profiler仅覆盖预热后8步decode，prefill尾部已排空；以下为同一trace内CUDA活动，不是正式请求延迟。', '| 方法 | H2D并集ms | kernel并集ms | 重叠ms | 活动跨度ms | H2D被重叠% | H2D占跨度% | kernel数 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in value['diagnostic']: text.append(f"| {row['arm']} | {row['h2d_union_ms']:.3f} | {row['kernel_union_ms']:.3f} | {row['overlap_ms']:.3f} | {row['activity_span_ms']:.3f} | {row['h2d_overlap_percent']:.2f} | {row['h2d_span_percent']:.2f} | {row['kernel_count']} |")
    text += ['', '提高了H2D与kernel的真实重叠，但搬运仍约占所捕获活动跨度的70%。不能把无CUDA活动区间全归CPU，也不能把8步窗口外推为整请求归因。',
        '保留v3通用LRU链表／事件池、v2精简观测／原生D2H及v5原生专家提交。v4借用输入与融合记账的配对区间跨0，不升级为默认方案。这里只评价本机固定Top-6适配，不代表Fate或其他框架的完整复现。', '', '复现入口使用原固定镜像、CPU配额与平台GPU优先保护；以下命令仅记录，不自动执行：']
    text += ['```bash', *COMMANDS.values(), '```']
    value['outputs'] = {name+'.csv': sha_file(out/(name+'.csv')) for name in ('main', 'diagnostic')}
    (out/'summary.md').write_text('\n'.join(text)+'\n'); value['outputs']['summary.md'] = sha_file(out/'summary.md')
    atomic_json(out/'summary.json', value); return value


if __name__ == '__main__':
    print(json.dumps(report(), ensure_ascii=False))
