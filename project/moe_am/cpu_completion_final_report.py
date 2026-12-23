"""Read-only v6 assembly; never runs inference or changes runtime selection."""
import csv
from pathlib import Path

from .common import atomic_json, digest, now, read_json, sha_file
from .cpu_iteration_analysis import load_iteration
from .cpu_limit_report import rate, reference

QUALITY = Path('/opt/moe/data/results/deepseek_cpu_borrow_v4/replay')
LABELS = {'demand': 'v5 LRU参考', 'reference': 'v5 CPU后台参考',
          'demand_opt': 'LRU Event3→2', 'specialized': 'CPU后台 Event3→2'}
METRICS = ('actual_trial_wall_ms', 'request_ms', 'decode_ms_token', 'prefill_ms', 'decode_ms',
           'id_ready_ms_event_mean', 'id_ready_ms_p95', 'cpu_rss_bytes', 'cpu_pss_bytes',
           'gpu_allocated_bytes', 'gpu_reserved_bytes', 'gpu_peak_allocated_bytes',
           'gpu_peak_reserved_bytes', 'sampled_gpu_peak_bytes', 'decode_h2d_bytes',
           'total_h2d_bytes', 'decode_demand_copies', 'decode_prefetch_copies')


def recommend(background_ci, lru_ci, payload_equal):
    return {'background_ci_upper_below_zero': background_ci[1] < 0,
            'lru_ci_upper_below_zero': lru_ci[1] < 0, 'payload_capacity_consistent': payload_equal,
            'suggest_background_variant': payload_equal and background_ci[1] < 0,
            'suggest_lru_variant': payload_equal and lru_ci[1] < 0,
            'suggest_joint_variant': payload_equal and background_ci[1] < 0 and lru_ci[1] < 0,
            'runtime_modified': False}


def load(path, evidence):
    value = read_json(path); evidence[str(path)] = sha_file(path); return value


def capacity(setups, evidence):
    measured = {}; history = {}; storage_fields = ('gpu_slot_count', 'gpu_slot_payload_bytes')
    for row in setups:
        path = Path(row['path']); value = load(path, evidence)
        if evidence[str(path)] != row['sha256']: raise ValueError('Setup SHA differs')
        a = value['allocation']; arm = row['arm']
        current = {k: a[k] for k in storage_fields}
        current.update({k: value[k] for k in ('pinned_expert_bytes', 'pinned_snapshot_bytes', 'gpu_snapshot_bytes', 'cpu_gate_bytes')})
        if arm in measured and measured[arm] != current: raise ValueError('Per-arm measured capacities changed across rounds')
        source = digest(value['source'])
        if arm in history and history[arm] != source: raise ValueError('History source changed across rounds')
        measured[arm], history[arm] = current, source
    equal = all(measured[l] == measured[r] and history[l] == history[r]
                for l, r in (('demand_opt', 'demand'), ('specialized', 'reference')))
    return {'equal': equal, 'measured_payloads': measured, 'history_source_sha256_by_arm': history,
            'history_unique_storage_bytes_newly_measured': None,
            'history_scope': 'Same source/init and frozen candidate adds no Tensor/history buffer; source-controlled invariant, not a new unique-storage measurement.'}


def assemble():
    from . import cpu_completion_iteration as c
    evidence = {str(Path(__file__)): sha_file(__file__)}; root = c.ROOT
    config = load(root/'run_config.json', evidence); system = load(root/'report/summary.json', evidence)
    publication = load(root/'report/publication.json', evidence)
    if (not system.get('passed') or not system.get('complete') or system.get('trials') != 60
            or system.get('release_groups') != 12 or not system.get('completion_coverage_verified')
            or not system.get('native_generation_and_routing_equal') or not system.get('cpu_prediction_candidate_fallback_and_ids_equal')
            or system.get('identity') != config.get('identity') or system.get('config_sha256') != evidence[str(root/'run_config.json')]
            or not publication.get('passed') or publication.get('summary_sha256') != evidence[str(root/'report/summary.json')]):
        raise ValueError('Complete published60-trial/12-release v6 results required')
    with c.scope():
        if config['sources'] != c.campaign.sources() or config['parent_evidence'] != c.evidence():
            raise ValueError('Frozen v6 source/dependency evidence changed')
    verified = load_iteration('v6', root)
    if not verified.get('available') or verified['summary_sha256'] != evidence[str(root/'report/summary.json')]:
        raise ValueError('Three-round request means/raw trial manifests differ')
    limits = load(root/'limits/summary.json', evidence); hardware = load(root/'hardware.json', evidence)
    if (not limits.get('passed') or limits.get('source_sha256') != sha_file(Path(__file__).with_name('cpu_limit_report.py'))
            or limits['hardware'] != hardware): raise ValueError('Limits source/hardware differs')
    for name, expected in limits['outputs'].items():
        if sha_file(root/'limits'/name) != expected: raise ValueError('Limits output SHA differs')
    for path, expected in limits['inputs'].items():
        if sha_file(path) != expected: raise ValueError('Limits input SHA differs')
    beta, empirical = rate(hardware), limits['empirical_reference_bytes_per_second']
    from .cpu_borrow_replay import verified_binding, completed
    if not completed(verified_binding()): raise ValueError('Sealed reused80000-event CPU proof differs')
    quality = load(QUALITY/'summary.json', evidence); load(QUALITY/'release_complete.json', evidence)
    q = quality['results']['request_equal_layer_equal']
    quality_ref = {'source': str(QUALITY), 'reused': True, 'events': quality['events'], 'main_events': quality['main_events'],
                   'recall': q['b_recall'], 'exact': q['b_exact'], 'v6_replayed_80000_events': False}
    cap = capacity(system['setup_evidence'], evidence)
    declared = config['parent_evidence']['capacity']
    payload_ok = cap['equal'] and all(declared[k] == 0 for k in ('added_gpu_tensor_bytes', 'added_pinned_tensor_bytes', 'added_history_bytes'))
    paired = system['paired']; flags = recommend(paired['specialized_minus_reference']['actual_trial_wall_ms']['95ci'],
                                               paired['demand_opt_minus_demand']['actual_trial_wall_ms']['95ci'], payload_ok)
    rows = []
    for group in system['groups']:
        row = {'arm': group['arm'], 'method': LABELS[group['arm']], **{k: group[k] for k in METRICS}}
        row.update(physical_h2d_bound_ms=reference(group['total_h2d_bytes'], beta),
                   empirical_h2d_reference_ms=reference(group['total_h2d_bytes'], empirical))
        rows.append(row)
    return {'passed': True, 'at': now(), 'identity': config['identity'], 'evidence': evidence, 'groups': rows,
        'paired': paired, 'recommendation': flags, 'capacity': cap, 'quality_reference': quality_ref,
        'raw_request_manifest_sha256': verified['raw_manifest_sha256'], 'raw_trial_count': verified['raw_trial_receipts_checked'],
        'raw_event_hash_count': verified['raw_event_hashes_checked'], 'line_rate_bytes_per_second': beta,
        'empirical_reference_bytes_per_second': empirical, 'references': limits['references'],
        'timing_scope': 'CPU ID/request endpoints unchanged. Old/new gpu_stream_ms brackets differ; no DMA bandwidth improvement inferred.'}


def report():
    from .cpu_completion_iteration import ROOT, space
    value = assemble(); space(1 << 20); out = ROOT/'final_report'; out.mkdir(parents=True, exist_ok=True)
    with (out/'main.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(value['groups'][0])); writer.writeheader(); writer.writerows(value['groups'])
    lines = ['# 完成Event3→2最终对照', '', '本轮同环境5题各3轮、60次正式请求及12次释放均已核验；原生路由、生成和CPU预测一致。', '',
        '| 方法 | 完整请求ms | decode ms/Token | CPU ID mean/P95 ms | CPU RSS/PSS GiB | GPU allocated/reserved GiB | GPU采样峰值GB | 专家H2D GB | 物理界/经验参照ms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in value['groups']:
        ready = '无预测' if r['id_ready_ms_event_mean'] is None else f"{r['id_ready_ms_event_mean']:.3f}/{r['id_ready_ms_p95']:.3f}"
        lines.append(f"| {r['method']} | {r['actual_trial_wall_ms']:.2f} | {r['decode_ms_token']:.3f} | {ready} | {r['cpu_rss_bytes']/(1<<30):.3f}/{r['cpu_pss_bytes']/(1<<30):.3f} | {r['gpu_allocated_bytes']/(1<<30):.3f}/{r['gpu_reserved_bytes']/(1<<30):.3f} | {r['sampled_gpu_peak_bytes']/1e9:.3f} | {r['total_h2d_bytes']/1e9:.3f} | {r['physical_h2d_bound_ms']:.2f}/{r['empirical_h2d_reference_ms']:.2f} |")
    for name in ('specialized_minus_reference', 'demand_opt_minus_demand', 'specialized_minus_demand_opt'):
        d = value['paired'][name]['actual_trial_wall_ms']
        lines += ['', f"{name}：{d['mean']:+.2f}ms，2000次请求配对95%区间[{d['95ci'][0]:+.2f},{d['95ci'][1]:+.2f}]ms。"]
    flags = value['recommendation']; q = value['quality_reference']
    lines += ['', 'CPU后台建议：'+('可考虑Event3→2候选；仅建议，不修改runtime。' if flags['suggest_background_variant'] else '保留v5 CPU后台参考，尚无满足条件的显著收益。'),
        'LRU建议：'+('可考虑Event3→2候选；仅建议，不修改runtime。' if flags['suggest_lru_variant'] else '保留v5 LRU参考，尚无满足条件的显著收益。'),
        f"复用旧50题/{q['events']}事件CPU精确回放收据，主集Recall@6 {100*q['recall']:.5f}%，完整命中{100*q['exact']:.5f}%；v5和v6未改预测数学，v6未重测80000事件。",
        'GPU/pinned payload按每组实际setup核对；同一history来源/初始化和冻结源未增加Tensor/history缓冲是source-controlled invariant，没有新测history unique-storage字节。峰值及总RSS实测另列，不以不增payload替代内存实测。',
        '每组按本轮实际专家H2D字节分别重算B/31.507692GB/s物理乐观界与旧实测经验参照；它们不是可达请求目标。新旧gpu_stream_ms括号已改变，局部差值不证明DMA带宽提高。不把旧8步GPU窗口外推64步。', '',
        f"依据：[CUDA pinned文档]({value['references']['cuda_pinned']})、[PCI-SIG Gen4速率]({value['references']['pcisig_gen4_rate']})。",
        '', '复现：`python3 -m moe_am.cpu_completion_iteration run`；汇总：`python3 -m moe_am.cpu_completion_final_report`。所有结论限于本机固定请求条件。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); value['outputs'] = {p.name: sha_file(p) for p in (out/'main.csv', out/'summary.md')}
    atomic_json(out/'summary.json', value); return value


if __name__ == '__main__':
    import json
    print(json.dumps(report(), ensure_ascii=False))
