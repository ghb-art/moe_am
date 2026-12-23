"""Receipt-verified24GB rerun of selected LRU and incremental CPU prefetch.

Reuse the frozen13GB reporting mathematics and count definitions. This
module changes only the explicitly frozen capacity checks and reporting
namespace; no old setup/measurement is rewritten to pass a legacy check.
"""
from contextlib import contextmanager
import gzip
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, now, read_json, sha_file
from . import cpu_incremental_timing_report as reference
from . import cpu_cache_report as cache
from . import cpu_overlap_report as helpers
from .cpu_incremental_24g_capacity import LIMIT, SLOTS, EXPERT_BYTES

ROOT = Path('/opt/moe/data/results/deepseek_cpu_incremental_timing_24g_v1')
ARMS, MODES, LABELS = reference.ARMS, reference.MODES, reference.LABELS
COMPARISONS = reference.COMPARISONS
COUNT_KEYS, OPTIONAL_KEYS = reference.COUNT_KEYS, reference.OPTIONAL_KEYS
transfer_counts, totals = reference.transfer_counts, reference.totals
whole_campaign, namespace = reference.whole_campaign, reference.namespace


def _campaign():
    from . import cpu_incremental_24g
    return cpu_incremental_24g


def load_trial(marker, setup, identity, mode, rnd):
    """Original receipt and measurement checks with explicit24GB capacity."""
    proof = read_json(marker)
    path, events = marker.parent/'trial.json', marker.parent/'events.json.gz'
    if (proof.get('passed') is not True or proof.get('identity') != identity
            or sha_file(path) != proof.get('trial_sha256')
            or sha_file(events) != proof.get('events_sha256')):
        raise ValueError('Timing trial identity or output SHA differs: '+str(marker))
    row = read_json(path)
    if row.get('mode') != mode or row.get('request_id') != proof.get('id'):
        raise ValueError('Timing trial coordinates differ')
    row = dict(row, round=rnd)
    with gzip.open(events, 'rt') as stream: detail = json.load(stream)
    predictions, gates, transfers = (detail[key] for key in
                                    ('prediction_events', 'gate_events', 'transfers'))
    if type(row['decode_steps']) is not int or row['decode_steps'] < 1:
        raise ValueError('A measured request must contain real decode')
    expected = row['decode_steps']*25 if mode != 'demand' else 0
    if len(predictions) != expected or len(gates) != expected:
        raise ValueError('Prediction event coverage differs')
    for key in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
        if not row.get(key): raise ValueError('Missing native result '+key)
    if len(row['generated_token_ids']) != row['decode_steps']+1:
        raise ValueError('Generated/decode count differs')
    samples = {}
    for name, left in (('id_ready_ms', 'enqueued_ns'), ('worker_ms', 'worker_started_ns')):
        values = [(event['cpu_result_ready_ns']-event[left])/1e6 for event in predictions]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError('Invalid CPU-ready timing interval')
        samples[name] = values
    samples['queue_ms'] = [event['queue_wait_ns']/1e6 for event in predictions]
    row['late_fraction'] = (sum(bool(event['deadline_passed']) for event in gates)/len(gates)
                            if gates else None)
    allocation = setup['allocation']
    slots, payload = allocation['gpu_slot_count'], allocation['gpu_slot_payload_bytes']
    if (type(slots) is not int or slots != SLOTS or type(payload) is not int
            or payload != SLOTS*EXPERT_BYTES or payload % slots):
        raise ValueError('Frozen24GB expert slot capacity differs')
    if any(t['kind'] not in ('demand', 'prefetch') or t['phase'] not in ('decode', 'prefill')
           for t in transfers):
        raise ValueError('Unknown transfer classification')
    decode = [t for t in transfers if t['phase'] == 'decode']
    prefill = [t for t in transfers if t['phase'] == 'prefill']
    row.update(decode_ms_token=row['decode_ms']/row['decode_steps'],
        decode_h2d_count=len(decode), decode_demand_copies=sum(t['kind'] == 'demand' for t in decode),
        decode_prefetch_copies=sum(t['kind'] == 'prefetch' for t in decode),
        decode_h2d_bytes=len(decode)*EXPERT_BYTES, prefill_h2d_count=len(prefill),
        prefill_h2d_bytes=len(prefill)*EXPERT_BYTES, total_h2d_count=len(transfers),
        total_h2d_bytes=len(transfers)*EXPERT_BYTES,
        decode_h2d_stream_ms=sum(t['gpu_stream_ms'] for t in decode),
        decode_acquire_wall_ms=sum(t['acquire_wall_ns'] for t in detail['demand_events']
                                   if t['phase'] == 'decode')/1e6,
        pinned_expert_payload_bytes=setup['pinned_expert_bytes'],
        pinned_input_payload_bytes=setup['pinned_snapshot_bytes'],
        gpu_input_payload_bytes=setup['gpu_snapshot_bytes'])
    row['decode_acquire_ms_token'] = row['decode_acquire_wall_ms']/row['decode_steps']
    cache.metrics._finite(row, (*cache.metrics.MEAN_KEYS, *cache.metrics.PEAK_KEYS))
    if row['sampled_gpu_peak_bytes'] >= LIMIT:
        raise ValueError('Measured24GB GPU sampling target exceeded')
    return row, samples, {'trial': str(path), 'trial_sha256': proof['trial_sha256'],
                         'events': str(events), 'events_sha256': proof['events_sha256']}


@contextmanager
def loader_namespace():
    previous = cache.metrics._load_trial
    cache.metrics._load_trial = load_trial
    try:
        yield
    finally:
        cache.metrics._load_trial = previous


def collect(root=ROOT):
    root = Path(root)
    config_path = root/'run_config.json'
    if config_path.exists():
        config = read_json(config_path)
        if config.get('sample_limit') != LIMIT or config.get('slots') != SLOTS:
            raise ValueError('Frozen24GB reporting configuration differs')
    with loader_namespace():
        return reference.collect(root)


def report(root=ROOT):
    root = Path(root)
    data = collect(root)
    campaign = _campaign()
    campaign.space(2 << 20)
    out = root/'report'
    out.mkdir(parents=True, exist_ok=True)
    if not data['complete']:
        result = {'passed': False, 'complete': False, 'missing': data['missing'],
                  'sealed_trial_count': data.get('sealed_trial_count', 0), 'at': now()}
        atomic_json(out/'summary.json', result)
        (out/'summary.md').write_text('# 增量输入后台预取与按需LRU\n\n30次正式请求及6组资源释放尚未完成，未发布部分性能均值。\n')
        return result
    proof = campaign.accuracy_evidence()
    with namespace():
        requests, groups, paired = cache.aggregate(data)
    left = {r['request_id']: r for r in requests if r['arm'] == 'incremental'}
    right = {r['request_id']: r for r in requests if r['arm'] == 'demand'}
    for key in ('total_h2d_count', 'total_h2d_bytes', 'prefill_h2d_count',
                'prefill_h2d_bytes', 'decode_h2d_bytes', *COUNT_KEYS):
        delta = [left[rid][key]-right[rid][key] for rid in data['request_ids']]
        paired['incremental_minus_demand'][key] = {'mean': statistics.mean(delta),
                                                   '95ci': cache.metrics.paired_ci(delta)}
    transfer_totals = totals(data)
    wall = whole_campaign(root, data)
    delta = paired['incremental_minus_demand']['actual_trial_wall_ms']
    result = {'passed': True, 'complete': True, 'identity': data['identity'],
        'config_sha256': data['config_sha256'], 'requests': 5, 'rounds': 3, 'trials': 30,
        'request_runs_per_method': 15, 'release_groups': 6, 'groups': groups, 'paired': paired,
        'physical_transfer_totals': transfer_totals, 'whole_campaign': wall,
        'accuracy_evidence': proof, 'verified': data['verified'], 'setup_evidence': data['setups'],
        'release_receipts': data['release_receipts'],
        'native_generation_and_routing_equal': True,
        'incremental_predictions_equal_sealed_cpu_reference': True,
        'actual_incremental_d2h_verified': True,
        'faster_than_fair_lru_with_ci': delta['95ci'][1] < 0,
        'count_definition': 'One complete expert H2D record is one copy; two parameter-tensor CUDA copies are not counted as two experts.',
        'mean_scope': 'Average three rounds within each request, then five requests equally. Totals separately sum all15 request runs per method.',
        'timing_scope': 'actual_trial_wall_ms is live.run through actual return including finally cleanup. request_ms/text_ready/tail/decode remain separate. CPU ID-ready includes input transfer, queue and prediction.',
        'd2h_prepare_scope': 'Incremental d2h_outer_prepare_ms uses measured d2h_prepare_wall_ns; the bypassed legacy outer counter is not used. The prepare boundary ends before CPU real-z reconstruction, which remains inside ID-ready and actual request wall.',
        'memory_limit_scope': f'{LIMIT}-byte sampled target,{SLOTS} slots; not instantaneous hard isolation.',
        'capacity': {'sampled_target_bytes': LIMIT, 'expert_slots': SLOTS,
                     'expert_payload_bytes': SLOTS*EXPERT_BYTES, 'expert_bytes': EXPERT_BYTES},
        'source_sha256': sha_file(__file__),
        'reused_report_source_sha256': sha_file(reference.__file__), 'at': now()}
    helpers._csv(out/'summary.csv', groups)
    helpers._csv(out/'by_request.csv', requests)
    helpers._csv(out/'trials.csv', data['trials'])
    helpers._csv(out/'expert_transfer_totals.csv', transfer_totals)
    helpers._csv(out/'expert_transfer_counts_by_trial.csv', data['transfer_rows'])
    helpers._csv(out/'expert_transfer_counts_by_layer.csv', data['layer_rows'])
    helpers._csv(out/'setup.csv', data['setups'])
    atomic_json(out/'whole_campaign.json', wall)
    lines = ['# 增量输入后台预取与按需LRU：完整请求及专家搬运', '',
        f'固定同一5条GSM8K，每方法各3轮，共30次正式请求。各请求先平均三轮，再对5题等权。两方法使用相同{SLOTS}槽、pinned专家及原生模型计算；GPU目标为{LIMIT:,}字节采样上限。预取输入为53向量/Token，真实z在CPU按两次BF16加法重建。', '',
        '| 方法 | 完整调用墙钟ms | 原request_ms | prefill ms | decode ms/Token | 尾排空ms | 每请求prefill搬运 | 每请求decode按需/预取 | 每请求总搬运 | H2D GB/请求 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in groups:
        lines.append(f"| {LABELS[row['arm']]} | {row['actual_trial_wall_ms']:.2f} | {row['request_ms']:.2f} | {row['prefill_ms']:.2f} | {row['decode_ms_token']:.3f} | {row['tail_drain_ms']:.3f} | {row['prefill_h2d_count']:.2f} | {row['decode_demand_copies']:.2f}/{row['decode_prefetch_copies']:.2f} | {row['total_h2d_count']:.2f} | {row['total_h2d_bytes']/1e9:.3f} |")
    lines += ['', f"增量后台预取−按需LRU：完整调用墙钟{delta['mean']:+.2f}ms，2000次请求级配对bootstrap95%区间[{delta['95ci'][0]:+.2f},{delta['95ci'][1]:+.2f}]ms。",
        '本轮支持增量后台预取快于按需LRU。' if result['faster_than_fair_lru_with_ci'] else '本轮未证明增量后台预取快于按需LRU。', '',
        '上表搬运次数为每次完整请求的三轮／五题等权均值，允许小数。下面另列每方法15次真实运行的物理总次数，不与50题准确率回放混合。', '',
        '| 方法：15次运行合计 | prefill按需/预取 | decode按需/预取 | 专家搬运总次数 | 总H2D GB | 不同(层,专家)数 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in transfer_totals:
        lines.append(f"| {LABELS[row['arm']]} | {row['prefill_demand_copies']}/{row['prefill_prefetch_copies']} | {row['decode_demand_copies']}/{row['decode_prefetch_copies']} | {row['total_h2d_count']} | {row['total_h2d_bytes']/1e9:.3f} | {row['total_unique_experts_across_all_runs']} |")
    lines += ['', f"30次正式请求调用墙钟合计{wall['formal_request_call_wall_ms_sum']/1000:.3f}秒；6个worker的连续段（含预热）合计{wall['worker_continuous_including_warmup_ms_sum']/1000:.3f}秒。模型加载合计{wall['model_load_seconds_sum']:.3f}秒，历史及其余setup合计{wall['history_setup_seconds_sum']:.3f}秒；这些边界分别记录，不简单相加冒充整轮墙钟。",
        'whole_campaign.json保存报告时的控制器时钟快照；报告进程退出后，控制器将最终整轮墙钟写入根目录campaign_clock.json与campaign_complete.json。平台等待未单独测量时保留为空，不能用请求耗时之和替代整轮墙钟。', '',
        '搬运次数按一个完整专家计数；一个专家内部两个权重张量的复制不翻倍。按prefill/decode、请求、层分别保存次数、字节和不同专家数。实际原生路由、生成Token与停止原因跨方法／轮次一致；后台预测与封存CPU参考一致。',
        '入口ready/inflight只描述CPU获取时缓存状态，不等同GPU实际停顿。正确预取通常把必要搬运提前，不能把按需次数下降直接写成同等总搬运下降；错误目标预取也不等同永远未被后续Token使用。',
        '增量版D2H准备采用新函数实际测得的d2h_prepare_wall_ns；被绕过的旧outer探针0不算实测。该准备边界止于CPU z重建之前；重建成本仍包含在完整ID-ready及请求墙钟中。',
        'CPU ID-ready、D2H准备、需求获取、H2D事件区间可能重叠，不把分项相加解释端到端差值。24GB为十进制采样目标，不是瞬时硬隔离。此次未重新运行50题准确率，复用此前80,000事件逐位等价收据。旧13GB数据仅作历史参考，不与本轮配对或池化。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'summary.json', result)
    outputs = ('summary.md', 'summary.json', 'summary.csv', 'by_request.csv', 'trials.csv',
               'expert_transfer_totals.csv', 'expert_transfer_counts_by_trial.csv',
               'expert_transfer_counts_by_layer.csv', 'setup.csv', 'whole_campaign.json')
    atomic_json(out/'publication.json', {'passed': True, 'identity': data['identity'],
        'outputs': {name: sha_file(out/name) for name in outputs}, 'at': now()})
    return result
