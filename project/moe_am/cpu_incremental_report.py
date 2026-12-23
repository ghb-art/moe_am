"""Publish the bounded incremental-input correctness experiment, no timing claim."""
import gzip
import json
from pathlib import Path

from .common import atomic_json, digest, now, read_json, sha_file
from . import cpu_incremental_iteration as campaign


def _accuracy(root, config):
    from .gamma_async_accuracy import request_key
    from .cpu_incremental_accuracy import _read_rows
    accuracy, actor = read_json(root/'accuracy/summary.json'), read_json(root/'async_replay/complete.json')
    if (accuracy.get('passed') is not True or accuracy.get('identity') != config['identity']
            or accuracy.get('requests') != 50 or accuracy.get('events') != 80000
            or accuracy.get('main_events') != 78750 or accuracy.get('cold_start_events') != 1250
            or accuracy.get('mismatch_events') != 0 or accuracy.get('residual_bit_mismatches') != 0
            or actor.get('passed') is not True or actor.get('identity') != config['identity']
            or actor.get('requests') != 50 or actor.get('events') != 80000
            or actor.get('mismatch_events') != 0 or actor.get('residual_bit_mismatches') != 0
            or actor.get('serial_summary_sha256') != sha_file(root/'accuracy/summary.json')
            or set(accuracy['request_receipts']) != set(actor['request_receipts'])):
        raise ValueError('Complete80,000-event serial and actual-actor evidence required')
    proofs = []
    for rid, wanted in sorted(accuracy['request_receipts'].items()):
        key = request_key(rid); serial_folder = root/'accuracy/requests'/key
        actor_folder = root/'async_replay'/key
        if (sha_file(serial_folder/'complete.json') != wanted
                or sha_file(actor_folder/'complete.json') != actor['request_receipts'][rid]):
            raise ValueError('Accuracy request receipt changed')
        rows = _read_rows(serial_folder, config['identity'], rid)
        for row in rows:
            if (row['true_z_sha256'] != row['rebuilt_z_sha256']
                    or row['baseline_state_sha256'] != row['incremental_state_sha256']
                    or row['baseline_candidate'] != row['incremental_candidate']
                    or row['baseline_fallback'] != row['incremental_fallback']
                    or row['baseline_ids'] != row['incremental_ids']):
                raise ValueError('Sealed incremental event is not exactly equal')
        afile = actor_folder/'events.jsonl.gz'; ar = read_json(actor_folder/'complete.json')
        if (ar.get('serial_events_sha256') != sha_file(serial_folder/'events.jsonl.gz')
                or ar.get('identity') != config['identity'] or ar.get('passed') is not True
                or ar.get('mismatch_events') != 0 or sha_file(afile) != ar.get('events_sha256')):
            raise ValueError('Actual-actor request proof differs')
        expected = {(r['decode_step'], r['target_layer']): r for r in rows}
        with gzip.open(afile, 'rt') as stream:
            actual = [json.loads(line) for line in stream]
        if len(actual) != 1600 or len({(r['step'], r['layer']) for r in actual}) != 1600:
            raise ValueError('Actual-actor delivered grid differs')
        for row in actual:
            ref = expected[row['step'], row['layer']]
            if (row['state_sha256'] != ref['incremental_state_sha256']
                    or row['rebuilt_z_sha256'] != ref['true_z_sha256']
                    or row['ids'] != ref['incremental_ids']
                    or row['candidate'] != ref['incremental_candidate']
                    or row['fallback_reason'] != ref['incremental_fallback']):
                raise ValueError('Actual-actor delivered result differs')
        proofs.append({'request_id': rid, 'serial_receipt_sha256': wanted,
                       'actor_receipt_sha256': actor['request_receipts'][rid]})
    return accuracy, actor, proofs


def _smoke(root, config):
    base = root/'specialized/smoke/background/0'
    group, release = read_json(base/'complete.json'), read_json(base/'release_complete.json')
    identity = digest({'identity': config['identity'], 'arm': 'specialized',
                       'stage': 'smoke', 'mode': 'background', 'round': 0})
    if (group.get('passed') is not True or group.get('identity') != identity
            or group.get('requests') != 2 or group.get('resources_closed') is not True
            or release.get('passed') is not True or release.get('identity') != identity
            or release.get('report_sha256') != sha_file(base/'complete.json')):
        raise ValueError('Two true-model smoke requests and release must pass')
    attempt = Path(release['attempt'])
    outer, freed = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
    if (outer.get('passed') is not True or outer.get('exit_code') != 0
            or freed.get('released') is not True or freed.get('gpu_release', {}).get('verified') is not True
            or not outer.get('container_id') or outer['container_id'] != freed.get('container_id')):
        raise ValueError('True-model smoke container exit/release not verified')
    markers, rows = sorted(base.glob('*/complete.json')), []
    if len(markers) != 2:
        raise ValueError('Exactly two committed model smoke requests required')
    for marker in markers:
        receipt = read_json(marker); path = marker.parent/'trial.json'; events = marker.parent/'events.json.gz'
        if (receipt.get('passed') is not True or receipt.get('identity') != identity
                or receipt.get('trial_sha256') != sha_file(path)
                or receipt.get('events_sha256') != sha_file(events)):
            raise ValueError('Smoke request files changed')
        trial = read_json(path); inputs = trial['queue']['inputs']; steps = trial['decode_steps']
        if (trial['request_id'] != receipt['id'] or steps != 8 or trial['audit_checks'] != 25*steps
                or trial.get('execution_arm') != 'specialized'
                or trial['queue'].get('residual_audit_events') != 25*steps
                or inputs['d2h_logical_vectors'] != 53*steps or inputs['d2h_copy_calls'] != 26*steps
                or inputs['d2h_input_bytes'] != 53*4096*steps
                or inputs['pinned_bytes'] != 20_185_088 or trial['sampled_gpu_peak_bytes'] > 13_000_000_000):
            raise ValueError('True incremental D2H/audit/capacity differs')
        counts = trial['native_expert_stats']
        if (counts['native_decode_calls'] != 26*steps or counts['native_expert_calls'] != 156*steps
                or counts['unsupported_decode_calls'] != 0 or counts['other_fallback_calls'] != 0):
            raise ValueError('Smoke native expert dispatch differs')
        rows.append({'request_id': trial['request_id'], 'decode_steps': steps,
            'prediction_audits': trial['audit_checks'], 'd2h_vectors': inputs['d2h_logical_vectors'],
            'real_reconstructed_residual_audits': trial['queue']['residual_audit_events'],
            'd2h_copy_calls': inputs['d2h_copy_calls'], 'actual_d2h_input_bytes': 53*4096*steps,
            'old_d2h_input_bytes': 77*4096*steps,
            'sampled_gpu_peak_bytes': trial['sampled_gpu_peak_bytes'],
            'pinned_input_capacity_bytes': inputs['pinned_bytes'],
            'trial_sha256': receipt['trial_sha256'], 'events_sha256': receipt['events_sha256']})
    setup = read_json(base/'setup.json')
    allocation = setup['allocation']
    if (allocation['gpu_slot_count'] != 256 or allocation['gpu_slot_payload_bytes'] != 4_429_185_024
            or setup['gpu_snapshot_bytes'] != 20_185_088
            or setup['pinned_snapshot_bytes'] != 20_185_088):
        raise ValueError('Existing expert/input capacity changed')
    return {'passed': True, 'requests': 2, 'decode_steps': 16, 'predictions': 400,
        'real_reconstructed_residual_audits': 400,
        'trials': rows, 'release_sha256': sha_file(base/'release_complete.json'),
        'group_sha256': sha_file(base/'complete.json'), 'setup_sha256': sha_file(base/'setup.json'),
        'slot_count': 256, 'slot_payload_bytes': 4_429_185_024,
        'gpu_snapshot_capacity_bytes': 20_185_088, 'pinned_input_capacity_bytes': 20_185_088,
        'pinned_expert_bytes': setup['pinned_expert_bytes'],
        'scope': 'Two requests, eight real decode each; all400 reconstructed real residuals compared bitwise to verified native traces, plus native branches/routes/generated IDs and prediction audits.'}


def report(root=campaign.ROOT):
    from .cpu_overlap_report import _csv
    root = Path(root); config = read_json(root/'run_config.json')
    accuracy, actor, proofs = _accuracy(root, config)
    smoke = _smoke(root, config)
    results = accuracy['results']; main, cold = results['main'], results['cold_start']
    traffic = {'old_vectors_per_token': 77, 'new_vectors_per_token': 53,
        'old_input_bytes_per_token': 315_392, 'new_input_bytes_per_token': 217_088,
        'saved_bytes_per_token': 98_304, 'saved_fraction': 24/77,
        'saved_bytes_per_64_decode': 6_291_456, 'copy_calls_per_token': 26,
        'physical_gpu_snapshot_capacity_bytes': 20_185_088,
        'physical_pinned_input_capacity_bytes': 20_185_088,
        'capacity_policy': 'Reuse existing capacity; less transferred data does not imply smaller allocation.'}
    summary = {'passed': True, 'complete': True, 'identity': config['identity'],
        'config_sha256': sha_file(root/'run_config.json'), 'requests': 50, 'events': 80000,
        'main_events': 78750, 'cold_start_events': 1250,
        'accuracy': results, 'residual_bit_mismatches': 0, 'candidate_differences': 0,
        'fallback_differences': 0, 'prediction_state_differences': 0, 'ordered_top6_differences': 0,
        'serial_summary_sha256': sha_file(root/'accuracy/summary.json'),
        'actor_summary_sha256': sha_file(root/'async_replay/complete.json'),
        'request_proofs': proofs, 'real_d2h_smoke': smoke, 'input_traffic': traffic,
        'accuracy_unchanged': True, 'latency_measured': False,
        'latency_limitation': 'No paired full-request timing in this accuracy-only campaign. D2H byte saving is not a measured speedup.',
        'at': now()}
    out = root/'report'; campaign.space(2 << 20); out.mkdir(parents=True, exist_ok=True)
    table = []
    for scope, block in (('main', main), ('cold_start', cold)):
        for method in ('baseline', 'incremental'):
            table.append({'scope': scope, 'method': method, 'events': block['events'],
                'recall_at_6': block[method+'_recall'], 'full_set_hit': block[method+'_exact'],
                'fallback_rate': block[method+'_fallback']})
    _csv(out/'accuracy_summary.csv', table)
    _csv(out/'real_d2h_smoke.csv', smoke['trials'])
    lines = ['# CPU增量重建真实残差：准确率验证', '',
        '固定现有DeepSeek-V2-Lite与50条GSM8K真实轨迹，保留提前一层联合检索和gamma-only路由。',
        '每个Token只传第一份真实z1；后续收到真实m/a后，在CPU逐次执行BF16(BF16(z+m)+a)。预测分支不进入真实累计状态。', '',
        '基线复用已有封存的一层CPU逐事件结果；本轮新跑50条/80,000事件增量回放，另跑实际FIFO actor的50条/80,000事件CPU-ready验证。',
        '全部真实残差逐位一致，历史候选、回退、预测残差SHA及有序Top-6均无差异。Actor验证本身不包含D2H；真实D2H由下面的模型smoke单独覆盖。', '',
        '| 数据范围 | 原传z方式 Recall@6 | CPU重建 Recall@6 | 原完整集合命中 | 重建完整集合命中 |',
        '|---|---:|---:|---:|---:|']
    for label, block in (('主集：78,750事件', main), ('首decode：1,250事件', cold)):
        lines.append(f"| {label} | {100*block['baseline_recall']:.6f}% | {100*block['incremental_recall']:.6f}% | {100*block['baseline_exact']:.6f}% | {100*block['incremental_exact']:.6f}% |")
    delta = main['incremental_minus_baseline']
    lines += ['', f"主集Recall差值{100*delta['recall']['mean']:+.6f}个百分点，2,000次请求级配对bootstrap95%区间[{100*delta['recall']['95ci'][0]:+.6f},{100*delta['recall']['95ci'][1]:+.6f}]；完整集合命中率差值及区间同样保存于summary.json。",
        '', '真实模型smoke完成两条请求、各8次真实decode，共400次预测；400个CPU重建真实残差均与已核验原生轨迹逐位相同。输入D2H实际每Token为53个向量，原来为77个；每Token仍26次复制调用。原生分支、路由、生成和停止规则通过worker核验，资源释放已确认。', '',
        '| 每decode Token | 原输入 | 增量输入 |', '|---|---:|---:|',
        '| BF16向量数 | 77 | 53 |', '| D2H字节 | 315,392 | 217,088 |',
        '| 数据量 | 308KiB | 212KiB |', '',
        '每Token少传96KiB（31.17%），64步少传6MiB。GPU快照与CPU pinned输入仍复用原20,185,088字节容量，专家仍256槽；未借机扩大历史或专家缓存。', '',
        '本轮仅验证准确率与真实传输路径，没有重新开展配对性能计时，不能把31.17%的输入字节减少称为相同比例的预测或请求提速。', '',
        '逐层结果在accuracy/quality_by_layer.csv；逐事件候选、Top-6、真实与重建残差SHA在accuracy/requests与async_replay中，原始轨迹只读引用。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'summary.json', summary)
    files = ('summary.md', 'summary.json', 'accuracy_summary.csv', 'real_d2h_smoke.csv')
    atomic_json(out/'publication.json', {'passed': True, 'identity': config['identity'],
        'outputs': {name: sha_file(out/name) for name in files}, 'at': now()})
    return summary
