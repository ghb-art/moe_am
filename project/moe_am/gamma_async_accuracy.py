"""Fixed-state paired GPU router audit for gamma-only LocalFirst.

This worker never loads the language model, reselects a history row, or
modifies a true model output.  It runs only under the caller's existing GPU
business lease.  The full CPU/GPU retrieval experiment is a separate stage.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import uuid

from .common import atomic_json, check_lease, now, read_json, sha_file
from .five_core_gate_boundary import _events, _state_sha, event_key, reconstruct_state
from .local_first_rms_ab_v1 import LAYERS, REVISION, _ids, route_pair, summarize

SOURCE = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
CPU = Path('/opt/moe/data/results/local_first_rms_ab_v1')
CPU_ACCEPTED = Path('/opt/moe/data/execution/local_first_rms_ab_v1/accepted.json')
RESULT = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')


def request_key(request_id):
    if not isinstance(request_id, str) or not request_id:
        raise ValueError('Invalid request identity')
    return hashlib.sha256(request_id.encode()).hexdigest()[:24]


def validate_job(job):
    if (not isinstance(job, dict) or job.get('stage') != 'fixed_gpu'
            or job.get('model_revision') != REVISION or job.get('gpu') is not True
            or not job.get('lease_path') or not job.get('identity')
            or Path(job.get('output_dir', '')).resolve() != RESULT
            or RESULT.is_symlink()):
        raise ValueError('Expected a guarded fixed-state GPU audit job')
    return True


def paired_event(saved, cpu, rid, state_sha):
    """Validate the sealed source before using either prediction as evidence."""
    t, layer, stage = event_key(saved)
    if (saved.get('method') != 'local_first' or stage != 'first'
            or saved.get('request_id') != rid or saved.get('dataset') != 'gsm8k'
            or saved.get('scope') != ('cold_start' if t == 0 else 'main')
            or cpu.get('request_id') != rid or cpu.get('decode_step') != t
            or cpu.get('target_layer') != layer or cpu.get('scope') != saved['scope']
            or cpu.get('candidate') != saved.get('candidate')
            or cpu.get('fallback_reason') != saved.get('fallback_reason')
            or cpu.get('state_sha256') != saved.get('predicted_state_sha256')
            or state_sha != saved.get('predicted_state_sha256')
            or set(cpu.get('a_ids', [])) != set(saved.get('predicted_experts', []))
            or set(cpu.get('truth_ids', [])) != set(saved.get('native_selected_experts', []))):
        raise ValueError('Prior CPU/GPU source event or prediction state differs')
    for field in ('a_ids', 'b_ids', 'truth_ids'):
        values = cpu.get(field)
        if (not isinstance(values, list) or len(values) != 6 or len(set(values)) != 6
                or any(type(x) is not int or not 0 <= x < 64 for x in values)):
            raise ValueError('Prior event does not contain valid native Top-6')
    return t, layer


def _checked(path, expected=None):
    path = Path(path)
    if (path.is_symlink() or not path.is_file()
            or expected is not None and sha_file(path) != expected):
        raise ValueError('Missing, unsafe or changed source: '+str(path))
    return path


def _prior():
    config = _checked(SOURCE/'run_config.json')
    manifest_path = _checked(SOURCE/'source_manifest.json')
    accuracy = read_json(_checked(SOURCE/'accuracy.complete.json'))
    evaluation_path = _checked(SOURCE/'evaluation/complete.json', accuracy.get('evaluation_sha256'))
    evaluation, manifest = read_json(evaluation_path), read_json(manifest_path)
    accepted = read_json(_checked(CPU_ACCEPTED))
    cpu_summary_path = _checked(CPU/'summary.json', accepted.get('summary_sha256'))
    cpu_events_path = _checked(CPU/'events.jsonl.gz', accepted.get('events_sha256'))
    cpu_summary = read_json(cpu_summary_path)
    if (manifest.get('passed') is not True or manifest.get('model_revision') != REVISION
            or len(manifest.get('traces', [])) != 50 or accuracy.get('passed') is not True
            or evaluation.get('passed') is not True or evaluation.get('requests_per_method') != 50
            or evaluation.get('binding', {}).get('source_manifest_sha256') != sha_file(manifest_path)
            or evaluation.get('binding', {}).get('run_config_sha256') != sha_file(config)
            or accepted.get('passed') is not True or accepted.get('gpu') is not False
            or cpu_summary.get('passed') is not True or cpu_summary.get('device') != 'cpu'
            or cpu_summary.get('a_validated_events') != 80000
            or cpu_summary.get('source_manifest_sha256') != sha_file(manifest_path)
            or cpu_summary.get('evaluation_sha256') != sha_file(evaluation_path)):
        raise ValueError('Required 50-request LocalFirst/CPU A-B evidence is not sealed')
    return manifest, evaluation, cpu_events_path, {
        'manifest_sha256': sha_file(manifest_path), 'config_sha256': sha_file(config),
        'evaluation_sha256': sha_file(evaluation_path),
        'cpu_accepted_sha256': sha_file(CPU_ACCEPTED),
        'cpu_summary_sha256': sha_file(cpu_summary_path),
        'cpu_events_sha256': sha_file(cpu_events_path),
    }


def _cpu_rows(path, request_ids):
    result = {}
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            rid = row.get('request_id'); key = (rid, row.get('decode_step'), row.get('target_layer'))
            if rid not in request_ids or key in result:
                raise ValueError('CPU reference has unknown or duplicate event')
            result[key] = row
    if len(result) != 80000:
        raise ValueError('CPU reference does not contain 80000 events')
    return result


def _validate_trace(item, tensors):
    import torch
    n = item['n_decode']
    for name, shape in (('a', (n, 27, 2048)), ('ffn', (n, 27, 2048)),
                        ('router_residual', (n, 26, 2048))):
        if tensors[name].dtype != torch.bfloat16 or tuple(tensors[name].shape) != shape:
            raise ValueError('Saved BF16 trajectory geometry differs: '+name)
    if n != 64 or tuple(tensors['expert_ids'].shape) != (n, 26, 6):
        raise ValueError('Saved native truth geometry differs')


def _load_records(manifest, lease):
    from safetensors.torch import load_file
    result = {}
    for item in manifest['traces']:
        check_lease(lease)
        metadata = read_json(_checked(item['metadata_path'], item['metadata_sha256']))
        path = _checked(item['trace_path'], item['trace_sha256'])
        if (metadata.get('id') != item['id'] or metadata.get('n_decode') != item['n_decode']
                or metadata.get('document_group') != item['document_group']
                or item['id'] in result):
            raise ValueError('Saved trace identity differs')
        tensors = load_file(str(path), device='cpu'); _validate_trace(item, tensors)
        result[item['id']] = dict(item, **tensors)
    if len(result) != 50:
        raise ValueError('Exactly 50 unique GSM8K traces required')
    return result


def _validate_previous_event(event, record, records, cpu):
    t, layer, _ = event_key(event)
    if (t >= record['n_decode'] or event.get('input_token_id') != int(record['input_token_ids'][t])
            or event.get('absolute_position') != int(record['absolute_positions'][t])
            or set(event.get('native_selected_experts', [])) != set(record['expert_ids'][t, layer-1].tolist())):
        raise ValueError('Sealed event does not match the native trace')
    state = reconstruct_state(event, record, records, 'cpu')
    paired_event(event, cpu, record['id'], _state_sha(state))
    return t, layer, state


def _commit(folder, identity, rows, source_sha):
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder/'events.jsonl.gz.partial'; dest = folder/'events.jsonl.gz'
    if partial.exists() or dest.exists() or (folder/'complete.json').exists():
        raise FileExistsError('Refuse to overwrite request evidence')
    with gzip.open(partial, 'wt', encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    os.replace(partial, dest)
    done = {'passed': True, 'identity': identity, 'requests': 1, 'events': len(rows),
            'request_id': rows[0]['request_id'], 'source_events_sha256': source_sha,
            'events_sha256': sha_file(dest), 'completed_at': now()}
    atomic_json(folder/'complete.json', done)
    return done


def _read_committed(folder, identity, rid, source_sha):
    marker = folder/'complete.json'
    if not marker.exists():
        if folder.exists() and any(folder.iterdir()):
            if folder.is_symlink() or (folder/'mismatch.json').exists():
                raise RuntimeError('Scientific mismatch retained; diagnose before retry')
            # An interrupted write is never admitted to statistics. Preserve it
            # under an independent name and rerun this complete request.
            files = {}
            for path in folder.rglob('*'):
                if path.is_symlink():
                    raise ValueError('Unsafe interrupted request evidence')
                if path.is_file():
                    files[str(path.relative_to(folder))] = sha_file(path)
            archive = folder.parent.parent/'interrupted'/f'{folder.name}-{uuid.uuid4().hex}'
            archive.parent.mkdir(parents=True, exist_ok=True)
            os.replace(folder, archive)
            atomic_json(archive/'interrupted.json', {'request_id':rid, 'identity':identity,
                'source_events_sha256':source_sha, 'original_folder':str(folder),
                'reason':'No complete receipt; prior guarded attempt ended before request commit',
                'preserved_files_sha256':files, 'archived_at':now()})
        return None
    if marker.is_symlink() or not marker.is_file():
        raise ValueError('Unsafe request marker')
    done = read_json(marker)
    if (done.get('passed') is not True or done.get('identity') != identity
            or done.get('request_id') != rid or done.get('events') != 1600
            or done.get('source_events_sha256') != source_sha):
        raise ValueError('Committed request identity differs')
    path = _checked(folder/'events.jsonl.gz', done['events_sha256'])
    with gzip.open(path, 'rt', encoding='utf-8') as inp:
        rows = [json.loads(line) for line in inp]
    if len(rows) != 1600 or any(x.get('request_id') != rid for x in rows):
        raise ValueError('Committed request coverage differs')
    return rows


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    if not rows:
        raise ValueError('Cannot write empty accuracy output')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def _gpu_output_row(saved, cpu, a, b):
    return {'request_id': saved['request_id'], 'decode_step': saved['decode_step'],
            'target_layer': saved['target_layer'], 'scope': saved['scope'],
            'candidate': saved['candidate'], 'fallback_reason': saved['fallback_reason'],
            'state_sha256': saved['predicted_state_sha256'],
            'a_ids': a, 'b_ids': b, 'cpu_b_ids': cpu['b_ids'],
            'truth_ids': saved['native_selected_experts']}


def route_difference_rows(rows):
    """Keep counts and replacement sizes for both fixed-state comparisons."""
    buckets = {}
    for row in rows:
        for name, a, b in (('gpu_fullrms_vs_gpu_gamma', row['a_ids'], row['b_ids']),
                           ('cpu_gamma_vs_gpu_gamma_same_zhat', row['cpu_b_ids'], row['b_ids'])):
            key = (name, row['scope'], row['target_layer'])
            bucket = buckets.setdefault(key, {'events': 0, 'sets_differ': 0,
                'replaced_experts_sum': 0, 'recall_improved': 0, 'recall_equal': 0,
                'recall_worse': 0, 'set_diff_recall_equal': 0})
            left, right, truth = set(a), set(b), set(row['truth_ids'])
            if any(len(v) != 6 for v in (left, right, truth)):
                raise ValueError('Expected valid Top-6 sets')
            delta = len(right & truth) - len(left & truth)
            changed = left != right
            bucket['events'] += 1; bucket['sets_differ'] += int(changed)
            bucket['replaced_experts_sum'] += len(left-right)
            bucket['recall_improved'] += int(delta > 0); bucket['recall_equal'] += int(delta == 0)
            bucket['recall_worse'] += int(delta < 0)
            bucket['set_diff_recall_equal'] += int(changed and delta == 0)
    return [{'comparison': comp, 'scope': scope, 'target_layer': layer, **bucket}
            for (comp, scope, layer), bucket in sorted(buckets.items())]


def scoped_summary(rows, scope):
    """The existing equal-request bootstrap applied to main or first decode."""
    if scope not in ('main', 'cold_start'):
        raise ValueError('Unknown event scope')
    selected = [{**row, 'scope': 'main'} for row in rows if row['scope'] == scope]
    result = summarize(selected, draws=2000, seed=17)
    result['scope'] = scope
    return result


def _space(execution, reserve):
    from .gamma_async_guard import run_budget
    return run_budget(output=RESULT, execution=execution, additional=reserve)


def _guarded_commit(folder, identity, rows, source_sha, execution, lease):
    """Reserve space for temporary data and atomically commit one request."""
    check_lease(lease)
    _space(execution, 8 << 20)
    return _commit(folder, identity, rows, source_sha)


def _completed_stage(root, identity):
    marker = root/'complete.json'
    if not marker.exists():
        return None
    done = read_json(_checked(marker))
    if (done.get('passed') is not True or done.get('stage') != 'fixed_gpu'
            or done.get('identity') != identity or len(done.get('request_receipts', {})) != 50):
        raise ValueError('Prior complete fixed GPU stage identity differs')
    _checked(root/'summary.json', done['summary_sha256'])
    _checked(RESULT/'gamma_gpu_accuracy.csv', done['csv_sha256'])
    _checked(RESULT/'gamma_gpu_route_differences.csv', done['route_differences_sha256'])
    for relative, digest in done['request_receipts'].items():
        path = root/relative
        if Path(relative).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Unsafe committed request receipt path')
        receipt = read_json(_checked(path, digest))
        _checked(path.parent/'events.jsonl.gz', receipt['events_sha256'])
    return done


def fixed_gpu(job):
    validate_job(job)
    import torch
    from .history_capture_v2 import GateBank, runtime_precision
    from .joint_collector import verify_official_assets
    from .noextra_precision import settings

    lease = job['lease_path']; check_lease(lease)
    if (not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'NVIDIA L20'
            or str(torch.__version__) != '2.11.0+cu130' or torch.get_num_threads() != 4):
        raise ValueError('Frozen GPU runtime/thread configuration differs')
    manifest, evaluation, cpu_path, sources = _prior()
    if Path(job.get('model_path', '')).resolve() != Path(manifest['model_path']).resolve():
        raise ValueError('Model path differs from the sealed experiment')
    proof = verify_official_assets({'model_path': manifest['model_path'], 'model_key': 'deepseek',
                                    'revision': REVISION})
    if proof != manifest['model_proof']:
        raise ValueError('Checkpoint verification differs')
    calibration = _checked(Path(manifest['source_dir'])/'route_replay_audit.json', manifest['calibration_sha256'])
    precision = runtime_precision()
    if precision != read_json(calibration)['precision']:
        raise ValueError('Torch precision/runtime differs')
    config = read_json(SOURCE/'run_config.json')
    reduction_path = _checked(config['precision_settings_path'], config['precision_settings_sha256'])
    if settings() != read_json(reduction_path).get('settings'):
        raise ValueError('TF32/BF16 reduction settings differ')
    execution = Path(job.get('execution_dir', '/opt/moe/data/execution/deepseek_gamma_async_system_v1'))
    _space(execution, 128 << 20)
    root = RESULT/'accuracy'/'fixed_gpu'
    completed = _completed_stage(root, job['identity'])
    if completed is not None:
        return completed
    records = _load_records(manifest, lease)
    cpu_rows = _cpu_rows(cpu_path, set(records))
    gate = GateBank.from_checkpoint(manifest['model_path'], device='cuda:0')
    if root.is_symlink():
        raise ValueError('Unsafe fixed GPU output directory')
    root.mkdir(parents=True, exist_ok=True)
    all_rows = []; receipts = {}
    with torch.inference_mode():
        for rid in sorted(records):
            check_lease(lease)
            _space(execution, 8 << 20)
            path, _ = _events(SOURCE, 'local_first', rid, evaluation)
            event_sha = sha_file(path)
            identity = hashlib.sha256((job['identity']+':fixed_gpu:'+rid+':'+event_sha).encode()).hexdigest()
            folder = root/'requests'/request_key(rid)
            rows = _read_committed(folder, identity, rid, event_sha)
            if rows is None:
                rows = []; seen = set(); current = records[rid]
                with gzip.open(path, 'rt', encoding='utf-8') as stream:
                    for line in stream:
                        if len(rows) % 128 == 0:
                            check_lease(lease)
                        saved = json.loads(line); t, layer, _ = event_key(saved)
                        key = (rid, t, layer)
                        if key in seen or key not in cpu_rows:
                            raise ValueError('Missing or duplicate sealed LocalFirst event')
                        seen.add(key); cpu = cpu_rows[key]
                        try:
                            _, _, state = _validate_previous_event(saved, current, records, cpu)
                            state = state.to(gate.device)
                            a, b = route_pair(gate, layer, state)
                            if not bool(torch.isfinite(a[0]).all() and torch.isfinite(b[0]).all()):
                                raise ValueError('Nonfinite GPU A/B router logits')
                            ai, bi = _ids(a), _ids(b)
                            if set(ai) != set(saved['predicted_experts']):
                                raise ValueError(f'GPU FullRMS mismatch {rid}/{t}/{layer}')
                            rows.append(_gpu_output_row(saved, cpu, ai, bi))
                        except Exception as exc:
                            from .common import BusinessBusy
                            if isinstance(exc, BusinessBusy):
                                raise
                            atomic_json(folder/'mismatch.json', {'request_id':rid, 'decode_step':t,
                                'target_layer':layer, 'type':type(exc).__name__, 'message':str(exc)[:1000]})
                            raise
                if len(rows) != 1600:
                    raise ValueError('A fixed GPU request must contain 1600 events')
                _guarded_commit(folder, identity, rows, event_sha, execution, lease)
            receipts[str((folder/'complete.json').relative_to(root))] = sha_file(folder/'complete.json')
            all_rows.extend(rows)
    if len(all_rows) != 80000 or len(receipts) != 50:
        raise ValueError('Fixed GPU panel incomplete')
    gpu_summary = scoped_summary(all_rows, 'main')
    gpu_cold = scoped_summary(all_rows, 'cold_start')
    device_rows = [{**r, 'a_ids': r['cpu_b_ids'], 'b_ids': r['b_ids']} for r in all_rows]
    device_summary = scoped_summary(device_rows, 'main')
    device_cold = scoped_summary(device_rows, 'cold_start')
    csvrows = []
    for name, scope, summary in (('gpu_fullrms_vs_gpu_gamma', 'main', gpu_summary),
                                 ('gpu_fullrms_vs_gpu_gamma', 'cold_start', gpu_cold),
                                 ('cpu_gamma_vs_gpu_gamma_same_zhat', 'main', device_summary),
                                 ('cpu_gamma_vs_gpu_gamma_same_zhat', 'cold_start', device_cold)):
        v, pair = summary['request_equal_layer_equal'], summary['paired']
        csvrows.append({'comparison': name, 'scope': scope, 'requests': summary['request_count'],
            'events': summary['main_event_count'], 'a_recall': v['a_recall'], 'b_recall': v['b_recall'],
            'delta_recall': pair['delta_recall']['mean'],
            'delta_recall_ci_low': pair['delta_recall']['bootstrap_95'][0],
            'delta_recall_ci_high': pair['delta_recall']['bootstrap_95'][1],
            'a_exact': v['a_exact'], 'b_exact': v['b_exact'], 'delta_exact': pair['delta_exact']['mean'],
            'delta_exact_ci_low': pair['delta_exact']['bootstrap_95'][0],
            'delta_exact_ci_high': pair['delta_exact']['bootstrap_95'][1],
            'sets_differ': v['sets_differ'], 'recall_improved': v['recall_improved'],
            'recall_equal': v['recall_equal'], 'recall_worse': v['recall_worse'],
            'set_diff_recall_equal': v['set_diff_recall_equal']})
    check_lease(lease)
    _space(execution, 16 << 20)
    _write_csv(RESULT/'gamma_gpu_accuracy.csv', csvrows)
    _write_csv(RESULT/'gamma_gpu_route_differences.csv', route_difference_rows(all_rows))
    atomic_json(root/'summary.json', {'passed': True, 'scope': 'fixed-zhat GPU router only; not full retrieval',
        'requests': 50, 'events_including_first_decode': 80000, 'main_events': 78750,
        'gpu_fullrms_vs_gpu_gamma': gpu_summary, 'cpu_gamma_vs_gpu_gamma_same_zhat': device_summary,
        'cold_start_gpu_fullrms_vs_gpu_gamma': gpu_cold,
        'cold_start_cpu_gamma_vs_gpu_gamma_same_zhat': device_cold,
        'source': sources, 'precision': precision, 'reduction_settings': settings(), 'model_proof': proof,
        'request_receipts': receipts, 'csv_sha256': sha_file(RESULT/'gamma_gpu_accuracy.csv'),
        'route_differences_sha256': sha_file(RESULT/'gamma_gpu_route_differences.csv'),
        'completed_at': now()})
    check_lease(lease)
    done = {'passed': True, 'stage': 'fixed_gpu', 'identity': job['identity'],
            'summary_sha256': sha_file(root/'summary.json'),
            'csv_sha256': sha_file(RESULT/'gamma_gpu_accuracy.csv'),
            'route_differences_sha256': sha_file(RESULT/'gamma_gpu_route_differences.csv'),
            'request_receipts': receipts, 'completed_at': now()}
    atomic_json(root/'complete.json', done)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fixed',))
    parser.add_argument('--job', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(fixed_gpu(read_json(args.job)), sort_keys=True))


if __name__ == '__main__':
    main()
