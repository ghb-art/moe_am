"""Read-only status for the Qwen3 joint campaign; no live business probes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from .common import read_json
from .joint_spec import ACTIVE_MODELS, DATASET_ORDER, DEFAULT_RUN, MODELS, PARENT_RUN

REGISTRY = 'joint-qwen3-v2'
JOINT_SCHEMA = 'native-joint-am-routing-v1'
EXECUTION = Path('/opt/moe/data/execution')


def _read(path, errors):
    path = Path(path)
    if not path.exists():
        return {}
    try:
        value = read_json(path)
        if not isinstance(value, dict):
            raise ValueError('Expected object')
        return value
    except (OSError, ValueError, TypeError) as error:
        errors.append({'path': str(path), 'error_type': type(error).__name__})
        return {}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _identity(value, dataset, model=None):
    return (value.get('passed') is True and value.get('dataset') == dataset
            and (model is None or value.get('model_key', value.get('model')) == model))


def _model_keys(value):
    if isinstance(value, dict):
        return set(value)
    if isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value):
        return set(value)
    return set()


def _joint_collection(value, dataset, model, mode):
    return bool(_identity(value, dataset, model) and value.get('mode') == mode
                and value.get('schema') == JOINT_SCHEMA
                and value.get('actual_official_checkpoint') is True and value.get('actual_CUDA') is True)


def _committed_requests(base, dataset, model, errors):
    receipts = []
    ids = set()
    ignored = 0
    for path in sorted((base / 'collect/requests').glob('*/complete.json')):
        value = _read(path, errors)
        count = value.get('n_decode')
        identity = value.get('id')
        if (not _identity(value, dataset, model) or value.get('schema') != JOINT_SCHEMA
                or value.get('mode') != 'collect' or not isinstance(value.get('routing_chunks'), list)
                or value.get('native_router_expert_arguments_equal') is not True
                or type(count) is not int or count < 0 or not isinstance(identity, (str, int))
                or isinstance(identity, bool) or str(identity) in ids):
            ignored += 1
            continue
        ids.add(str(identity))
        receipts.append(value)
    return len(receipts), sum(v['n_decode'] for v in receipts), ignored


def _owner_alive(path):
    try:
        owner = int(Path(path).stem.split('_', 1)[0])
    except (ValueError, TypeError):
        return False
    return owner > 0 and Path('/proc/' + str(owner)).is_dir()


def _same_path(left, right):
    if not isinstance(left, str) or not left or not isinstance(right, str) or not right:
        return False
    try:
        return Path(left).resolve() == Path(right).resolve()
    except (OSError, ValueError):
        return False


def _weight_status(errors):
    directory = Path(MODELS['qwen3']['path'])
    index = _read(directory / 'model.safetensors.index.json', errors)
    names = set(index.get('weight_map', {}).values()) if isinstance(index.get('weight_map'), dict) else set()
    if any(not isinstance(n, str) or Path(n).name != n or not n.endswith('.safetensors') for n in names):
        errors.append({'path': str(directory / 'model.safetensors.index.json'), 'error_type': 'InvalidShardName'})
        names = set()
    proof = _read(directory / '.moe_am_verified.json', errors)
    proof_valid = proof.get('repo') == MODELS['qwen3']['repo'] and proof.get('revision') == MODELS['qwen3']['revision']
    proof_files = proof.get('files', {}) if isinstance(proof.get('files'), dict) else {}
    complete, partials, complete_bytes, partial_bytes, verified = 0, 0, 0, 0, 0
    for name in sorted(names):
        path = directory / name
        partial = directory / (name + '.incomplete')
        if path.is_file():
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            complete += 1
            complete_bytes += stat.st_size
            record = proof_files.get(name, {})
            if (proof_valid and isinstance(record, dict) and record.get('size') == stat.st_size
                    and record.get('mtime_ns') == stat.st_mtime_ns and record.get('sha256')):
                verified += 1
        if partial.is_file():
            try:
                size = partial.stat().st_size
            except FileNotFoundError:
                continue
            partials += 1
            partial_bytes += size
    return dict(path=str(directory), repo=MODELS['qwen3']['repo'], revision=MODELS['qwen3']['revision'],
                complete_shards=complete, required_shards=len(names) if names else 16,
                partial_shards=partials, downloaded_bytes_including_partial=complete_bytes + partial_bytes,
                complete_bytes=complete_bytes, partial_bytes=partial_bytes,
                verified_complete_shards=verified, index_present=bool(names))


def _history(parent, errors):
    parent = Path(parent)
    superseded = _read(parent / 'superseded_by.json', errors)
    progress = {}
    for dataset in DATASET_ORDER:
        progress[dataset] = {}
        for model in ('deepseek', 'qwen35'):
            base = parent / dataset / model
            completion = _read(base / 'collect/complete.json', errors)
            # Historical file counts are explicitly not new joint-route commits.
            committed = sum(1 for _ in (base / 'collect/requests').glob('*/complete.json'))
            progress[dataset][model] = dict(
                historical_committed_requests=committed,
                collection_complete=_identity(completion, dataset, model),
                effective_decode_forwards=completion.get('n_decode_total') if _identity(completion, dataset, model) else None)
    return dict(parent_run=str(parent), superseded=superseded, progress=progress,
                counts_toward_new_campaign=False)


def snapshot_status(root=DEFAULT_RUN):
    root = Path(root).resolve()
    errors = []
    configuration = _read(root / 'configuration.json', errors)
    stage_path = root / 'status.json'
    if not stage_path.is_file():
        stage_path = root / 'setup_status.json'
    recorded = _read(stage_path, errors)
    latest = _read(EXECUTION / 'latest_lease.json', errors)
    registry_match = recorded.get('registry') == REGISTRY
    expected_lease = recorded.get('lease_path')
    path_match = registry_match and _same_path(expected_lease, latest.get('lease_path'))
    expires = latest.get('expires_at')
    fresh = bool(path_match and _number(expires) and time.time() <= expires)
    owner_alive = bool(path_match and _owner_alive(expected_lease))
    progress, datasets = {}, {}
    for dataset in DATASET_ORDER:
        progress[dataset] = {}
        for model in ACTIVE_MODELS:
            base = root / dataset / model
            smoke = _read(base / 'smoke/complete.json', errors)
            collection = _read(base / 'collect/complete.json', errors)
            analysis = _read(base / 'analysis/complete.json', errors)
            routing = _read(base / 'routing_analysis/complete.json', errors)
            panel = _read(base / 'complete.json', errors)
            committed, decodes, ignored = _committed_requests(base, dataset, model, errors)
            entry = dict(
                smoke_complete=_joint_collection(smoke, dataset, model, 'smoke'),
                committed_requests=committed, effective_decode_forwards=decodes,
                collection_complete=_joint_collection(collection, dataset, model, 'collect'),
                analysis_complete=bool(_identity(analysis, dataset, model) and analysis.get('actual_checkpoint_run') is True),
                routing_analysis_complete=bool(_identity(routing, dataset, model) and routing.get('actual_checkpoint_run') is True),
                panel_complete=False, ignored_request_receipts=ignored)
            entry['panel_complete'] = bool(_identity(panel, dataset, model)
                                           and all(entry[k] for k in ('smoke_complete', 'collection_complete',
                                                                     'analysis_complete', 'routing_analysis_complete')))
            progress[dataset][model] = entry
        marker = _read(root / dataset / 'complete.json', errors)
        datasets[dataset] = bool(_identity(marker, dataset) and _model_keys(marker.get('models')) == set(ACTIVE_MODELS)
                                 and all(progress[dataset][m]['panel_complete'] for m in ACTIVE_MODELS))
    final = _read(root / 'complete.json', errors)
    wanted_datasets = configuration.get('datasets', list(DATASET_ORDER))
    if isinstance(wanted_datasets, str):
        wanted_datasets = wanted_datasets.split(',')
    if not isinstance(wanted_datasets, list) or not wanted_datasets or not all(d in DATASET_ORDER for d in wanted_datasets):
        wanted_datasets = list(DATASET_ORDER)
    complete = bool(final.get('passed') is True and _model_keys(final.get('models')) == set(ACTIVE_MODELS)
                    and _model_keys(final.get('datasets')) == set(wanted_datasets)
                    and all(datasets[d] for d in wanted_datasets))
    activity = recorded.get('phase', 'not_started')
    if complete:
        activity = 'complete'
    elif activity == 'complete':
        activity = 'completion_marker_missing_or_invalid'
    elif activity not in ('stopped_error', 'stopped_user_model_change', 'superseded') and recorded:
        if not owner_alive or not fresh:
            activity = 'controller_stopped_or_lease_unknown'
        elif latest.get('idle') is not True or latest.get('error'):
            activity = 'waiting_business'
        elif not _number(latest.get('idle_seconds')) or latest['idle_seconds'] < 60:
            activity = 'waiting_continuous_idle_window'
    parent = configuration.get('parent_run') or str(PARENT_RUN)
    return dict(
        registry=REGISTRY, configured_models=list(ACTIVE_MODELS),
        model_registry={k: MODELS[k] for k in ACTIVE_MODELS},
        configuration=configuration, recorded_stage=recorded,
        recorded_stage_source=stage_path.name if stage_path.is_file() else None,
        actual_activity=activity, controller_alive=owner_alive, lease_fresh=fresh,
        lease_owner_matches_campaign=bool(path_match), admission_policy=latest.get('admission_policy'),
        gpu_service_blockers=latest.get('gpu_service_blockers', []),
        platform_gpu_visibility=latest.get('platform_gpu_visibility'),
        business={k: latest.get(k) for k in ('idle', 'vllm_running', 'vllm_waiting', 'error')},
        business_snapshot_owner_matches_campaign=bool(path_match), progress=progress,
        dataset_complete=datasets, campaign_complete=complete, qwen3_weights=_weight_status(errors),
        history=_history(parent, errors), read_errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    print(json.dumps(snapshot_status(args.output_dir), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
