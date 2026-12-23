"""Entrypoint for the independent WildChat comparison.

Only implemented stages are exposed as runnable.  A prepared data selection is
not an approved test set, and absence of a science worker never implies success.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import read_json, sha_file
from . import paper_wildchat_data as data
from . import paper_wildchat_supervisor as supervisor

ROOT = supervisor.ROOT
EX = supervisor.EXECUTION
OLD = ROOT.parent / 'deepseek_coarse1000_lru64_v1'
SELECTION = ROOT.parent / 'deepseek_coarse1000_sampled_v1/selection/selection.json'
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'


def audit():
    """Check actual retained baseline and cleanup artifacts; does no GPU work."""
    before = read_json(OLD / 'config.json')
    complete = read_json(OLD / 'complete.json')
    if not complete.get('passed') or complete.get('identity') != before.get('identity'):
        raise ValueError('Previous LRU64 baseline was not successfully completed')
    if before.get('selection_sha256') != sha_file(SELECTION):
        raise ValueError('Coarse selection no longer matches LRU64 baseline')
    for path, expected in before['sources'].items():
        if sha_file(path) != expected:
            raise ValueError('Frozen baseline source differs: ' + path)
    model = read_json(MODEL / 'config.json')
    expected = {'num_hidden_layers': 27, 'hidden_size': 2048,
                'first_k_dense_replace': 1, 'n_routed_experts': 64,
                'num_experts_per_tok': 6}
    if any(model.get(k) != v for k, v in expected.items()):
        raise ValueError('Local model geometry differs from fixed DeepSeek')
    cleanup = read_json(EX / 'cleanup/outcome.json')
    if cleanup.get('status') != 'complete':
        raise ValueError('Authorized cleanup is not complete')
    review = ROOT / 'inputs/review_complete.json'
    reviewed = read_json(review) if review.exists() else {}
    return {'baseline_passed': True, 'model_revision_expected': REVISION,
            'model_geometry': expected, 'model_config_sha256': sha_file(MODEL / 'config.json'),
            'coarse_selection_sha256': sha_file(SELECTION),
            'prior_identity': before['identity'], 'cleanup_removed': len(cleanup['removed']),
            'data_review_finalized': reviewed.get('finalized') is True,
            'gpu_ready': False, 'reason': 'Scientific worker and live integration are not yet verified',
            'budget': supervisor.budget()}


def status():
    import subprocess
    prepare_path = ROOT / 'inputs/preparation.json'
    review_path = ROOT / 'inputs/review_complete.json'
    preparation = read_json(prepare_path) if prepare_path.exists() else {}
    review = read_json(review_path) if review_path.exists() else {}
    recall_path = EX / 'recall_control_v2/status.json'
    recall = read_json(recall_path) if recall_path.exists() else {'phase': 'not_started'}
    unit = 'moe-paper1600-chat-recall-20261117-v3.service'
    try:
        service = subprocess.run(['systemctl', 'is-active', unit], capture_output=True,
                                 text=True, timeout=3).stdout.strip() or 'unknown'
    except (OSError, subprocess.TimeoutExpired):
        service = 'unknown'
    checkpoint = ROOT / 'inputs/chat_recall/checkpoint.json'
    if checkpoint.exists():
        state = read_json(checkpoint)
        recall = dict(recall, scanned_rows=state.get('counts', {}).get('source_rows'),
                      next_shard=state.get('next_shard'), next_row=state.get('next_row'))
    recall = dict(recall, service=unit, service_state=service)
    extended_path = EX / 'chat_recall_extended_control/status.json'
    extended = read_json(extended_path) if extended_path.exists() else {'phase': 'not_started'}
    extended_unit = 'moe-paper1600-chat-expand-20261118-v3.service'
    try:
        extended_service = subprocess.run(['systemctl', 'is-active', extended_unit], capture_output=True,
                                          text=True, timeout=3).stdout.strip() or 'unknown'
    except (OSError, subprocess.TimeoutExpired):
        extended_service = 'unknown'
    extended_checkpoint = ROOT / 'inputs/chat_recall_extended/checkpoint.json'
    if extended_checkpoint.exists():
        state = read_json(extended_checkpoint)
        extended = dict(extended, scanned_rows=state.get('counts', {}).get('source_rows'),
                        next_shard=state.get('next_shard'), next_row=state.get('next_row'))
    extended = dict(extended, service=extended_unit, service_state=extended_service)
    old80_path = EX / 'old80_control_v3/status.json'
    old80 = read_json(old80_path) if old80_path.exists() else {'phase': 'not_started'}
    try:
        old80_service = subprocess.run(['systemctl', 'is-active', 'moe-paper1600-old80-20261117-v3.service'],
                                       capture_output=True, text=True, timeout=3).stdout.strip() or 'unknown'
    except (OSError, subprocess.TimeoutExpired):
        old80_service = 'unknown'
    old80 = dict(old80, service_state=old80_service)
    merge_path = EX / 'chat_merge_control_v3' / 'status.json'
    merge = read_json(merge_path) if merge_path.exists() else {'phase': 'not_started'}
    try:
        merge_service = subprocess.run(['systemctl', 'is-active', 'moe-paper1600-chat-merge-20261118-v5.service'],
                                       capture_output=True, text=True, timeout=3).stdout.strip() or 'unknown'
    except (OSError, subprocess.TimeoutExpired):
        merge_service = 'unknown'
    merge = dict(merge, service_state=merge_service)
    from .paper1600_contract_control import CONTRACT_DIR, CONTRACT_SERVICE
    contract_accept = ROOT/CONTRACT_DIR/'accept.json'
    try:
        contract_service = subprocess.run(['systemctl', 'is-active', CONTRACT_SERVICE],
            capture_output=True, text=True, timeout=3).stdout.strip() or 'unknown'
    except (OSError, subprocess.TimeoutExpired):
        contract_service = 'unknown'
    contracts = {'owner_receipt_present':contract_accept.is_file(), 'service_state':contract_service}
    if review.get('finalized'):
        data_phase = 'reviewed'
    elif (ROOT/'inputs/frozen_evaluation.json').exists():
        data_phase = 'published_awaiting_independent_validation'
    else:
        data_phase = 'awaiting_review' if preparation else 'not_prepared'
    from .paper1600_run_control import status as science_status
    science = science_status()
    return {'cleanup': 'complete' if (EX / 'cleanup/outcome.json').exists() else 'not_started',
            'data': data_phase, 'old80_equivalence': old80, 'cpu_contracts':contracts,
            'data_counts': preparation.get('source', {}).get('available_per_category'),
            'candidate_recall': recall, 'extended_candidate_recall': extended, 'candidate_merge': merge,
            'scientific_controller':science,
            'gpu_science': 'receipt_present_not_verified' if any(
                s['state']=='receipt_present_not_verified' for s in science['stages']) else 'no_accepted_stage_receipt',
            'result_complete':science['complete']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('audit', 'prepare', 'smoke', 'accuracy', 'system', 'report', 'run', 'status'))
    args = parser.parse_args()
    if args.command == 'status':
        result = status()
    elif args.command == 'audit':
        result = audit()
    elif args.command == 'prepare':
        path = ROOT / 'inputs/preparation.json'
        result = read_json(path) if path.exists() else data.prepare()
    elif args.command == 'run':
        from .paper1600_run_control import run
        result = run()
    elif args.command in ('smoke','accuracy','system','report'):
        from .paper1600_run_control import run
        result = run(until=args.command)
    else:
        raise SystemExit('Unknown command')
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
