"""Read-only source verification for the gamma-only system comparison.

The only writes are an atomic audit and its receipt in the new result tree.
No model forward, GPU context, network, or prior-result mutation occurs.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from .common import atomic_json, check_lease, now, read_json, sha_file
from .five_core_gate_boundary import _events, event_key
from .local_single_pipeline import REVISION, budget, verify

ROOT = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_gamma_async_system_v1')
PRIOR = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
CPU = Path('/opt/moe/data/results/local_first_rms_ab_v1')
CPU_ACCEPTED = Path('/opt/moe/data/execution/local_first_rms_ab_v1/accepted.json')
TIMING = ('gsm8k:test:642', 'gsm8k:test:504', 'gsm8k:test:4',
          'gsm8k:test:426', 'gsm8k:test:363')


def checked(path, expected=None):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Required regular input missing: '+str(path))
    digest = sha_file(path)
    if expected is not None and digest != expected:
        raise ValueError('Input SHA differs: '+str(path))
    return digest


def event_inventory(path, rid, steps, lease):
    seen = set(); scopes = {'main': 0, 'cold_start': 0}
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            event = json.loads(line)
            t, layer, stage = event_key(event)
            if (event.get('request_id') != rid or event.get('dataset') != 'gsm8k'
                    or event.get('method') != 'local_first' or stage != 'first'
                    or t not in range(steps) or layer not in range(2, 27)
                    or event.get('scope') != ('cold_start' if t == 0 else 'main')
                    or (t, layer) in seen):
                raise ValueError('Invalid or duplicate sealed LocalFirst event: '+rid)
            seen.add((t, layer)); scopes[event['scope']] += 1
            if len(seen) % 256 == 0:
                check_lease(lease)
    if len(seen) != steps * 25:
        raise ValueError('Incomplete sealed event inventory: '+rid)
    return scopes


def audit(lease):
    from .history_capture_v2 import runtime_precision
    from .joint_collector import verify_official_assets
    check_lease(lease)
    budget(64 << 20, execution=EXECUTION)
    if ROOT.is_symlink():
        raise ValueError('Output directory must not be a symlink')
    source = read_json(PRIOR/'source_manifest.json')
    if (source.get('passed') is not True or source.get('model_revision') != REVISION
            or source.get('request_count') != 50 or source.get('timing_request_ids') != list(TIMING)
            or len(source.get('traces', [])) != 50):
        raise ValueError('Original model or request manifest differs')
    evaluation = read_json(PRIOR/'evaluation/complete.json')
    if (evaluation.get('passed') is not True or evaluation.get('requests_per_method') != 50
            or evaluation.get('binding', {}).get('source_manifest_sha256') != checked(PRIOR/'source_manifest.json')
            or evaluation.get('binding', {}).get('run_config_sha256') != checked(PRIOR/'run_config.json')):
        raise ValueError('Original evaluation identity differs')
    accepted = read_json(CPU_ACCEPTED)
    cpu_summary = read_json(CPU/'summary.json')
    if (accepted.get('passed') is not True or accepted.get('gpu') is not False
            or cpu_summary.get('passed') is not True or cpu_summary.get('a_validated_events') != 80000
            or cpu_summary.get('main_event_count') != 78750
            or cpu_summary.get('source_manifest_sha256') != checked(PRIOR/'source_manifest.json')
            or cpu_summary.get('evaluation_sha256') != checked(PRIOR/'evaluation/complete.json')
            or checked(CPU/'summary.json') != accepted.get('summary_sha256')
            or checked(CPU/'events.jsonl.gz') != accepted.get('events_sha256')):
        raise ValueError('Previous CPU fixed-state A/B evidence differs')
    model_path = Path(source['model_path'])
    proof = verify_official_assets({'model_path': str(model_path), 'model_key': 'deepseek', 'revision': REVISION})
    if proof != source['model_proof']:
        raise ValueError('Official model proof differs')
    calibration = Path(source['source_dir'])/'route_replay_audit.json'
    checked(calibration, source['calibration_sha256'])
    precision = runtime_precision()
    if precision != read_json(calibration)['precision']:
        raise ValueError('Fixed image/runtime precision differs from calibration')
    identities = {}; counts = {'main': 0, 'cold_start': 0}
    for item in source['traces']:
        check_lease(lease)
        rid = item['id']
        if rid in identities or item.get('n_decode') != 64:
            raise ValueError('Duplicate or unexpected original request')
        checked(item['metadata_path'], item['metadata_sha256'])
        checked(item['trace_path'], item['trace_sha256'])
        meta = read_json(item['metadata_path'])
        if (meta.get('id') != rid or meta.get('n_decode') != 64
                or meta.get('document_group') != item.get('document_group')):
            raise ValueError('Original trace metadata differs: '+rid)
        events, receipt = _events(PRIOR, 'local_first', rid, evaluation)
        scopes = event_inventory(events, rid, 64, lease)
        for k, v in scopes.items(): counts[k] += v
        identities[rid] = {'trace_sha256': item['trace_sha256'],
                           'metadata_sha256': item['metadata_sha256'],
                           'events_sha256': checked(events),
                           'request_receipt_sha256': sha_file(events.parent/'complete.json'),
                           'document_group': item['document_group']}
    if len(identities) != 50 or counts != {'main': 78750, 'cold_start': 1250}:
        raise ValueError('Source request/event coverage differs')
    old_graph = {}
    for name in ('local_single_graph_fused_reuse_v1', 'local_single_graph_fused_reuse_80k_v1',
                 'local_single_graph_modelstream_async_benchmark_v1'):
        root = ROOT.parent/name
        run = read_json(root/'run_config.json'); verify(run, root)
        old_graph[name] = {'run_config_sha256': checked(root/'run_config.json'),
                           'identity': run['identity']}
    result = {'passed': True, 'stage': 'reuse_audit', 'completed_at': now(),
              'revision': REVISION, 'model_path': str(model_path), 'model_proof': proof,
              'precision': precision, 'source_manifest_sha256': checked(PRIOR/'source_manifest.json'),
              'evaluation_sha256': checked(PRIOR/'evaluation/complete.json'),
              'cpu_fixed_ab_accepted_sha256': checked(CPU_ACCEPTED),
              'cpu_fixed_ab_summary_sha256': checked(CPU/'summary.json'),
              'cpu_fixed_ab_events_sha256': checked(CPU/'events.jsonl.gz'),
              'timing_request_ids': list(TIMING), 'requests': len(identities),
              'events': counts, 'request_inputs': identities, 'old_graph_identities': old_graph,
              'reused': ['native trajectory', 'sealed LocalFirst candidates and truth',
                         'CPU fixed-state A/B', 'previous graph and model-stream evidence'],
              'missing': ['GPU fixed-state A/B', 'full CPU/GPU gamma retrieval',
                          'distinct-stream model integration', 'five-arm timing', 'physical overlap'],
              'note': 'Audit only; no GPU or language-model forward was executed.'}
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT/'reuse_and_resource_audit.json'
    if path.exists():
        raise FileExistsError('Prior audit retained; do not overwrite')
    atomic_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lease', required=True)
    args = parser.parse_args()
    audit(args.lease)


if __name__ == '__main__':
    main()
