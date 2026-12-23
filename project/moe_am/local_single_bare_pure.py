"""Bare native-model baseline with no prediction history or GateBank resident.

Runs exclusively under local_single_pipeline's GPU-priority guard. Input and
generated-token identities come from the sealed five-core manifests and small
per-request metadata; native trace tensors are never materialized.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .five_core_live import _csv, _rss, assemble_input, run_trial
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _commit, _receipt, _stage_receipt
from .local_single_pipeline import PRIOR, REVISION, budget, verify


def _checked(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha_file(path) != expected:
        raise ValueError('Frozen metadata identity differs: ' + str(path))
    return path


def validate_inputs(job):
    """Only read small metadata/config JSON; never open or map trace tensors."""
    import torch
    from .history_capture_v2 import runtime_precision
    from .noextra_precision import settings
    check_lease(job['lease_path'])
    if (job.get('stage') != 'bare_pure' or job.get('model_revision') != REVISION
            or torch.__version__ != '2.11.0+cu130' or not torch.cuda.is_available()
            or torch.cuda.get_device_name(0) != 'NVIDIA L20' or torch.get_num_threads() != 4):
        raise ValueError('Pinned model, stage or GPU runtime differs')
    frozen = read_json(job['run_config_path'])
    if frozen.get('identity') != job['identity']:
        raise ValueError('Controller identity differs')
    verify(frozen, job['output_dir'])
    old_complete = read_json(PRIOR / 'complete.json')
    manifest_path = _checked(PRIOR / 'source_manifest.json', old_complete.get('source_manifest_sha256'))
    manifest = read_json(manifest_path)
    if (old_complete.get('passed') is not True or manifest.get('passed') is not True
            or manifest.get('model_revision') != REVISION or manifest.get('request_count') != 50
            or manifest.get('model_path') != job['model_path']):
        raise ValueError('Native source manifest differs')
    previous_config = read_json(PRIOR / 'run_config.json')
    precision_path = _checked(previous_config['precision_settings_path'],
                              previous_config['precision_settings_sha256'])
    if read_json(precision_path).get('settings') != settings():
        raise ValueError('Pinned precision or reduction flags differ')
    source = Path(manifest['source_dir'])
    calibration = read_json(_checked(source/'route_replay_audit.json', manifest['calibration_sha256']))
    if calibration.get('passed') is not True or calibration.get('precision') != runtime_precision():
        raise ValueError('Original native routing precision differs')
    prompts_path = _checked(manifest['prompt_path'], manifest['prompts_sha256'])
    _checked(source/'requests.jsonl', manifest['requests_sha256'])
    prompts = {str(x['id']): x for x in
               (json.loads(line) for line in prompts_path.read_text().splitlines() if line.strip())}
    items = {str(x['id']): x for x in manifest['traces']}
    if len(prompts) != 50 or len(items) != 50 or set(prompts) != set(items):
        raise ValueError('Frozen 50-request input identity differs')
    selected = {}
    for rid in TIMING_IDS:
        if rid not in prompts or rid not in items:
            raise ValueError('Fixed timing request missing')
        item = items[rid]
        meta = read_json(_checked(item['metadata_path'], item['metadata_sha256']))
        selected[rid] = {'prompt': prompts[rid]['prompt'], 'meta': meta,
                         'row': assemble_input(prompts[rid], item, meta)}
    return manifest, selected, runtime_precision(), settings()


def design(rounds=3):
    if type(rounds) is not int or rounds < 3:
        raise ValueError('At least three rounds are required')
    return [(rid, rnd) for rnd in range(rounds) for rid in TIMING_IDS]


def run(job):
    import torch
    from .history_capture_v2 import validate_architecture
    from .history_live_b import _device_map
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    manifest, selected, precision, settings = validate_inputs(job)
    output = Path(job['output_dir']); base = output / 'bare_pure'
    entries = design(job.get('rounds', 3))
    before = {'cpu': _rss(), 'gpu_allocated': torch.cuda.memory_allocated(0),
              'gpu_reserved': torch.cuda.memory_reserved(0)}
    started = time.perf_counter_ns()
    model, tokenizer, _, proof = load_native({'model_key': 'deepseek',
        'model_path': job['model_path'], 'revision': REVISION, 'lease_path': job['lease_path']})
    if proof != manifest['model_proof']:
        raise ValueError('Official model proof differs from recorded native trajectory')
    spec, modules = decoder_spec(model, 'deepseek'); validate_architecture(model, spec, modules)
    torch.cuda.synchronize()
    setup = {'model_load_ms': (time.perf_counter_ns()-started)/1e6,
        'model_device_map': _device_map(model), 'precision': precision, 'precision_settings': settings,
        'pre_model_memory': before, 'post_model_memory': dict(_rss(),
            gpu_allocated=torch.cuda.memory_allocated(0),gpu_reserved=torch.cuda.memory_reserved(0)),
        'prediction_history_or_gatebank_loaded': False, 'trace_tensors_loaded': False,
        'prompt_metadata_only': True, 'independent_worker': True,
        'cross_stage_order_caveat': 'Separate baseline stage is not randomized with other stage methods.',
        'allocator_cache_cleared': False, 'warmup_policy': 'each request, 8 actual decode tokens before its first measured trial'}
    warmed = set(); summaries = []; files = []
    for rid, rnd in entries:
        check_lease(job['lease_path']); budget(2 << 20)
        token = hashlib.sha256(json.dumps([rid, 'bare_pure', rnd], separators=(',', ':')).encode()).hexdigest()[:24]
        folder = base/'trials'/token; marker = folder/'complete.json'
        trial_identity = hashlib.sha256((job['identity']+':bare_pure:'+token).encode()).hexdigest()
        done = _receipt(marker, trial_identity)
        if done is None:
            source = selected[rid]; meta = source['meta']; row = source['row']; prompt = source['prompt']
            if rid not in warmed:
                _, _, _ = run_trial(model, tokenizer, spec, modules, None, row, prompt, meta, 'pure',
                                    job['lease_path'], maximum=9)
                warmed.add(rid)
            torch.cuda.reset_peak_memory_stats(0)
            summary, events, tokens = run_trial(model, tokenizer, spec, modules, None, row, prompt,
                meta, 'pure', job['lease_path'], maximum=65, round_index=rnd)
            summary['method'] = 'bare_pure'
            for event in events: event['method'] = 'bare_pure'
            for token_row in tokens: token_row['method'] = 'bare_pure'
            summary['memory'] = dict(_rss(),gpu_allocated=torch.cuda.memory_allocated(0),
                gpu_reserved=torch.cuda.memory_reserved(0),gpu_peak_allocated=torch.cuda.max_memory_allocated(0),
                gpu_peak_reserved=torch.cuda.max_memory_reserved(0))
            folder.mkdir(parents=True, exist_ok=True)
            atomic_json(folder/'request.json', summary)
            _csv(folder/'events.csv', events); _csv(folder/'tokens.csv', tokens)
            check_lease(job['lease_path']); budget(1 << 20)
            done = _commit(folder, trial_identity, {'request_id': rid, 'method': 'bare_pure', 'round': rnd},
                           ['request.json','events.csv','tokens.csv'])
            gc.collect()
        row = read_json(folder/'request.json'); summaries.append(row)
        files.extend([marker,folder/'request.json',folder/'events.csv',folder/'tokens.csv'])
    if len(summaries) != len(TIMING_IDS)*job.get('rounds',3):
        raise ValueError('Incomplete bare pure request panel')
    values = {rid: statistics.mean(x['request_wall_ms'] for x in summaries if x['request_id']==rid)
              for rid in TIMING_IDS}
    base.mkdir(parents=True, exist_ok=True)
    atomic_json(base/'setup.json', setup)
    atomic_json(base/'summary.json', {'method':'bare_pure', 'requests': len(values),
        'rounds': job.get('rounds',3), 'trials': len(summaries),
        'request_mean_ms': statistics.mean(values.values()), 'per_request_mean_ms': values,
        'source_model_revision': REVISION, 'no_prediction_history_loaded': True,
        'no_trace_tensors_loaded': True, 'same_worker_paired': False,
        'interpretation': 'independent-stage baseline; stage order and system drift are not paired'})
    files.extend([base/'setup.json',base/'summary.json'])
    return _stage_receipt(job, files, trials=len(summaries), request_mean_ms=statistics.mean(values.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(read_json(args.job))
        print(json.dumps({'passed':result['passed'],'stage':result['stage']}),flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__': main()
