"""CPU-only one-thread replay against the frozen four-thread CPU predictions.

This entry sets numerical-library thread limits before importing Torch or
NumPy. It never loads the language model or creates a CUDA context.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from .common import atomic_json, digest, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_cpu_background_v1')
REFERENCE = Path('/opt/moe/data/results/deepseek_cpu_prefetch_v1/accuracy')
LIMIT = 512 << 20
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')


def configure_environment():
    if 'torch' in sys.modules or 'numpy' in sys.modules:
        raise RuntimeError('Configure one-thread replay before importing Torch or NumPy')
    for name in THREAD_VARIABLES:
        os.environ[name] = '1'
    # This is an additional CPU-only boundary; the launcher still uses a
    # container without GPU devices.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''


def space(extra=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(extra) is not int or extra < 0:
        raise ValueError('Invalid additional storage reservation')
    if tree_bytes(ROOT) + extra > LIMIT:
        raise RuntimeError('CPU background experiment exceeds 512 MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30) + extra:
        raise RuntimeError('Disk reserve of 20 GiB reached')
    v2_budget(extra, limit_bytes=32 << 30)


def _read_reference(rid, key, summary):
    marker = REFERENCE/'requests'/key/'complete.json'
    if summary['request_receipts'].get(rid) != sha_file(marker):
        raise ValueError('Frozen four-thread request receipt differs')
    receipt = read_json(marker)
    path = marker.parent/'events.jsonl.gz'
    if (not receipt.get('passed') or receipt.get('request_id') != rid
            or receipt.get('events') != 1600 or sha_file(path) != receipt['events_sha256']):
        raise ValueError('Four-thread CPU reference events differ')
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    indexed = {(r['decode_step'], r['target_layer']):r for r in rows}
    expected = {(step, layer) for step in range(64) for layer in range(2, 27)}
    if len(rows) != 1600 or set(indexed) != expected or any(r['request_id'] != rid for r in rows):
        raise ValueError('Four-thread reference event coordinates differ')
    return path, indexed


def _resume(folder, identity, rid, reference_sha):
    marker = folder/'complete.json'
    if marker.exists():
        receipt = read_json(marker)
        path = folder/'events.jsonl.gz'
        if (receipt.get('identity') != identity or receipt.get('request_id') != rid
                or receipt.get('reference_sha256') != reference_sha
                or sha_file(path) != receipt.get('events_sha256') or receipt.get('events') != 1600):
            raise ValueError('Existing one-thread accuracy receipt differs')
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows) != 1600:
            raise ValueError('Incomplete committed accuracy request')
        return rows
    if folder.exists() and any(folder.iterdir()):
        archived = ROOT/'accuracy/interrupted'/(folder.name+'-'+uuid.uuid4().hex)
        archived.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(archived)
    return None


def run():
    configure_environment()
    import torch
    from .cpu_prefetch_core import CpuHistory
    from .five_core_evaluation import _tensor_sha
    from .gamma_async_accuracy import _prior, _load_records, request_key
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_first_rms_ab_v1 import summarize
    from .local_single_cpu_core import CpuGateBank
    from .local_single_thread_audit import inspect_threads, inspect_new_thread

    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise RuntimeError('Pinned CPU-only Torch runtime is required')
    thread_observation = inspect_threads(1)
    fresh_thread_observation = inspect_new_thread(1)
    manifest, _, _, binding = _prior()
    reference_summary_path = REFERENCE/'summary.json'
    reference_summary = read_json(reference_summary_path)
    reference_config = read_json(REFERENCE/'config.json')
    if (not reference_summary.get('passed') or reference_summary.get('requests') != 50
            or reference_summary.get('events') != 80000
            or len(reference_summary.get('request_receipts', {})) != 50
            or reference_config.get('threads') != 4):
        raise ValueError('Complete four-thread CPU accuracy reference is required')
    precision = {'torch':torch.__version__, 'dtype':'bfloat16',
        'gate_dtype':'float32', 'device':'cpu', 'torch_threads':torch.get_num_threads(),
        'torch_interop_threads':torch.get_num_interop_threads(),
        'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'bf16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        'fp16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}
    sources = {name:sha_file(Path(__file__).with_name(name)) for name in (
        'cpu_background_accuracy.py', 'cpu_prefetch_core.py', 'gamma_async_cpu_index.py',
        'local_single_cpu_core.py', 'local_single_reference.py', 'history_evaluation.py')}
    identity = digest({'binding':binding, 'sources':sources, 'precision':precision,
                       'reference_summary_sha256':sha_file(reference_summary_path)})
    ROOT.mkdir(parents=True, exist_ok=True)
    space(32 << 20)
    config = ROOT/'accuracy/config.json'
    if config.exists() and read_json(config).get('identity') != identity:
        raise ValueError('One-thread replay identity changed')
    if not config.exists():
        atomic_json(config, {'identity':identity, 'source_sha256':sources,
            'source_binding':binding, 'precision':precision,
            'thread_observation':thread_observation, 'fresh_thread_observation':fresh_thread_observation,
            'thread_environment':{name:os.environ[name] for name in THREAD_VARIABLES},
            'reference_root':str(REFERENCE), 'reference_summary_sha256':sha_file(reference_summary_path),
            'reference_config_sha256':sha_file(REFERENCE/'config.json'),
            'traces':manifest['traces'], 'model_path':manifest['model_path'], 'at':now()})
    started = time.monotonic()
    records = _load_records(manifest, None)
    for record in records.values():
        record['dataset'] = 'gsm8k'
        if record['n_decode'] != 64:
            raise ValueError('Frozen experiment requires 64 decode events per request')
    gate = CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path']))
    history = CpuHistory([records[k] for k in sorted(records)], gate)
    setup_seconds = time.monotonic()-started
    receipts = {}; comparisons = []; differences = Counter(); mismatch_events = 0
    for rid in sorted(records):
        record = records[rid]; key = request_key(rid)
        reference_path, reference = _read_reference(rid, key, reference_summary)
        reference_sha = sha_file(reference_path)
        folder = ROOT/'accuracy/requests'/key
        rows = _resume(folder, identity, rid, reference_sha)
        if rows is None:
            request = history.for_request(record); rows = []
            with torch.inference_mode():
                for step in range(64):
                    request.begin_token(step);request.reveal('m', 0, record['ffn'][step, 0])
                    for layer in range(2, 27):
                        request.reveal('a', layer-1, record['a'][step, layer-1])
                        value = request.predict(layer, record['router_residual'][step, layer-2])
                        ref = reference[step, layer]
                        truth = record['expert_ids'][step, layer-1].tolist()
                        state_sha = _tensor_sha(value['state'])
                        if set(truth) != set(ref['truth_ids']):
                            raise ValueError('Frozen native route differs from trajectory')
                        mismatches = []
                        if value['candidate'] != ref['cpu_candidate']:mismatches.append('candidate')
                        if value['fallback_reason'] != ref['cpu_fallback']:mismatches.append('fallback')
                        if state_sha != ref['cpu_state_sha256']:mismatches.append('bf16_state')
                        if set(value['ids']) != set(ref['cpu_ids']):mismatches.append('top6_set')
                        rows.append({'request_id':rid, 'decode_step':step, 'target_layer':layer,
                            'scope':'cold_start' if step == 0 else 'main', 'candidate':value['candidate'],
                            'reference_candidate':ref['cpu_candidate'], 'fallback_reason':value['fallback_reason'],
                            'reference_fallback_reason':ref['cpu_fallback'], 'state_sha256':state_sha,
                            'reference_state_sha256':ref['cpu_state_sha256'], 'predicted_ids':value['ids'],
                            'reference_ids':ref['cpu_ids'], 'truth_ids':truth, 'differences':mismatches,
                            'raw_candidates':value['raw_candidates'], 'valid_candidates':value['valid_candidates']})
                        request.reveal('m', layer-1, record['ffn'][step, layer-1])
                    request.reveal('a', 26, record['a'][step, 26]);request.commit_token()
            request.end_request()
            if len(rows) != 1600:raise ValueError('Incomplete one-thread event grid')
            space(8 << 20);folder.mkdir(parents=True, exist_ok=True)
            path = folder/'events.jsonl.gz';partial = folder/'events.jsonl.gz.partial'
            with gzip.open(partial, 'wt', encoding='utf-8') as stream:
                for row in rows:stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
            partial.replace(path)
            count = sum(bool(row['differences']) for row in rows)
            atomic_json(folder/'complete.json', {'passed':count == 0, 'identity':identity,
                'request_id':rid, 'events':1600, 'mismatch_events':count,
                'reference_sha256':reference_sha, 'events_sha256':sha_file(path), 'at':now()})
        receipts[rid] = sha_file(folder/'complete.json')
        for row in rows:
            differences.update(row['differences']);mismatch_events += bool(row['differences'])
            comparisons.append({'request_id':rid, 'target_layer':row['target_layer'],
                'scope':row['scope'], 'a_ids':row['predicted_ids'],
                'b_ids':row['reference_ids'], 'truth_ids':row['truth_ids']})
        print(json.dumps({'stage':'one_thread_accuracy', 'requests':len(receipts),
                          'total':50, 'request_id':rid, 'mismatch_events':mismatch_events}), flush=True)
    if len(comparisons) != 80000 or torch.cuda.is_initialized():
        raise ValueError('Incomplete CPU-only 80,000-event replay')
    result = {'passed':mismatch_events == 0, 'identity':identity, 'device':'cpu', 'threads':1,
        'requests':50, 'events':80000, 'main_events':78750, 'cold_start_events':1250,
        'mismatch_events':mismatch_events, 'differences':dict(differences),
        'results':summarize(comparisons, draws=2000, seed=17), 'setup_seconds':setup_seconds,
        'wall_seconds':time.monotonic()-started, 'request_receipts':receipts,
        'cuda_initialized':torch.cuda.is_initialized(), 'precision':precision,
        'reference_summary_sha256':sha_file(reference_summary_path), 'at':now()}
    space(8 << 20);atomic_json(ROOT/'accuracy/summary.json', result)
    return {key:result[key] for key in ('passed', 'identity', 'requests', 'events', 'mismatch_events', 'differences')}


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    final = run();print(json.dumps(final), flush=True)
    if not final['passed']:raise SystemExit(1)
