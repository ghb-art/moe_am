"""Read-only trajectory replay of the CPU local predictor."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

from .common import atomic_json, digest, now, sha_file
from .cpu_prefetch_core import CpuHistory

ROOT = Path('/opt/moe/data/results/deepseek_cpu_prefetch_v1')
PRIOR = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
LIMIT = 512 << 20


def space(extra=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if tree_bytes(ROOT) + extra > LIMIT:
        raise RuntimeError('CPU prefetch results exceed 512 MiB')
    # /data itself may be the container overlay; results use this bind mount.
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30) + extra:
        raise RuntimeError('20 GiB disk reserve reached')
    v2_budget(extra, limit_bytes=32 << 30)


def run():
    import torch
    from .gamma_async_accuracy import _prior, _load_records, request_key
    from .gamma_async_full_accuracy import _rows
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .five_core_evaluation import _tensor_sha
    from .local_first_rms_ab_v1 import summarize
    torch.set_num_threads(4)
    if torch.get_num_threads() != 4 or torch.__version__ != '2.11.0+cu130':
        raise RuntimeError('The pinned runtime and four Torch threads are required')
    manifest, _, _, binding = _prior()
    full = PRIOR/'accuracy/full_devices/complete.json'
    old = json.loads(full.read_text())
    if old.get('passed') is not True or len(old.get('request_receipts', {})) != 50:
        raise ValueError('The old CPU/GPU reference panel is incomplete')
    source = Path(__file__).parent
    identity = digest({'binding': binding, 'reference': sha_file(full),
                       'core': sha_file(source/'cpu_prefetch_core.py'),
                       'worker': sha_file(__file__), 'threads': 4})
    ROOT.mkdir(parents=True, exist_ok=True); space(32 << 20)
    config = ROOT/'accuracy/config.json'
    if config.exists() and json.loads(config.read_text())['identity'] != identity:
        raise ValueError('Existing CPU accuracy identity differs')
    if not config.exists():
        atomic_json(config, {'identity': identity, 'source': binding,
                             'reference_sha256': sha_file(full), 'model': manifest['model_path'],
                             'core_sha256': sha_file(source/'cpu_prefetch_core.py'),
                             'worker_sha256': sha_file(__file__), 'threads': 4, 'at': now()})
    t0 = time.monotonic()
    records = _load_records(manifest, None)
    for row in records.values(): row['dataset'] = 'gsm8k'
    gate = CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path']))
    history = CpuHistory([records[k] for k in sorted(records)], gate)
    setup_seconds = time.monotonic()-t0
    comparisons = []; receipts = {}
    for rid in sorted(records):
        record = records[rid]; key = request_key(rid)
        folder = ROOT/'accuracy/requests'/key; marker = folder/'complete.json'
        source_path = PRIOR/'accuracy/full_devices/requests'/key/'events.jsonl.gz'
        source_marker = json.loads((source_path.parent/'complete.json').read_text())
        if sha_file(source_path) != source_marker['events_sha256']:
            raise ValueError('Prior reference event SHA differs')
        prior = {(r['decode_step'], r['target_layer']):r for r in _rows(source_path)}
        if marker.exists():
            saved = json.loads(marker.read_text())
            target = folder/'events.jsonl.gz'
            if (saved['identity'] != identity or saved['request_id'] != rid
                    or saved['reference_sha256'] != sha_file(source_path)
                    or saved['events_sha256'] != sha_file(target)):
                raise ValueError('Existing accuracy receipt differs')
            with gzip.open(target, 'rt') as stream: rows = [json.loads(x) for x in stream]
        else:
            request = history.for_request(record, audit=True); rows=[]
            with torch.inference_mode():
                for step in range(record['n_decode']):
                    request.begin_token(step);request.reveal('m', 0, record['ffn'][step, 0])
                    for layer in range(2, 27):
                        request.reveal('a', layer-1, record['a'][step, layer-1])
                        result = request.predict(layer, record['router_residual'][step, layer-2])
                        ref = prior[step, layer]
                        truth = record['expert_ids'][step, layer-1].tolist()
                        if set(truth) != set(ref['truth_ids']):
                            raise ValueError('Saved native labels differ')
                        rows.append({'request_id': rid, 'decode_step': step, 'target_layer': layer,
                            'scope': 'cold_start' if step == 0 else 'main',
                            'cpu_candidate': result['candidate'], 'gpu_candidate': ref['gpu_candidate'],
                            'old_cpu_candidate': ref['cpu_candidate'],
                            'cpu_fallback': result['fallback_reason'], 'gpu_fallback': ref['gpu_fallback'],
                            'old_cpu_fallback': ref['cpu_fallback'],
                            'cpu_state_sha256': _tensor_sha(result['state']),
                            'gpu_state_sha256': ref['gpu_state_sha256'],
                            'old_cpu_state_sha256': ref['cpu_state_sha256'],
                            'cpu_ids': result['ids'], 'gpu_ids': ref['gpu_ids'],
                            'old_cpu_ids': ref['cpu_ids'], 'truth_ids': truth,
                            'prior_query_key_max_abs_cpu_gpu': ref.get('query_key_max_abs'),
                            'raw_candidates': result['raw_candidates'],
                            'valid_candidates': result['valid_candidates']})
                        request.reveal('m', layer-1, record['ffn'][step, layer-1])
                    request.reveal('a', 26, record['a'][step, 26]);request.commit_token()
            request.end_request()
            if len(rows) != 1600: raise ValueError('Incomplete request event grid')
            space(8 << 20);folder.mkdir(parents=True, exist_ok=True)
            target = folder/'events.jsonl.gz';temporary = folder/'events.jsonl.gz.partial'
            with gzip.open(temporary, 'wt', encoding='utf-8') as stream:
                for row in rows:stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
            temporary.replace(target)
            atomic_json(marker, {'passed': True, 'identity': identity, 'request_id': rid,
                'events': len(rows), 'reference_sha256': sha_file(source_path),
                'events_sha256': sha_file(target), 'at': now()})
        receipts[rid] = sha_file(marker)
        comparisons.extend({'request_id':r['request_id'], 'target_layer':r['target_layer'],
            'scope':r['scope'], 'a_ids':r['cpu_ids'], 'b_ids':r['gpu_ids'],
            'truth_ids':r['truth_ids']} for r in rows)
        print(json.dumps({'stage':'accuracy','requests':len(receipts),'total':50,'id':rid}),flush=True)
    if len(comparisons) != 80000: raise ValueError('Expected 80,000 events')
    result=summarize(comparisons, draws=2000, seed=17)
    space(8 << 20)
    atomic_json(ROOT/'accuracy/summary.json', {'passed':True,'identity':identity,'requests':50,
        'events':80000,'main_events':78750,'setup_seconds':setup_seconds,'results':result,
        'request_receipts':receipts,'at':now()})
    return {'passed':True,'identity':identity,'requests':50,'events':80000}


if __name__ == '__main__':
    argparse.ArgumentParser().parse_args()
    print(json.dumps(run()), flush=True)
