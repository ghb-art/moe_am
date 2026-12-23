"""Independent evaluation of fixed histories on the old fifty GSM8K traces.

No current-request online history is created. This is an explicit coarse-only
comparison, not a rerun of the earlier online 89.7% reference experiment.
"""
import gzip
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from .common import atomic_json, check_lease, sha_file
from .coarse_history import LAYERS, OfflineHistory


def context(model_path):
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .history_bitwidth_native import load
    from .cpu_native_core import numpy_blas_provider
    return CpuGammaGate(CpuGateBank.from_checkpoint(model_path)),load(),numpy_blas_provider()


def load_evaluation(item):
    from safetensors import safe_open
    if sha_file(item['trace_path']) != item['trace_sha256']:
        raise ValueError('Independent GSM8K evaluation trace changed')
    with safe_open(item['trace_path'],framework='pt',device='cpu') as handle:
        result = {name:handle.get_tensor(name) for name in
                  ('a','ffn','router_residual','expert_ids')}
    result.update(id=str(item['id']),document_group=item['document_group'])
    d = item['n_decode']
    if tuple(result['a'].shape)!=(d,27,2048) or tuple(result['ffn'].shape)!=(d,27,2048):
        raise ValueError('Evaluation native branch shape changed')
    return result


def replay(history, record, *, steps=None, measure=False, guard=lambda:None):
    """Read only current legal queries; truth is scored after predict returns."""
    import numpy as np
    import torch
    from .cpu_incremental_actor import RealResidual
    pred = history.for_request(record['id'],record['document_group'])
    residual = RealResidual()
    count = record['a'].shape[0] if steps is None else min(steps,record['a'].shape[0])
    rows, event_times, token_times = [], [], []
    start = time.perf_counter_ns()
    with torch.inference_mode():
        for step in range(count):
            guard()
            ts = time.perf_counter_ns()
            pred.begin_token(step); residual.begin_token(step)
            for layer in LAYERS:
                es = time.perf_counter_ns()
                m,a = record['ffn'][step,layer-2],record['a'][step,layer-1]
                z = residual.accept(layer,m,a,record['router_residual'][step,0] if layer==2 else None)
                value = pred.predict(layer,z,a,m)
                elapsed = (time.perf_counter_ns()-es)/1e3
                # CPU ID availability is the timing endpoint, never GPU launch.
                if measure:
                    event_times.append((step,layer,elapsed,value['raw_candidates'],value['valid_candidates']))
                else:
                    expected = record['router_residual'][step,layer-2]
                    if not torch.equal(z.view(torch.int16),expected.view(torch.int16)):
                        raise ValueError('Native BF16 true residual reconstruction differs')
                    truth = record['expert_ids'][step,layer-1].tolist()
                    hit = len(set(truth)&set(value['ids']))
                    state = value['state'].reshape(-1).view(torch.uint16).numpy().tobytes()
                    rows.append({'request_id':record['id'],'decode_step':step,'target_layer':layer,
                        'scope':'cold' if step==0 else 'main','ids':value['ids'],'truth_ids':truth,
                        'recall_at6':hit/6,'exact_set':int(hit==6),
                        'candidate':value['candidate'],'fallback_reason':value['fallback_reason'],
                        'score':value['score'],'raw_candidates':value['raw_candidates'],
                        'valid_candidates':value['valid_candidates'],
                        'state_sha256':hashlib.sha256(state).hexdigest()})
            pred.finish_token();residual.finish_token()
            token_times.append((step,(time.perf_counter_ns()-ts)/1e3))
    pred.close()
    return {'rows':rows,'events_us':np.asarray(event_times,dtype=np.float64),
            'tokens_us':np.asarray(token_times,dtype=np.float64),
            'wall_ms':(time.perf_counter_ns()-start)/1e6}


def request_metrics(rows):
    result = []
    for scope in ('main','cold'):
        for layer in LAYERS:
            part = [r for r in rows if r['scope']==scope and r['target_layer']==layer]
            result.append({'request_id':rows[0]['request_id'] if rows else None,
                'scope':scope,'target_layer':layer,'events':len(part),
                'recall_at6':statistics.mean(r['recall_at6'] for r in part) if part else None,
                'exact_set_rate':statistics.mean(r['exact_set'] for r in part) if part else None,
                'fallback_rate':statistics.mean(r['fallback_reason'] is not None for r in part) if part else None})
    return result


def evaluate(bank_path, source_manifest, output, model_path, *, lease=None):
    import torch
    from .coarse_layout import open_bank
    from .cpu_overlap_report import _csv
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    guard = lambda:check_lease(lease)
    bank = open_bank(bank_path,budget=10<<30)
    manifest = json.loads(Path(source_manifest).read_text())
    if manifest.get('model_revision')!=bank['manifest']['provenance']['model_revision']:
        raise ValueError('Bank and evaluation model revisions differ')
    gate,module,provider = context(model_path)
    history = OfflineHistory(bank,gate,module,provider)
    all_metrics, receipts = [], {}
    binding = {'bank_sha256':sha_file(Path(bank_path)/'manifest.json'),
               'evaluation_sha256':sha_file(source_manifest),'online_history':False}
    for item in sorted(manifest['traces'],key=lambda x:str(x['id'])):
        guard()
        folder = output/hashlib.sha256(item['id'].encode()).hexdigest()[:24]
        folder.mkdir(exist_ok=True)
        seal = folder/'complete.json'
        if seal.exists():
            proof = json.loads(seal.read_text())
            if proof['binding']!=binding or not proof.get('passed'):
                raise ValueError('Existing accuracy receipt identity differs')
            for name,expected in proof['outputs'].items():
                if sha_file(folder/name)!=expected:
                    raise ValueError('Existing prediction output changed')
        else:
            record = load_evaluation(item)
            result = replay(history,record,guard=guard)
            with gzip.open(folder/'events.jsonl.gz','wt') as stream:
                for row in result['rows']:
                    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            atomic_json(folder/'metrics.json',request_metrics(result['rows']))
            atomic_json(seal,{'passed':True,'binding':binding,'request_id':item['id'],
                'events':len(result['rows']),'outputs':{name:sha_file(folder/name)
                     for name in ('events.jsonl.gz','metrics.json')}})
            del record,result
        all_metrics.extend(json.loads((folder/'metrics.json').read_text()))
        receipts[item['id']] = sha_file(seal)
        print(json.dumps({'phase':'coarse_accuracy','requests':len(receipts),
                          'total':len(manifest['traces']),'bank':str(bank_path)}),flush=True)
    _csv(output/'by_request_layer.csv',all_metrics)
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU-only representative evaluation initialized CUDA')
    atomic_json(output/'complete.json',{'passed':True,'binding':binding,'request_count':len(receipts),
        'request_receipts':receipts,'metrics_sha256':sha_file(output/'by_request_layer.csv')})


def bootstrap_delta(full, coarse, *, seed=17, repetitions=2000):
    """Paired request bootstrap; layers first averaged within each request."""
    import numpy as np
    def per_request(rows):
        out = {}
        for row in rows:
            if row['scope']=='main' and row['recall_at6'] is not None:
                out.setdefault(row['request_id'],[]).append(row)
        return {rid:{key:statistics.mean(r[key] for r in part)
                     for key in ('recall_at6','exact_set_rate','fallback_rate')}
                for rid,part in out.items()}
    a,b = per_request(full),per_request(coarse)
    if set(a)!=set(b) or not a:
        raise ValueError('Paired bank comparison requires the same nonempty requests')
    ids = sorted(a)
    rng = random.Random(seed)
    draws = np.asarray([[rng.randrange(len(ids)) for _ in ids] for _ in range(repetitions)])
    result = {}
    for key in ('recall_at6','exact_set_rate','fallback_rate'):
        delta = np.asarray([b[r][key]-a[r][key] for r in ids],np.float64)
        sampled = delta[draws].mean(axis=1)
        result[key] = {'coarse_minus_full':float(delta.mean()),
                       'ci95':np.quantile(sampled,[.025,.975]).tolist()}
    return result
