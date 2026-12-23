"""CPU accuracy audit for true-BF16 incremental residual reconstruction.

The old sealed one-layer CPU predictions are the read-only A reference.  B
reconstructs each current token's true residual from one z1 anchor and real
branch updates.  A separate run of the actual FIFO actor uses already-ready
CPU packets; this does not test CUDA D2H, which the model smoke covers.
"""
import gzip
import json
import math
import random
import time
import traceback

from .common import atomic_json, check_lease, now, read_json, sha_file
from . import cpu_incremental_iteration as campaign


def _write_events(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    path, partial = folder/'events.jsonl.gz', folder/'events.jsonl.gz.partial'
    with gzip.open(partial, 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    partial.replace(path)
    return path


def _read_rows(folder, identity, rid, reference_sha=None):
    marker = folder/'complete.json'
    if not marker.exists():
        return None
    receipt, path = read_json(marker), folder/'events.jsonl.gz'
    if (receipt.get('passed') is not True or receipt.get('identity') != identity
            or receipt.get('request_id') != rid or receipt.get('events') != 1600
            or receipt.get('mismatch_events') != 0
            or sha_file(path) != receipt.get('events_sha256')
            or reference_sha is not None and receipt.get('baseline_events_sha256') != reference_sha):
        raise ValueError('Incremental accuracy request receipt differs')
    with gzip.open(path, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    grid = {(step, layer) for step in range(64) for layer in range(2, 27)}
    if (len(rows) != 1600 or {(r['decode_step'], r['target_layer']) for r in rows} != grid
            or any(r['request_id'] != rid for r in rows)):
        raise ValueError('Incremental accuracy event grid differs')
    return rows


def cpu_reference(rid):
    """The existing real-model worker's reference interface, bound to new B."""
    from .gamma_async_accuracy import request_key
    summary = read_json(campaign.ROOT/'accuracy/summary.json')
    folder = campaign.ROOT/'accuracy/requests'/request_key(rid)
    if (summary.get('passed') is not True
            or summary['request_receipts'].get(rid) != sha_file(folder/'complete.json')):
        raise ValueError('Incremental CPU reference is not sealed')
    rows = _read_rows(folder, summary['identity'], rid)
    return {(r['decode_step'], r['target_layer']): {
        'predicted_state_sha256': r['incremental_state_sha256'],
        'candidate': r['incremental_candidate'], 'fallback_reason': r['incremental_fallback'],
        'predicted_experts': r['incremental_ids']} for r in rows}


def _quantile(values, frac):
    position = (len(values)-1)*frac
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)


def quality(rows, layers=tuple(range(2, 27)), *, cold=False):
    """First average tokens within request/layer, then layers and requests."""
    names = ('baseline_recall', 'incremental_recall', 'baseline_exact', 'incremental_exact',
             'baseline_fallback', 'incremental_fallback')
    buckets = {}
    for row in rows:
        if (row['decode_step'] == 0) != cold or row['target_layer'] not in layers:
            continue
        truth, baseline, increment = (set(row[name]) for name in
                                     ('truth_ids', 'baseline_ids', 'incremental_ids'))
        if len(truth) != 6 or len(baseline) != 6 or len(increment) != 6:
            raise ValueError('Quality requires three valid Top6 sets')
        metrics = (len(baseline & truth)/6, len(increment & truth)/6,
                   float(baseline == truth), float(increment == truth),
                   float(row['baseline_fallback'] is not None),
                   float(row['incremental_fallback'] is not None))
        buckets.setdefault((row['request_id'], row['target_layer']), []).append(metrics)
    ids = sorted({rid for rid, _ in buckets})
    if len(ids) != 50 or any((rid, layer) not in buckets for rid in ids for layer in layers):
        raise ValueError('Quality must contain all50 requests and required layers')
    means, request_layer_rows = {}, []
    for rid in ids:
        values = []
        for layer in layers:
            part = buckets[rid, layer]
            avg = [sum(v[i] for v in part)/len(part) for i in range(len(names))]
            values.append(avg)
            request_layer_rows.append({'request_id': rid, 'target_layer': layer, 'events': len(part),
                                       **dict(zip(names, avg))})
        means[rid] = {name: sum(v[i] for v in values)/len(values) for i, name in enumerate(names)}
    result = {'requests': 50, 'target_layers': list(layers), 'scope': 'cold_start' if cold else 'main',
              'events': sum(len(v) for v in buckets.values()),
              **{name: sum(means[rid][name] for rid in ids)/50 for name in names}}
    rng, paired = random.Random(17), {}
    for metric in ('recall', 'exact'):
        deltas = {rid: means[rid]['incremental_'+metric]-means[rid]['baseline_'+metric] for rid in ids}
        draws = sorted(sum(deltas[rng.choice(ids)] for _ in ids)/50 for _ in range(2000))
        paired[metric] = {'mean': sum(deltas.values())/50,
                          '95ci': [_quantile(draws, .025), _quantile(draws, .975)]}
    result['incremental_minus_baseline'] = paired
    return result, request_layer_rows


class CpuReadyIncrementalPool:
    """Protocol fixture: no CUDA operations and no claimed D2H verification."""
    def __init__(self):
        import torch
        # Same existing capacity and out-row layout as the production input
        # pool, but ordinary CPU storage: no pinning and no CUDA context.
        self.storage = torch.empty((64, 77, 2048), dtype=torch.bfloat16, device='cpu')
        self.prepared = self.logical_vectors = self.input_bytes = 0

    def prepare(self, packet):
        import torch
        if packet.kind not in ('begin', 'predict', 'finish'):
            raise ValueError('Unknown incremental fixture packet')
        if packet.kind != 'begin':
            seed = packet.kind == 'predict' and packet.layer == 2
            names = ('m', 'a', 'z') if seed else ('m', 'a')
            if not seed and packet.z is not None:
                raise ValueError('Only target2 may supply a true residual anchor')
            offset = 75 if packet.kind == 'finish' else 3*(packet.layer-2)
            for index, name in enumerate(names):
                value = getattr(packet, name)
                if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                        or value.dtype != torch.bfloat16 or value.numel() != 2048):
                    raise ValueError('Expected native BF16 CPU-ready inputs')
                row = self.storage[packet.step, offset+index]
                row.copy_(value.reshape(-1))
                object.__setattr__(packet, name, row)
            self.logical_vectors += len(names)
            self.input_bytes += len(names)*4096
        self.prepared += 1

    def stats(self):
        return {'fixture': 'already-ready CPU inputs', 'gpu_operations': False,
                'prepared_packets': self.prepared, 'logical_vectors': self.logical_vectors,
                'input_bytes': self.input_bytes, 'pinned_bytes': 0,
                'fixture_cpu_storage_bytes': self.storage.untyped_storage().nbytes()}


def _same_bits(left, right):
    import torch
    return torch.equal(left.reshape(-1).view(torch.int16), right.reshape(-1).view(torch.int16))


def _validate_prediction(value, reference, state_sha):
    fields = []
    if value['candidate'] != reference['candidate']: fields.append('candidate')
    if value['fallback_reason'] != reference['fallback_reason']: fields.append('fallback')
    if state_sha != reference['state_sha256']: fields.append('bf16_prediction_state')
    if value['ids'] != reference['predicted_ids']: fields.append('ordered_top6')
    for field in ('raw_candidates', 'valid_candidates'):
        if value[field] != reference[field]: fields.append(field)
    if fields:
        raise ValueError('Incremental prediction differs: '+','.join(fields))


def run(lease_path):
    from .cpu_background_accuracy import configure_environment
    configure_environment()
    import torch
    from .cpu_incremental_actor import IncrementalActor, RealResidual
    from .cpu_native_core import NativeCpuHistory
    from .cpu_native_replay import _reference, REFERENCE
    from .five_core_evaluation import _tensor_sha
    from .gamma_async_accuracy import _prior, _load_records, request_key
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .local_single_packet import Packet
    from .local_single_thread_audit import inspect_threads, inspect_new_thread
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Expected pinned CPU-only runtime')
    check_lease(lease_path); campaign.space(32 << 20)
    frozen = read_json(campaign.ROOT/'run_config.json'); identity = frozen['identity']
    if frozen['sources'] != campaign.campaign.sources() or frozen['parent_evidence'] != campaign.evidence():
        raise ValueError('Frozen incremental method changed')
    manifest, _, _, source_binding = _prior()
    old = read_json(REFERENCE/'summary.json')
    if (old.get('passed') is not True or old.get('requests') != 50
            or old.get('events') != 80000 or old.get('mismatch_events') != 0):
        raise ValueError('Old strict one-layer CPU reference is incomplete')
    out = campaign.ROOT/'accuracy'; out.mkdir(parents=True, exist_ok=True)
    atomic_json(out/'config.json', {'identity': identity, 'sources': frozen['sources'],
        'source_binding': source_binding, 'traces': manifest['traces'], 'model_path': manifest['model_path'],
        'baseline_summary': str(REFERENCE/'summary.json'),
        'baseline_summary_sha256': sha_file(REFERENCE/'summary.json'),
        'baseline_policy': 'Reuse sealed one-layer CPU events, re-execute all incremental B events.',
        'residual_policy': 'Per token true z1 seed; BF16(BF16(zprevious+true_m)+true_a).',
        'threads': 1, 'actual_threads': inspect_threads(1), 'fresh_thread': inspect_new_thread(1),
        'cuda_initialized': False, 'at': now()})
    started = time.monotonic(); records = _load_records(manifest, lease_path)
    for record in records.values():
        record['dataset'] = 'gsm8k'
        if record['n_decode'] != 64: raise ValueError('Expected64 true decode per request')
    history = NativeCpuHistory([records[rid] for rid in sorted(records)],
        CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path'])), lease_path=lease_path)
    setup_seconds = time.monotonic()-started
    receipts, actor_receipts, combined = {}, {}, []
    for rid in sorted(records):
        check_lease(lease_path); campaign.space(8 << 20)
        record, key = records[rid], request_key(rid)
        prior, prior_sha, prior_receipt_sha = _reference(rid, key, old)
        folder = out/'requests'/key; rows = _read_rows(folder, identity, rid, prior_sha)
        if rows is None:
            if folder.exists() and any(folder.iterdir()):
                raise ValueError('Unsealed incremental request evidence requires diagnosis')
            request, accumulator, rows = history.for_request(record), RealResidual(), []
            try:
                with torch.inference_mode():
                    for step in range(64):
                        request.begin_token(step); accumulator.begin_token(step)
                        for layer in range(2, 27):
                            m, a = record['ffn'][step, layer-2], record['a'][step, layer-1]
                            truth_z = record['router_residual'][step, layer-2]
                            rebuilt = accumulator.accept(layer, m, a, truth_z if layer == 2 else None)
                            if not _same_bits(rebuilt, truth_z):
                                raise ValueError(f'True BF16 residual mismatch: {rid},step{step},target{layer}')
                            request.reveal('ffn', layer-2, m); request.reveal('a', layer-1, a)
                            value = request.first(layer, rebuilt); reference = prior[step, layer]
                            state_sha = _tensor_sha(value['state'])
                            _validate_prediction(value, reference, state_sha)
                            truth = record['expert_ids'][step, layer-1].tolist()
                            if truth != reference['truth_ids']: raise ValueError('Native expert labels changed')
                            rows.append({'request_id': rid, 'decode_step': step, 'target_layer': layer,
                                'scope': 'cold_start' if step == 0 else 'main',
                                'true_z_sha256': _tensor_sha(truth_z), 'rebuilt_z_sha256': _tensor_sha(rebuilt),
                                'incremental_ids': value['ids'], 'incremental_state_sha256': state_sha,
                                'incremental_candidate': value['candidate'], 'incremental_fallback': value['fallback_reason'],
                                'baseline_ids': reference['predicted_ids'], 'baseline_state_sha256': reference['state_sha256'],
                                'baseline_candidate': reference['candidate'], 'baseline_fallback': reference['fallback_reason'],
                                'raw_candidates': value['raw_candidates'], 'valid_candidates': value['valid_candidates'],
                                'truth_ids': truth})
                        accumulator.finish_token()
                        request.reveal('m', 25, record['ffn'][step, 25])
                        request.reveal('a', 26, record['a'][step, 26]); request.commit_token()
                request.end_request()
                path = _write_events(folder, rows)
                atomic_json(folder/'complete.json', {'passed': True, 'identity': identity,
                    'request_id': rid, 'events': len(rows), 'mismatch_events': 0,
                    'residual_bit_mismatches': 0, 'events_sha256': sha_file(path),
                    'baseline_events_sha256': prior_sha, 'baseline_receipt_sha256': prior_receipt_sha, 'at': now()})
            except BaseException as error:
                atomic_json(folder/'failure.json', {'passed': False, 'identity': identity, 'request_id': rid,
                    'exception': repr(error), 'traceback': traceback.format_exc(),
                    'completed_events': len(rows), 'at': now()})
                raise
        receipts[rid] = sha_file(folder/'complete.json'); combined.extend(rows)
        expected = {(r['decode_step'], r['target_layer']): r for r in rows}
        afolder = campaign.ROOT/'async_replay'/key; marker = afolder/'complete.json'
        serial_sha = sha_file(folder/'events.jsonl.gz')
        if marker.exists():
            saved = read_json(marker)
            if (saved.get('passed') is not True or saved.get('identity') != identity
                    or saved.get('events') != 1600 or saved.get('mismatch_events') != 0
                    or saved.get('serial_events_sha256') != serial_sha
                    or sha_file(afolder/'events.jsonl.gz') != saved.get('events_sha256')):
                raise ValueError('Resumed incremental actor proof differs')
        else:
            if afolder.exists() and any(afolder.iterdir()):
                raise ValueError('Unsealed incremental actor evidence requires diagnosis')
            request, states, zhashes, actor = history.for_request(record), {}, {}, None
            pool = CpuReadyIncrementalPool()
            class Observed:
                def begin_token(self, step): request.begin_token(step); self.step = step
                def reveal(self, *args): return request.reveal(*args)
                def first(self, layer, z):
                    truth_z = record['router_residual'][self.step, layer-2]
                    if not _same_bits(z, truth_z):
                        raise ValueError('Actual actor reconstructed a different true residual')
                    value = request.first(layer, z); ref = expected[self.step, layer]
                    state = _tensor_sha(value['state']); states[self.step, layer] = state
                    zhashes[self.step, layer] = _tensor_sha(z)
                    if (state != ref['incremental_state_sha256'] or value['ids'] != ref['incremental_ids']
                            or value['candidate'] != ref['incremental_candidate']
                            or value['fallback_reason'] != ref['incremental_fallback']):
                        raise ValueError('Actual incremental actor differs from serial prediction')
                    return value
                def finish_token(self): return request.commit_token()
            try:
                actor = IncrementalActor(Observed(), pool, lease_path=lease_path)
                for step in range(64):
                    actor.submit(Packet('begin', step))
                    for layer in range(2, 27):
                        actor.submit(Packet('predict', step, layer=layer,
                            m=record['ffn'][step, layer-2], a=record['a'][step, layer-1],
                            z=record['router_residual'][step, layer-2] if layer == 2 else None,
                            snapshot_bytes=(3 if layer == 2 else 2)*4096, branch_bytes=8192))
                    actor.submit(Packet('finish', step, m=record['ffn'][step, 25],
                        a=record['a'][step, 26], snapshot_bytes=8192, branch_bytes=8192))
                delivered, queue = actor.finish(); request.end_request()
                if (len(delivered) != 1600 or len(states) != 1600 or pool.prepared != 1728
                        or pool.logical_vectors != 64*53 or pool.input_bytes != 64*53*4096):
                    raise ValueError('Incremental actor coverage/traffic differs')
                for value in delivered:
                    ref = expected[value['step'], value['layer']]
                    if (value['ids'] != ref['incremental_ids'] or value['candidate'] != ref['incremental_candidate']
                            or value['fallback_reason'] != ref['incremental_fallback']):
                        raise ValueError('Delivered incremental predictions differ')
                    value.update(state_sha256=states[value['step'], value['layer']],
                                 rebuilt_z_sha256=zhashes[value['step'], value['layer']])
                apath = _write_events(afolder, delivered)
                atomic_json(marker, {'passed': True, 'identity': identity, 'request_id': rid, 'events': 1600,
                    'mismatch_events': 0, 'residual_bit_mismatches': 0,
                    'serial_events_sha256': serial_sha, 'events_sha256': sha_file(apath), 'queue': queue,
                    'scope': 'Actual FIFO actor with CPU-ready inputs; D2H is not exercised.', 'at': now()})
            except BaseException as error:
                first = traceback.format_exc()
                if actor is not None and actor.worker.is_alive():
                    try: actor.finish()
                    except BaseException as cleanup: error.add_note('Actor cleanup: '+repr(cleanup))
                atomic_json(afolder/'failure.json', {'passed': False, 'identity': identity, 'request_id': rid,
                    'exception': repr(error), 'traceback': first, 'at': now()})
                raise
        actor_receipts[rid] = sha_file(marker)
        print(json.dumps({'stage': 'incremental_cpu_accuracy_and_actor', 'requests': len(receipts),
                          'total': 50, 'request_id': rid}), flush=True)
    if len(combined) != 80000 or len(receipts) != 50 or torch.cuda.is_initialized():
        raise ValueError('Fresh incremental CPU80,000-event panel is incomplete')
    results, request_layer_rows = {}, []
    for cold in (False, True):
        name = 'cold_start' if cold else 'main'
        results[name], part = quality(combined, cold=cold)
        request_layer_rows.extend(dict(row, scope=name) for row in part)
    from .cpu_overlap_report import _csv
    _csv(out/'quality_by_request_layer.csv', request_layer_rows)
    layer_rows = []
    for scope in ('main', 'cold_start'):
        for layer in range(2, 27):
            part = [r for r in request_layer_rows if r['scope'] == scope and r['target_layer'] == layer]
            names = ('baseline_recall', 'incremental_recall', 'baseline_exact', 'incremental_exact',
                     'baseline_fallback', 'incremental_fallback')
            layer_rows.append({'scope': scope, 'target_layer': layer, 'requests': 50,
                'events': sum(r['events'] for r in part),
                **{name: sum(r[name] for r in part)/50 for name in names}})
    _csv(out/'quality_by_layer.csv', layer_rows)
    set_differences = sum(set(r['baseline_ids']) != set(r['incremental_ids']) for r in combined)
    summary = {'passed': True, 'identity': identity, 'requests': 50, 'events': 80000,
        'main_events': 78750, 'cold_start_events': 1250, 'results': results,
        'mismatch_events': 0, 'residual_bit_mismatches': 0, 'candidate_differences': 0,
        'fallback_differences': 0, 'prediction_state_differences': 0, 'ordered_top6_differences': 0,
        'prediction_set_differences': set_differences,
        'request_receipts': receipts, 'setup_seconds': setup_seconds,
        'wall_seconds': time.monotonic()-started, 'device': 'cpu', 'threads': 1,
        'baseline_reused': True, 'cuda_initialized': False, 'at': now()}
    atomic_json(out/'summary.json', summary)
    atomic_json(campaign.ROOT/'async_replay/complete.json', {'passed': True, 'identity': identity,
        'requests': 50, 'events': 80000, 'mismatch_events': 0, 'residual_bit_mismatches': 0,
        'request_receipts': actor_receipts, 'serial_summary_sha256': sha_file(out/'summary.json'),
        'device': 'cpu', 'cuda_initialized': False,
        'scope': 'Actual FIFO actor with already-ready CPU packets; true D2H is model-smoke only.', 'at': now()})
    return summary
