"""Fresh CPU two-layer accuracy and actual FIFO-actor equivalence over50 traces."""
import gzip
import json
import math
from pathlib import Path
import random
import time
import traceback

from .common import atomic_json, check_lease, now, read_json, sha_file
from . import cpu_twoahead_iteration as campaign


def _write_events(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'events.jsonl.gz'; partial = folder/'events.jsonl.gz.partial'
    with gzip.open(partial, 'wt') as stream:
        for row in rows: stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    partial.replace(target)
    return target


def _read_rows(folder, identity, rid):
    marker = folder/'complete.json'
    if not marker.exists(): return None
    receipt = read_json(marker); path = folder/'events.jsonl.gz'
    if (not receipt.get('passed') or receipt.get('identity') != identity or receipt.get('request_id') != rid
            or receipt.get('events') != 1600 or sha_file(path) != receipt.get('events_sha256')):
        raise ValueError('Resumed two-layer request receipt differs')
    with gzip.open(path, 'rt') as stream: rows = [json.loads(line) for line in stream]
    expected = {(step, layer) for step in range(64) for layer in range(2, 27)}
    if len(rows) != 1600 or {(r['decode_step'], r['target_layer']) for r in rows} != expected:
        raise ValueError('Resumed two-layer request grid differs')
    return rows


def cpu_reference(rid):
    from .gamma_async_accuracy import request_key
    summary = read_json(campaign.ROOT/'accuracy/summary.json')
    folder = campaign.ROOT/'accuracy/requests'/request_key(rid)
    if summary['request_receipts'].get(rid) != sha_file(folder/'complete.json'):
        raise ValueError('New CPU reference receipt changed')
    rows = _read_rows(folder, summary['identity'], rid)
    return {(r['decode_step'], r['target_layer']): {
        'predicted_state_sha256': r['cpu_state_sha256'], 'candidate': r['cpu_candidate'],
        'fallback_reason': r['cpu_fallback'], 'predicted_experts': r['cpu_ids']} for r in rows}


def quality(rows, layers, *, cold=False):
    """Request and target-layer equal; paired bootstrap over50 requests."""
    buckets = {}
    for row in rows:
        if (row['decode_step'] == 0) != cold or row['target_layer'] not in layers: continue
        truth, one, two = set(row['truth_ids']), set(row['oneahead_ids']), set(row['cpu_ids'])
        if len(truth) != 6 or len(one) != 6 or len(two) != 6: raise ValueError('Invalid quality Top6')
        metrics = (len(one & truth)/6, len(two & truth)/6, float(one == truth), float(two == truth),
                   float(row['oneahead_fallback'] is not None), float(row['cpu_fallback'] is not None))
        buckets.setdefault((row['request_id'], row['target_layer']), []).append(metrics)
    ids = sorted({rid for rid, _ in buckets})
    if len(ids) != 50 or any((rid, layer) not in buckets for rid in ids for layer in layers):
        raise ValueError('Quality must cover all50 requests and specified target layers')
    names = ('oneahead_recall', 'twoahead_recall', 'oneahead_exact', 'twoahead_exact',
             'oneahead_fallback', 'twoahead_fallback')
    means = {}
    layer_rows = []
    for rid in ids:
        values = []
        for layer in layers:
            bucket = buckets[rid, layer]
            avg = [sum(v[i] for v in bucket)/len(bucket) for i in range(len(names))]
            values.append(avg)
            layer_rows.append({'request_id': rid, 'target_layer': layer, 'events': len(bucket),
                               **dict(zip(names, avg))})
        means[rid] = {name: sum(v[i] for v in values)/len(values) for i, name in enumerate(names)}
    result = {'requests': 50, 'target_layers': list(layers), 'scope': 'cold_start' if cold else 'main',
              'events': sum(len(v) for v in buckets.values()),
              **{name: sum(means[rid][name] for rid in ids)/50 for name in names}}
    rng = random.Random(17); paired = {}
    for metric in ('recall', 'exact'):
        delta = {rid: means[rid]['twoahead_'+metric]-means[rid]['oneahead_'+metric] for rid in ids}
        draws = sorted(sum(delta[rng.choice(ids)] for _ in ids)/50 for _ in range(2000))
        def q(frac):
            p = (len(draws)-1)*frac; lo, hi = math.floor(p), math.ceil(p)
            return draws[lo]+(draws[hi]-draws[lo])*(p-lo)
        paired[metric] = {'mean': sum(delta.values())/50, '95ci': [q(.025), q(.975)]}
    result['twoahead_minus_oneahead'] = paired
    return result, layer_rows


def run(lease_path):
    from .cpu_background_accuracy import configure_environment
    configure_environment()
    import torch
    from .cpu_twoahead_core import TwoAheadCpuHistory
    from .cpu_twoahead_actor import TwoAheadActor
    from .cpu_background_replay import CpuReadyPool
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
        raise ValueError('Frozen new method changed before accuracy')
    manifest, _, _, source_binding = _prior()
    old = read_json(REFERENCE/'summary.json')
    if not old.get('passed') or old.get('events') != 80000 or old.get('mismatch_events') != 0:
        raise ValueError('Old one-layer CPU reference is incomplete')
    out = campaign.ROOT/'accuracy'; out.mkdir(parents=True, exist_ok=True)
    atomic_json(out/'config.json', {'identity': identity, 'sources': frozen['sources'],
        'source_binding': source_binding, 'traces': manifest['traces'], 'model_path': manifest['model_path'],
        'old_oneahead_summary_sha256': sha_file(REFERENCE/'summary.json'),
        'threads': 1, 'actual_threads': inspect_threads(1), 'fresh_thread': inspect_new_thread(1),
        'cuda_initialized': False, 'at': now()})
    started = time.monotonic(); records = _load_records(manifest, lease_path)
    for record in records.values():
        record['dataset'] = 'gsm8k'
        if record['n_decode'] != 64: raise ValueError('Expected64 real decode per request')
    history = TwoAheadCpuHistory([records[rid] for rid in sorted(records)],
                                CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path'])), lease_path=lease_path)
    setup_seconds = time.monotonic()-started
    receipts, actor_receipts, combined = {}, {}, []
    for rid in sorted(records):
        check_lease(lease_path); campaign.space(8 << 20)
        record = records[rid]; key = request_key(rid)
        prior, prior_sha, _ = _reference(rid, key, old)
        folder = out/'requests'/key; rows = _read_rows(folder, identity, rid)
        if rows is None:
            if folder.exists() and any(folder.iterdir()): raise ValueError('Unsealed accuracy evidence requires diagnosis')
            request = history.for_request(record); rows = []
            with torch.inference_mode():
                for step in range(64):
                    request.begin_token(step)
                    for packet in range(2, 27):
                        request.reveal('m', packet-2, record['ffn'][step, packet-2])
                        request.reveal('a', packet-1, record['a'][step, packet-1])
                        for value in request.advance(packet, record['router_residual'][step, packet-2]):
                            layer = value['target_layer']; ref = prior[step, layer]
                            truth = record['expert_ids'][step, layer-1].tolist()
                            state_sha = _tensor_sha(value['state'])
                            if set(truth) != set(ref['truth_ids']): raise ValueError('Native labels changed')
                            if layer == 2 and (value['candidate'] != ref['candidate']
                                    or value['fallback_reason'] != ref['fallback_reason']
                                    or state_sha != ref['state_sha256'] or value['ids'] != ref['predicted_ids']):
                                raise ValueError('Boundary target2 no longer reproduces one-layer method')
                            rows.append({'request_id': rid, 'decode_step': step, 'target_layer': layer,
                                'scope': 'cold_start' if step == 0 else 'main',
                                'source_layer': value['source_layer'], 'distance': value['distance'],
                                'cpu_ids': value['ids'], 'cpu_state_sha256': state_sha,
                                'cpu_candidate': value['candidate'], 'cpu_fallback': value['fallback_reason'],
                                'intermediate_candidate': value.get('intermediate_candidate'),
                                'intermediate_fallback_reason': value.get('intermediate_fallback_reason'),
                                'oneahead_ids': ref['predicted_ids'], 'oneahead_fallback': ref['fallback_reason'],
                                'truth_ids': truth})
                    request.reveal('m', 25, record['ffn'][step, 25])
                    request.reveal('a', 26, record['a'][step, 26]); request.commit_token()
            request.end_request()
            if len(rows) != 1600: raise ValueError('Serial two-layer grid incomplete')
            path = _write_events(folder, rows)
            atomic_json(folder/'complete.json', {'passed': True, 'identity': identity, 'request_id': rid,
                'events': len(rows), 'events_sha256': sha_file(path), 'oneahead_events_sha256': prior_sha, 'at': now()})
        receipts[rid] = sha_file(folder/'complete.json'); combined.extend(rows)
        # Actual queue/actor replay uses only CPU-ready packets; D2H remains
        # explicitly outside this validation and is covered by real-model smoke.
        expected = {(r['decode_step'], r['target_layer']): r for r in rows}
        afolder = campaign.ROOT/'async_replay'/key; marker = afolder/'complete.json'
        serial_sha = sha_file(folder/'events.jsonl.gz')
        if marker.exists():
            saved = read_json(marker)
            if (not saved.get('passed') or saved.get('identity') != identity or saved.get('events') != 1600
                    or saved.get('serial_events_sha256') != serial_sha
                    or sha_file(afolder/'events.jsonl.gz') != saved.get('events_sha256')):
                raise ValueError('Resumed actual-actor proof changed')
        else:
            if afolder.exists() and any(afolder.iterdir()): raise ValueError('Unsealed actor evidence requires diagnosis')
            request = history.for_request(record); states = {}; actor = None; pool = CpuReadyPool()
            class Observed:
                def begin_token(self, step): request.begin_token(step); self.step = step
                def reveal(self, *args): return request.reveal(*args)
                def advance(self, packet, z):
                    for value in request.advance(packet, z):
                        layer = value['target_layer']; ref = expected[self.step, layer]
                        state = _tensor_sha(value['state']); states[self.step, layer] = state
                        if (state != ref['cpu_state_sha256'] or value['ids'] != ref['cpu_ids']
                                or value['candidate'] != ref['cpu_candidate']
                                or value['fallback_reason'] != ref['cpu_fallback']):
                            raise ValueError('Actual two-layer actor differs from serial prediction')
                        yield value
                def finish_token(self): return request.commit_token()
            try:
                actor = TwoAheadActor(Observed(), pool, lease_path=lease_path)
                for step in range(64):
                    actor.submit(Packet('begin', step))
                    for packet in range(2, 27):
                        actor.submit(Packet('predict', step, layer=packet, m=record['ffn'][step, packet-2],
                            a=record['a'][step, packet-1], z=record['router_residual'][step, packet-2],
                            snapshot_bytes=12288, branch_bytes=8192))
                    actor.submit(Packet('finish', step, m=record['ffn'][step, 25], a=record['a'][step, 26],
                                        snapshot_bytes=8192, branch_bytes=8192))
                delivered, queue = actor.finish(); request.end_request()
                if len(delivered) != 1600 or len(states) != 1600 or pool.prepared != 1728:
                    raise ValueError('Actual two-layer actor coverage incomplete')
                for value in delivered:
                    ref = expected[value['step'], value['layer']]
                    if (value['ids'] != ref['cpu_ids'] or value['candidate'] != ref['cpu_candidate']
                            or value['fallback_reason'] != ref['cpu_fallback']):
                        raise ValueError('Actual two-layer delivery differs from serial reference')
                    value['state_sha256'] = states[value['step'], value['layer']]
                apath = _write_events(afolder, delivered)
                atomic_json(marker, {'passed': True, 'identity': identity, 'request_id': rid, 'events': 1600,
                    'mismatch_events': 0, 'serial_events_sha256': serial_sha,
                    'events_sha256': sha_file(apath), 'queue': queue, 'at': now()})
            except BaseException as error:
                first = traceback.format_exc()
                if actor is not None and actor.worker.is_alive():
                    try: actor.finish()
                    except BaseException as cleanup: error.add_note('Actor cleanup: '+repr(cleanup))
                atomic_json(afolder/'failure.json', {'passed': False, 'identity': identity, 'request_id': rid,
                    'exception': repr(error), 'traceback': first, 'at': now()})
                raise
        actor_receipts[rid] = sha_file(marker)
        print(json.dumps({'stage': 'twoahead_cpu_accuracy_and_actor', 'requests': len(receipts),
                          'total': 50, 'request_id': rid}), flush=True)
    if len(combined) != 80000 or len(receipts) != 50 or torch.cuda.is_initialized():
        raise ValueError('Fresh CPU80,000-event panel is incomplete')
    blocks = {}; layer_rows = []
    for cold in (False, True):
        for name, layers in (('all_2_26', tuple(range(2, 27))), ('twoahead_3_26', tuple(range(3, 27))), ('boundary2', (2,))):
            label = ('cold_' if cold else 'main_')+name
            blocks[label], part = quality(combined, layers, cold=cold)
            if name == 'all_2_26': layer_rows.extend(dict(row, scope='cold_start' if cold else 'main') for row in part)
    from .cpu_overlap_report import _csv
    _csv(out/'quality_by_request_layer.csv', layer_rows)
    summary = {'passed': True, 'identity': identity, 'requests': 50, 'events': 80000,
        'main_events': 78750, 'cold_start_events': 1250, 'results': blocks,
        'request_receipts': receipts, 'boundary2_exact_reproduction_events': 3200,
        'setup_seconds': setup_seconds, 'wall_seconds': time.monotonic()-started,
        'device': 'cpu', 'threads': 1, 'cuda_initialized': False, 'at': now()}
    atomic_json(out/'summary.json', summary)
    atomic_json(campaign.ROOT/'async_replay/complete.json', {'passed': True, 'identity': identity,
        'requests': 50, 'events': 80000, 'mismatch_events': 0, 'request_receipts': actor_receipts,
        'serial_summary_sha256': sha_file(out/'summary.json'), 'device': 'cpu', 'cuda_initialized': False,
        'scope': 'Actual actor with already-ready CPU packets; true D2H validated separately in model smoke.', 'at': now()})
    return summary
