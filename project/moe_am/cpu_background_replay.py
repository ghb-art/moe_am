"""CPU-only replay of the actual background actor against one-thread accuracy.

The pool fixture supplies already-ready CPU inputs. It validates FIFO/cause and
prediction equality; real D2H and GPU slot lifetimes require the model smoke.
Its temporary lease is explicitly a protocol fixture and never authorizes GPU.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import tempfile
import time
import traceback

from .common import atomic_json, digest, now, read_json, sha_file
from .cpu_background_accuracy import ROOT, configure_environment, space


class CpuReadyPool:
    """No CUDA operations: the actor receives the same saved native CPU values."""
    def __init__(self):
        self.prepared = 0

    def prepare(self, packet):
        import torch
        if packet.kind not in ('begin', 'predict', 'finish'):
            raise ValueError('Unknown CPU-ready packet')
        if packet.kind != 'begin':
            names = ('m', 'a', 'z') if packet.kind == 'predict' else ('m', 'a')
            for name in names:
                value = getattr(packet, name)
                if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                        or value.dtype != torch.bfloat16 or value.numel() != 2048):
                    raise ValueError('CPU-ready pool received a non-native CPU vector')
        self.prepared += 1

    def stats(self):
        return {'fixture':'already-ready CPU inputs', 'gpu_operations':False,
                'prepared_packets':self.prepared, 'pinned_bytes':0}


def _reference(rid, key, accuracy):
    marker = ROOT/'accuracy/requests'/key/'complete.json'
    if accuracy['request_receipts'].get(rid) != sha_file(marker):
        raise ValueError('One-thread serial request receipt differs')
    saved = read_json(marker);path = marker.parent/'events.jsonl.gz'
    if (not saved.get('passed') or saved.get('request_id') != rid
            or saved.get('events') != 1600 or sha_file(path) != saved['events_sha256']):
        raise ValueError('One-thread serial request is not sealed')
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    result = {(row['decode_step'], row['target_layer']):row for row in rows}
    if (len(rows) != 1600 or any(row['request_id'] != rid for row in rows)
            or set(result) != {(t, layer) for t in range(64) for layer in range(2, 27)}):
        raise ValueError('One-thread reference event coverage differs')
    return path, result


def _run(lease_path, *, lease_scope):
    import torch
    from .cpu_background_actor import BackgroundActor
    from .cpu_prefetch_core import CpuHistory
    from .five_core_evaluation import _tensor_sha
    from .gamma_async_accuracy import _prior, _load_records, request_key
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .local_single_packet import Packet
    from .local_single_thread_audit import inspect_threads, inspect_new_thread

    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise RuntimeError('Expected the pinned CPU-only Torch runtime')
    actual_threads = inspect_threads(1);fresh_threads = inspect_new_thread(1)
    serial_path = ROOT/'accuracy/summary.json';serial = read_json(serial_path)
    if (not serial.get('passed') or serial.get('threads') != 1 or serial.get('requests') != 50
            or serial.get('events') != 80000 or serial.get('mismatch_events') != 0):
        raise ValueError('Strict one-thread serial replay must pass before actor replay')
    sources = {name:sha_file(Path(__file__).with_name(name)) for name in (
        'cpu_background_replay.py', 'cpu_background_actor.py', 'cpu_prefetch_core.py',
        'gamma_async_cpu_index.py', 'local_single_packet.py', 'local_single_cpu_actor.py')}
    identity = digest({'serial_sha256':sha_file(serial_path), 'sources':sources,
                       'threads':1, 'pool_fixture':'cpu-ready', 'lease_scope':lease_scope})
    out = ROOT/'async_replay';config = out/'config.json'
    if config.exists() and read_json(config).get('identity') != identity:
        raise ValueError('Background actor replay identity changed')
    if not config.exists():
        atomic_json(config, {'identity':identity, 'source_sha256':sources,
            'serial_sha256':sha_file(serial_path), 'device':'cpu', 'threads':1,
            'actual_threads':actual_threads, 'fresh_threads':fresh_threads,
            'lease_scope':lease_scope, 'gpu_authorized':False,
            'limitations':['CPU-ready fixture does not validate actual D2H or GPU buffer reuse.'], 'at':now()})
    space(32 << 20)
    started = time.monotonic();manifest, _, _, _ = _prior()
    records = _load_records(manifest, None)
    for record in records.values():record['dataset'] = 'gsm8k'
    gate = CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path']))
    history = CpuHistory([records[k] for k in sorted(records)], gate)
    setup_seconds = time.monotonic()-started;receipts = {}
    for rid in sorted(records):
        record = records[rid];key = request_key(rid);source, expected = _reference(rid, key, serial)
        reference_sha = sha_file(source);folder = out/key;marker = folder/'complete.json'
        if marker.exists():
            saved = read_json(marker)
            if (not saved.get('passed') or saved.get('identity') != identity
                    or saved.get('request_id') != rid or saved.get('events') != 1600
                    or saved.get('serial_events_sha256') != reference_sha
                    or sha_file(folder/'events.jsonl.gz') != saved['events_sha256']):
                raise ValueError('Existing background replay receipt differs')
        else:
            if folder.exists() and any(folder.iterdir()):
                raise RuntimeError('Interrupted or failed actor evidence exists; inspect before retry: '+str(folder))
            folder.mkdir(parents=True, exist_ok=True);request = history.for_request(record)
            states = {};pool = CpuReadyPool();actor = None
            class Observed:
                def begin_token(self, step):request.begin_token(step);self.step = step
                def reveal(self, *args):return request.reveal(*args)
                def first(self, layer, z):
                    value = request.predict(layer, z)
                    state = _tensor_sha(value['state']);states[self.step, layer] = state
                    reference = expected[self.step, layer];differences = []
                    if value['candidate'] != reference['candidate']:differences.append('candidate')
                    if value['fallback_reason'] != reference['fallback_reason']:differences.append('fallback')
                    if state != reference['state_sha256']:differences.append('bf16_state')
                    if set(value['ids']) != set(reference['predicted_ids']):differences.append('top6_set')
                    if differences:
                        atomic_json(folder/'mismatch.json', {'passed':False, 'identity':identity,
                            'request_id':rid, 'decode_step':self.step, 'target_layer':layer,
                            'differences':differences, 'candidate':value['candidate'],
                            'fallback_reason':value['fallback_reason'], 'state_sha256':state,
                            'predicted_ids':value['ids'], 'reference':reference, 'at':now()})
                        raise ValueError('Background actor changed sealed one-thread predictions')
                    return value
                def finish_token(self):request.commit_token()
            try:
                actor = BackgroundActor(Observed(), pool, lease_path=lease_path)
                for step in range(record['n_decode']):
                    actor.submit(Packet('begin', step))
                    for layer in range(2, 27):
                        actor.submit(Packet('predict', step, layer=layer,
                            m=record['ffn'][step, layer-2], a=record['a'][step, layer-1],
                            z=record['router_residual'][step, layer-2],
                            snapshot_bytes=3*4096, branch_bytes=2*4096))
                    actor.submit(Packet('finish', step, m=record['ffn'][step, 25],
                        a=record['a'][step, 26], snapshot_bytes=2*4096, branch_bytes=2*4096))
                rows, queue = actor.finish();request.end_request()
                if len(rows) != 1600 or len(states) != 1600 or pool.prepared != 1728:
                    raise ValueError('Incomplete background actor request grid')
                for row in rows:
                    index = row['step'], row['layer'];reference = expected[index]
                    if (row['candidate'] != reference['candidate']
                            or row['fallback_reason'] != reference['fallback_reason']
                            or set(row['ids']) != set(reference['predicted_ids'])):
                        raise ValueError('Delivered background actor result differs')
                    row['state_sha256'] = states[index]
                space(8 << 20);target = folder/'events.jsonl.gz';partial = folder/'events.jsonl.gz.partial'
                with gzip.open(partial, 'wt', encoding='utf-8') as stream:
                    for row in rows:stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
                partial.replace(target)
                atomic_json(marker, {'passed':True, 'identity':identity, 'request_id':rid,
                    'events':1600, 'serial_events_sha256':reference_sha,
                    'events_sha256':sha_file(target), 'queue':queue,
                    'worker_lease_observation':dict(actor.cached_lease.stats), 'at':now()})
            except BaseException as error:
                first_stack = traceback.format_exc()
                if actor is not None and actor.worker.is_alive():
                    try:actor.finish()
                    except BaseException as cleanup:error.add_note('Actor cleanup: '+repr(cleanup))
                atomic_json(folder/'failure.json', {'passed':False, 'identity':identity,
                    'request_id':rid, 'exception':repr(error), 'traceback':first_stack,
                    'completed_prediction_states':len(states), 'at':now()})
                raise
        receipts[rid] = sha_file(marker)
        print(json.dumps({'stage':'background_async_replay', 'requests':len(receipts),
                          'total':50, 'request_id':rid}), flush=True)
    if len(receipts) != 50 or torch.cuda.is_initialized():
        raise ValueError('Incomplete CPU-only actor replay')
    result = {'passed':True, 'identity':identity, 'device':'cpu', 'threads':1,
        'requests':50, 'events':80000, 'mismatch_events':0, 'request_receipts':receipts,
        'setup_seconds':setup_seconds, 'wall_seconds':time.monotonic()-started,
        'lease_scope':lease_scope, 'gpu_authorized':False,
        'cuda_initialized':torch.cuda.is_initialized(), 'at':now()}
    space(2 << 20);atomic_json(out/'complete.json', result)
    return {key:result[key] for key in ('passed', 'identity', 'requests', 'events', 'mismatch_events')}


def run(lease_path=None):
    configure_environment();ROOT.mkdir(parents=True, exist_ok=True);space(32 << 20)
    try:
        if lease_path is not None:
            return _run(str(lease_path), lease_scope='caller-provided CPU-only replay lease')
        with tempfile.TemporaryDirectory(prefix='.background_cpu_protocol_', dir=ROOT) as temp:
            path = Path(temp)/'lease.json'
            atomic_json(path, {'idle':True, 'expires_at':time.time()+20*60,
                'host_available_bytes':64 << 30, 'cpu_only_protocol_fixture':True,
                'gpu_authorized':False, 'note':'Actor protocol fixture only; never a GPU admission lease.'})
            return _run(str(path), lease_scope='temporary CPU-only protocol fixture; does not authorize GPU')
    except BaseException as error:
        failure = ROOT/'async_replay/failure.json'
        if not failure.exists():
            atomic_json(failure, {'passed':False, 'exception':repr(error),
                'traceback':traceback.format_exc(), 'gpu_authorized':False, 'at':now()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('--lease-path')
    print(json.dumps(run(parser.parse_args().lease_path)), flush=True)
