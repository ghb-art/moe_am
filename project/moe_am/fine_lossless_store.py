"""Optional lossless storage for this campaign's NEW test requests only.

This module changes neither a model computation nor a tensor's bits.  The
physical archive SHA is the normal trace SHA; the original safetensors SHA
and size remain explicit.  Existing validation/coarse files are never encoded.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import weakref

from .common import atomic_json, check_lease, digest, read_json, sha_file

CODEC = 'gzip-safetensors-v1'
MAX_RAW_BYTES = 23 << 20
REQUEST_RESERVE = 64 << 20
CHUNK = 1 << 20
_LEASE = None
_CAPTURE_ACTIVE = False
_REPLAY_ACTIVE = False


def _capture_root():
    from .fine_sim_lru_spec import ROOT
    return ROOT / 'native_capture/test/collection/validation'


def policy():
    return {'codec': CODEC, 'gzip_level': 6, 'gzip_mtime': 0,
            'scope': str(_capture_root()), 'max_raw_bytes': MAX_RAW_BYTES,
            'request_actual_budget_reserve_bytes': REQUEST_RESERVE,
            'native_values_and_generation_changed': False,
            'future_compression_ratio_guaranteed': False}


def source_files():
    return {str(Path(__file__).resolve()): sha_file(__file__)}


def _sha_ok(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _owned_root(root):
    root = Path(root)
    if root.is_symlink() or root.resolve() != _capture_root().resolve():
        raise ValueError('Lossless encoding is restricted to the explicit NEW test capture')
    return root


def _owned(path):
    path = Path(path)
    root = _owned_root(_capture_root())
    if (path.is_symlink() or not path.resolve().is_relative_to((root/'traces').resolve())
            or path.parent.resolve() != (root/'traces').resolve()):
        raise ValueError('Archive is outside the owned NEW test trace directory')
    return path


def _stem(row):
    return hashlib.sha256(str(row['id']).encode()).hexdigest()[:24]


def _token(path):
    value = Path(path).stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _sync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def is_encoded(item):
    return (isinstance(item.get('storage'), dict)
            or str(item.get('trace_path', '')).endswith('.safetensors.gz'))


def _descriptor(item):
    path = Path(item['trace_path'])
    if not path.is_absolute():
        path = _capture_root() / path
    _owned(path)
    match = re.fullmatch('([0-9a-f]{24})\\.safetensors\\.gz', path.name)
    if match is None:
        raise ValueError('Expected an owned original request stem plus.safetensors.gz')
    metadata_path = _capture_root() / 'trace_metadata' / (match.group(1) + '.json')
    value = read_json(metadata_path)
    if item.get('metadata_path') is not None:
        if Path(item['metadata_path']).resolve() != metadata_path.resolve():
            raise ValueError('Archive metadata path differs from its owned request stem')
        if item.get('metadata_sha256') is not None and sha_file(metadata_path) != item['metadata_sha256']:
            raise ValueError('Archive metadata SHA differs')
    storage = value.get('storage')
    if item.get('storage') is not None and item['storage'] != storage:
        raise ValueError('Archive descriptor differs from its committed metadata')
    if (value.get('passed') is not True or _stem(value) != match.group(1)
            or (item.get('id') is not None and item['id'] != value.get('id'))
            or not isinstance(storage, dict) or storage.get('codec') != CODEC
            or storage.get('gzip_level') != 6 or not _sha_ok(storage.get('raw_sha256'))
            or storage.get('gzip_mtime') != 0
            or not _sha_ok(storage.get('archive_sha256'))
            or not _sha_ok(storage.get('operation_identity'))
            or type(storage.get('raw_bytes')) is not int or not 0 < storage['raw_bytes'] <= MAX_RAW_BYTES
            or type(storage.get('archive_bytes')) is not int or storage['archive_bytes'] <= 0
            or value.get('trace_sha256') != storage['archive_sha256']
            or item.get('trace_sha256') != storage['archive_sha256']
            or (_capture_root()/value['trace_path']).resolve() != path.resolve()
            or path.stat().st_size != storage['archive_bytes']):
        raise ValueError('Incomplete or inconsistent lossless archive identity')
    return path, storage, value


def _roundtrip(path, *, raw_sha256, raw_bytes, keep_bytes=False):
    """Bound decompression before tensor parsing; no unbounded gzip.decompress."""
    if not _sha_ok(raw_sha256) or type(raw_bytes) is not int or not 0 < raw_bytes <= MAX_RAW_BYTES:
        raise ValueError('Invalid raw payload bound')
    before = _token(path)
    output = bytearray(raw_bytes) if keep_bytes else None
    total, checksum = 0, hashlib.sha256()
    with gzip.open(path, 'rb') as reader:
        while total < raw_bytes:
            check_lease(_LEASE)
            block = reader.read(min(CHUNK, raw_bytes-total))
            if not block:
                raise ValueError('Truncated raw archive payload')
            checksum.update(block)
            if output is not None:
                output[total:total+len(block)] = block
            total += len(block)
        if reader.read(1):
            raise ValueError('Archive exceeds its declared raw payload bound')
    if checksum.hexdigest() != raw_sha256 or _token(path) != before:
        raise ValueError('Lossless raw payload SHA/stat differs')
    return bytes(output) if output is not None else None


def read_raw(item):
    path, storage, _ = _descriptor(item)
    before = _token(path)
    if sha_file(path) != storage['archive_sha256']:
        raise ValueError('Physical archive SHA differs')
    data = _roundtrip(path, raw_sha256=storage['raw_sha256'], raw_bytes=storage['raw_bytes'], keep_bytes=True)
    if _token(path) != before:
        raise ValueError('Archive changed while decoding')
    return data


def decode_trace(item):
    """Return all CPU tensor fields with original BF16/FP32 bits intact."""
    from safetensors.torch import load
    result = load(read_raw(item))
    if any(value.device.type != 'cpu' for value in result.values()):
        raise ValueError('Lossless reader unexpectedly produced a non-CPU tensor')
    return result


def _cleanup_raw(root, row, value):
    raw = _owned(Path(root) / 'traces' / (_stem(row)+'.safetensors'))
    if raw.exists():
        if raw.is_symlink() or sha_file(raw) != value['storage']['raw_sha256']:
            raise ValueError('Refusing to unlink a raw file that differs from the owned verified request')
        raw.unlink()
        _sync_dir(raw.parent)


def seal_request(root, row, value, *, operation_identity, budget=lambda additional: None):
    """Publish archive metadata atomically, then remove only that verified new raw file."""
    root = _owned_root(root)
    if not _sha_ok(operation_identity):
        raise ValueError('A frozen lossless-operation identity is required')
    metadata = root/'trace_metadata'/(_stem(row)+'.json')
    if read_json(metadata) != value or value.get('passed') is not True or value.get('id') != row['id']:
        raise ValueError('Encoding requires the already committed native request metadata')
    if is_encoded(value):
        item = dict(value, trace_path=str(root/value['trace_path']))
        path, storage, _ = _descriptor(item)
        if storage['operation_identity'] != operation_identity or sha_file(path) != storage['archive_sha256']:
            raise ValueError('Committed archive operation or SHA differs')
        _roundtrip(path, raw_sha256=storage['raw_sha256'], raw_bytes=storage['raw_bytes'])
        _cleanup_raw(root, row, value)
        return value
    raw = _owned(root/value['trace_path'])
    if raw.name != _stem(row)+'.safetensors' or not raw.is_file() or sha_file(raw) != value['trace_sha256']:
        raise ValueError('Owned committed native raw SHA/path differs')
    token = _token(raw); size = raw.stat().st_size
    if not 0 < size <= MAX_RAW_BYTES:
        raise ValueError('Native request exceeds the bounded decoder size')
    budget(REQUEST_RESERVE)
    archive = raw.with_suffix(raw.suffix+'.gz')
    compressed_at = time.perf_counter()
    if not archive.exists():
        fd, temporary = tempfile.mkstemp(prefix='.'+raw.name+'.', suffix='.gz.partial', dir=raw.parent)
        try:
            with os.fdopen(fd, 'wb') as writer:
                with gzip.GzipFile(fileobj=writer, mode='wb', filename='', compresslevel=6, mtime=0) as encoded:
                    with raw.open('rb') as reader:
                        for block in iter(lambda: reader.read(CHUNK), b''):
                            check_lease(_LEASE); encoded.write(block)
                writer.flush(); os.fsync(writer.fileno())
            if archive.exists():
                raise RuntimeError('Archive appeared concurrently; refusing to overwrite it')
            os.replace(temporary, archive)
            _sync_dir(archive.parent)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    compression_s = time.perf_counter()-compressed_at
    checked_at = time.perf_counter()
    _roundtrip(archive, raw_sha256=value['trace_sha256'], raw_bytes=size)
    if _token(raw) != token or sha_file(raw) != value['trace_sha256']:
        raise ValueError('Raw source changed before archive publication')
    storage = {'codec': CODEC, 'gzip_level': 6, 'gzip_mtime': 0,
        'raw_sha256': value['trace_sha256'], 'raw_bytes': size,
        'archive_sha256': sha_file(archive), 'archive_bytes': archive.stat().st_size,
        'native_metadata_sha256': sha_file(metadata), 'operation_identity': operation_identity,
        'codec_source_sha256': sha_file(__file__), 'compression_wall_s': compression_s,
        'roundtrip_verification_wall_s': time.perf_counter()-checked_at,
        'raw_fields_generation_and_native_identity_preserved': True}
    result = copy.deepcopy(value)
    result.update(trace_path=str(archive.relative_to(root)), trace_sha256=storage['archive_sha256'], storage=storage)
    check_lease(_LEASE); budget(0)
    atomic_json(metadata, result)
    _sync_dir(metadata.parent)
    # Nothing may remove the raw source before the durable metadata selects gzip.
    _cleanup_raw(root, row, result)
    return result


def _validation_arrays(arrays, count):
    """Same typed fields used by the frozen replay, excluding optional smoke-only fields."""
    import torch
    shapes = {'a': (count,26,2048), 'ffn': (count,26,2048), 'dense_m0': (count,2048),
        'keys_a': (count,25,64), 'keys_m': (count,25,64), 'flags': (count,25),
        'router_residual': (count,26,2048), 'expert_ids': (count,26,6),
        **{name:(count,) for name in ('decode_steps','input_token_ids','next_token_ids','absolute_positions')}}
    if type(count) is not int or not 0 <= count <= 64:
        raise ValueError('Compressed replay has an invalid true decode extent')
    result = {name: arrays[name] for name in shapes}
    for name, shape in shapes.items():
        if tuple(result[name].shape) != shape:
            raise ValueError('Compressed replay field shape differs: '+name)
    for name in ('a','ffn','dense_m0','router_residual'):
        if result[name].dtype != torch.bfloat16:
            raise ValueError('Compressed native vectors are not BF16')
    if (result['keys_a'].dtype != torch.float32 or result['keys_m'].dtype != torch.float32
            or result['flags'].dtype != torch.uint8 or result['expert_ids'].dtype != torch.int64
            or result['decode_steps'].tolist() != list(range(count))
            or result['next_token_ids'][:-1].tolist() != result['input_token_ids'][1:].tolist()):
        raise ValueError('Compressed replay dtype or token correspondence differs')
    return result


@contextmanager
def capture_extension(operation_identity):
    """Attach storage conversion to the new-test adapter, never an old collection."""
    global _CAPTURE_ACTIVE
    if _CAPTURE_ACTIVE or not _sha_ok(operation_identity):
        raise ValueError('Capture storage context is nested or lacks its identity')
    from . import wildchat_collect as native
    names = ('_capture_request','_checked_trace','_entry','_identity')
    original = {name:getattr(native,name) for name in names}

    def checked(root, row, identity, kind):
        _owned_root(root)
        path = Path(root)/'trace_metadata'/(_stem(row)+'.json')
        if not path.exists() or not is_encoded(read_json(path)):
            return original['_checked_trace'](root,row,identity,kind)
        value = read_json(path)
        if (kind != 'validation' or value.get('passed') is not True or value.get('schema') != native.SCHEMA
                or any(value.get(k) != row[k] for k in ('id','category','document_group','input_ids'))
                or value.get('identity') != identity
                or value.get('storage',{}).get('operation_identity') != operation_identity):
            raise ValueError('Encoded native request identity changed')
        native.validate_arrays(decode_trace(dict(value,trace_path=str(Path(root)/value['trace_path']))), value['n_decode'], kind)
        _cleanup_raw(root,row,value)
        return value

    def capture(model,row,decoder,modules,job,identity,key_gate,root,kind):
        _owned_root(root)
        if kind != 'validation':
            raise ValueError('Lossless capture must be the NEWtest validation-format exporter')
        existing = checked(root,row,identity,kind)
        budget = native._settings().budget
        if existing is not None:
            return seal_request(root,row,existing,operation_identity=operation_identity,budget=budget)
        budget(REQUEST_RESERVE)
        value = original['_capture_request'](model,row,decoder,modules,job,identity,key_gate,root,kind)
        return seal_request(root,row,value,operation_identity=operation_identity,budget=budget)

    def entry(root,row,value):
        result = original['_entry'](root,row,value)
        if is_encoded(value):
            result['storage'] = copy.deepcopy(value['storage'])
        return result

    def identity(job,decoder,proof,kind,prepare_sha):
        if kind != 'validation' or Path(job['output_dir']).resolve() != _capture_root().resolve():
            raise ValueError('Lossless native identity is restricted to NEWtest output')
        result = original['_identity'](job,decoder,proof,kind,prepare_sha)
        body = copy.deepcopy(result['binding'])
        body['storage_operation'] = {'codec': CODEC,'identity':operation_identity,'source_sha256':sha_file(__file__)}
        return {'sha256':digest(body),'binding':body}

    _CAPTURE_ACTIVE = True
    native._capture_request,native._checked_trace,native._entry,native._identity = capture,checked,entry,identity
    try:
        yield
    finally:
        for name,value in original.items():
            setattr(native,name,value)
        _CAPTURE_ACTIVE = False


@contextmanager
def replay_extension():
    """Raw files use the original reader; only NEWtest archives use the codec."""
    global _REPLAY_ACTIVE
    if _REPLAY_ACTIVE:
        raise ValueError('Replay storage context cannot be nested')
    from . import fine_sim_lru_replay as replay
    old_load, old_verify, old_row = replay.load_trace, replay.TraceRowResolver.verify_source, replay.TraceRowResolver.__call__
    touched = weakref.WeakSet()

    def load(item, *, verify_sha=True):
        if not is_encoded(item):
            return old_load(item,verify_sha=verify_sha)
        return _validation_arrays(decode_trace(item),int(item['n_decode']))

    def verify(resolver, ref):
        if is_encoded(ref):
            _descriptor(ref)
        return old_verify(resolver,ref)

    def row(resolver, ref):
        if not is_encoded(ref):
            return old_row(resolver,ref)
        resolver.verify_source(ref)
        path = str(Path(ref['trace_path']).resolve())
        cached = getattr(resolver,'_lossless_last',None)
        if cached is None or cached[0] != path or cached[1] != _token(path):
            resolver._lossless_last = None
            payload = decode_trace(ref)
            resolver._lossless_last = path,_token(path),payload
        else:
            payload = cached[2]
        touched.add(resolver)
        # Own one small returned row; it must not retain an entire old request.
        return {k:v.copy() for k,v in replay.true_record(payload,int(ref['decode_step'])).items()}

    _REPLAY_ACTIVE = True
    replay.load_trace,replay.TraceRowResolver.verify_source,replay.TraceRowResolver.__call__ = load,verify,row
    try:
        yield
    finally:
        replay.load_trace,replay.TraceRowResolver.verify_source,replay.TraceRowResolver.__call__ = old_load,old_verify,old_row
        for resolver in list(touched):
            if hasattr(resolver,'_lossless_last'):
                del resolver._lossless_last
        _REPLAY_ACTIVE = False


@contextmanager
def runtime(lease=None, *, operation_identity=None):
    """One worker-scoped optional codec; no old frozen source file is changed."""
    global _LEASE
    from . import fine_sim_lru_data as data
    operation_identity = operation_identity or digest({'sources':source_files(),'policy':policy()})
    old_lease, old_binding = _LEASE,data.capture_binding
    def binding(kind):
        result = old_binding(kind)
        if kind == 'test':
            result = dict(result,storage_operation={'codec':CODEC,'identity':operation_identity,'sources':source_files()})
        return result
    _LEASE = lease; data.capture_binding = binding
    try:
        with ExitStack() as stack:
            stack.enter_context(capture_extension(operation_identity))
            stack.enter_context(replay_extension())
            yield {'operation_identity':operation_identity,'policy':policy()}
    finally:
        data.capture_binding = old_binding
        _LEASE = old_lease
