"""Atomic stream checkpoint: real LRU64 payload plus expert-slot metadata.

The fixed coarse bank and GPU expert weights are never copied here. On a new
worker the caller must rebuild the same coarse bank and engine, then invoke
the engine's physical checkpoint restore before starting any request.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time

from .common import atomic_json, read_json, sha_file

SCHEMA = 'paper1600-stream-checkpoint-v1'


def _manifest_path(directory):
    return Path(directory) / 'checkpoint.json'


def _existing_payload(directory):
    path = _manifest_path(directory)
    if not path.exists():
        return None
    old = read_json(path)
    name = old.get('payload_name')
    if old.get('schema') != SCHEMA or not isinstance(name, str):
        raise ValueError('Existing stream checkpoint has an unknown schema')
    if not name.startswith('fine-') or not name.endswith('.npz') or Path(name).name != name:
        raise ValueError('Existing checkpoint payload name is unsafe')
    return Path(directory) / name


def _boundary(position, total):
    if type(position) is not int or position <= 0:
        return False
    if total is None:
        return position % 80 == 0
    return type(total) is int and position <= total and (position % 80 == 0 or position == total)


def save(directory, history, engine, *, stream_position, random_state, stream_total=None,
         budget=lambda _: None):
    """Publish at an 80-request boundary or the explicitly declared stream end."""
    import numpy as np
    started = time.perf_counter()
    if (not _boundary(stream_position, stream_total)
            or history._request is not None and not history._request.closed):
        raise ValueError('Checkpoint needs an idle, complete 80-request boundary')
    if len(history.completed_requests) != stream_position:
        raise ValueError('Completed request count and checkpoint position differ')
    state = history.state
    if getattr(state, 'replacement_policy', None) != 'lru' or state.capacity != 64:
        raise ValueError('Checkpoint requires the fixed LRU64 state')
    # The offline accuracy-reference pass has no expert-cache state to
    # restore. A measured system stream must supply its real engine.
    expert = engine.snapshot_metadata() if engine is not None else None
    if engine is not None and expert is None:
        raise ValueError('No fully drained expert-cache snapshot exists')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    previous = _existing_payload(directory)
    order = list(state.lru_slots)
    # Reserve room for both the old and the new atomic payload.
    budget(sum(int(a.nbytes) for a in state.fine.values()) + (1 << 20))
    fd, tmp_name = tempfile.mkstemp(prefix='.fine-', suffix='.npz', dir=directory)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez(stream, a=state.fine['values_a'][order], m=state.fine['values_m'][order],
                     keys_a=state.fine['keys_a'][:, order, :].transpose(1, 0, 2),
                     keys_m=state.fine['keys_m'][:, order, :].transpose(1, 0, 2),
                     flags=state.fine['flags'][:, order].transpose(1, 0))
            stream.flush()
            os.fsync(stream.fileno())
        sha = sha_file(tmp)
        payload = directory / ('fine-' + sha + '.npz')
        os.replace(tmp, payload)
        prior_refs = list(state.source_refs)
        try:
            for i, slot in enumerate(order):
                state.source_refs[slot] = dict(trace_path=str(payload), trace_sha256=sha,
                    decode_step=state.coordinates[slot]['decode_step'], payload_index=i)
            fine = state.snapshot(stream_position=stream_position, random_state=random_state)
        finally:
            state.source_refs[:] = prior_refs
        result = dict(schema=SCHEMA, checkpoint_kind='system' if engine is not None else 'accuracy',
                      payload_name=payload.name, payload_sha256=sha,
                      payload_bytes=payload.stat().st_size, fine=fine, expert=expert,
                      completed_requests=dict(history.completed_requests),
                      stream_position=stream_position, stream_total=stream_total)
        atomic_json(_manifest_path(directory), result)
        # A crash before manifest replacement leaves the prior payload usable.
        # Delete only this component's previous unshared regular checkpoint.
        if previous is not None and previous != payload and previous.is_file() and not previous.is_symlink():
            if previous.stat().st_nlink == 1:
                previous.unlink()
        return dict(path=str(_manifest_path(directory)), payload_sha256=sha,
                    payload_bytes=result['payload_bytes'], slots=len(order),
                    wall_seconds=time.perf_counter()-started, stream_position=stream_position)
    finally:
        if tmp.exists():
            tmp.unlink()


def restore(directory, history, engine, *, observe=lambda: None):
    """Verify all bytes, restore the CPU state, then really refill GPU slots."""
    import numpy as np
    started = time.perf_counter()
    directory = Path(directory).resolve()
    manifest = read_json(_manifest_path(directory))
    kind = manifest.get('checkpoint_kind', 'system')
    if kind != ('system' if engine is not None else 'accuracy'):
        raise ValueError('Checkpoint belongs to a different execution kind')
    if engine is None and manifest.get('expert') is not None:
        raise ValueError('Accuracy checkpoint unexpectedly contains expert metadata')
    payload = _existing_payload(directory)
    if (payload is None or payload.is_symlink() or not payload.is_file()
            or payload.parent.resolve() != directory.resolve()
            or sha_file(payload) != manifest.get('payload_sha256')
            or payload.stat().st_size != manifest.get('payload_bytes')):
        raise ValueError('Fine checkpoint payload identity differs')
    position = manifest.get('stream_position')
    completed = manifest.get('completed_requests')
    total = manifest.get('stream_total')
    if (not _boundary(position, total)
            or not isinstance(completed, dict) or len(completed) != position
            or any(not isinstance(k, str) or type(v) is not int or not 0 <= v <= 64
                   for k, v in completed.items())):
        raise ValueError('Checkpoint request boundary is inconsistent')
    if history._request is not None and not history._request.closed:
        raise RuntimeError('Cannot restore over an active predictor')
    fine = manifest['fine']
    if fine.get('stream_position') != position:
        raise ValueError('Fine and outer checkpoint positions differ')
    with np.load(payload, allow_pickle=False) as data:
        fields = {name: data[name] for name in ('a', 'm', 'keys_a', 'keys_m', 'flags')}
        def loader(ref):
            if ref.get('trace_path') != str(payload) or ref.get('trace_sha256') != manifest['payload_sha256']:
                raise ValueError('Fine slot references a different payload')
            i = ref['payload_index']
            if type(i) is not int or not 0 <= i < len(fine['slots']):
                raise ValueError('Fine slot payload index is invalid')
            return {name: fields[name][i] for name in fields}
        restored = history.state.restore(fine, loader)
    # This performs and waits for pinned-CPU -> GPU copies. A metadata-only
    # restore is explicitly not allowed to report a valid expert cache.
    gpu = engine.restore_checkpoint(manifest['expert'], observe=observe) if engine is not None else None
    history.completed_requests = dict(completed)
    history._request = None
    return dict(stream_position=position, fine=restored, expert=gpu,
                wall_seconds=time.perf_counter()-started)
