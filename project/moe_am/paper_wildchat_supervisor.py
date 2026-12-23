"""Budget, progress and atomic stream checkpoints for the WildChat trial.

This module does not launch a worker, touch the GPU or change platform state.
The science runner must supply its actual, fully drained cache state; this
module deliberately cannot manufacture a successful phase receipt.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

from .gamma_gc_budget_guard_v1 import tree_bytes

ROOT = Path('/opt/moe/data/results/deepseek_paper_wildchat1600_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_paper_wildchat1600_v1')
NEW_LIMIT = 1 << 30
GLOBAL_LIMIT = 36 << 30
FREE_RESERVE = 20 << 30
BLOCK = 80
MAGIC = b'MOEAM-PAPER-WILDCHAT-CKPT-1\n'
MAX_HEADER = 4 << 20
MAX_PAYLOAD = 128 << 20


def budget(additional=0, *, root=ROOT, execution=EXECUTION,
           results_parent=None, execution_parent=None, disk_path='/opt/moe/data'):
    """Count experiment trees with existing project's non-following scanner.

    ``additional`` reserves the entire new temporary file, not merely the
    expected difference after an atomic replacement.
    """
    if type(additional) is not int or additional < 0:
        raise ValueError('additional must be nonnegative integer bytes')
    root, execution = Path(root), Path(execution)
    results_parent = Path(results_parent or root.parent)
    execution_parent = Path(execution_parent or execution.parent)
    new = tree_bytes(root) + tree_bytes(execution)
    total = tree_bytes(results_parent) + tree_bytes(execution_parent)
    free = shutil.disk_usage(disk_path).free
    if new + additional > NEW_LIMIT or total + additional > GLOBAL_LIMIT:
        raise RuntimeError('Experiment or overall result budget exceeded')
    if free - additional < FREE_RESERVE:
        raise RuntimeError('20 GiB free disk reserve would be violated')
    return {'new_bytes': new, 'global_bytes': total, 'free_bytes': free,
            'reserved_bytes': additional}


def _identity(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(label + ' must be a nonempty string')
    return value


def _metadata(*, identity, stream, completed, total, state, payload, drained):
    _identity(identity, 'identity'); _identity(stream, 'stream')
    if (type(completed) is not int or type(total) is not int or
            not 0 < completed <= total or total <= 0 or
            (completed % BLOCK and completed != total)):
        raise ValueError('Only completed 80-request blocks or final stream boundary may commit')
    if drained is not True:
        raise ValueError('Cannot checkpoint while asynchronous work is active')
    if not isinstance(state, dict):
        raise ValueError('Actual stream metadata must be an object')
    # These fields are supplied by the live cache owner; checking their
    # existence here is not proof that the recorded cache is correct.
    required = ('next_request_index', 'expert_slots', 'expert_lru_order',
                'fine_lru_order', 'fine_count', 'payload_format')
    if any(key not in state for key in required):
        raise ValueError('Incomplete stream state')
    if state['next_request_index'] != completed:
        raise ValueError('Checkpoint index differs from completed block')
    if (type(state['fine_count']) is not int or not 0 <= state['fine_count'] <= 64
            or not isinstance(state['fine_lru_order'], list)
            or len(state['fine_lru_order']) != state['fine_count']
            or not isinstance(state['expert_slots'], list)
            or not isinstance(state['expert_lru_order'], list)):
        raise ValueError('Invalid cache count or order')
    if not isinstance(state['payload_format'], str) or not state['payload_format']:
        raise ValueError('Payload format must identify the actual serializer')
    if not isinstance(payload, bytes) or len(payload) > MAX_PAYLOAD:
        raise ValueError('Invalid checkpoint payload')
    if state['fine_count'] and not payload:
        raise ValueError('Nonempty fine cache requires its real tensor payload')
    state_bytes = json.dumps(state, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode('utf-8')
    return {'version': 1, 'identity': identity, 'stream': stream,
            'completed': completed, 'total': total, 'state': state,
            'state_sha256': hashlib.sha256(state_bytes).hexdigest(),
            'payload_bytes': len(payload), 'payload_sha256': hashlib.sha256(payload).hexdigest()}


def write_checkpoint(path, *, identity, stream, completed, total, state, payload,
                     drained, reserve=budget):
    """Atomically replace one checkpoint, including actual fine-cache payload.

    Caller must separately persist the complete block's result records before
    advancing the checkpoint. A crash before replace retains the prior block.
    """
    value = _metadata(identity=identity, stream=stream, completed=completed,
                      total=total, state=state, payload=payload, drained=drained)
    header = json.dumps(value, sort_keys=True, separators=(',', ':'),
                        allow_nan=False).encode('utf-8')
    if len(header) > MAX_HEADER:
        raise ValueError('Checkpoint metadata is too large')
    reserve(len(MAGIC) + 8 + len(header) + len(payload))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError('Checkpoint must not be a symlink')
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(MAGIC); out.write(struct.pack('>Q', len(header)))
            out.write(header); out.write(payload); out.flush(); os.fsync(out.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return value


def read_checkpoint(path, *, identity, stream, total):
    """Validate identity and integrity before any cache state is restored."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Checkpoint must be an existing regular file')
    with path.open('rb') as source:
        if source.read(len(MAGIC)) != MAGIC:
            raise ValueError('Wrong checkpoint format')
        raw = source.read(8)
        if len(raw) != 8: raise ValueError('Truncated checkpoint')
        header_size = struct.unpack('>Q', raw)[0]
        if not 0 < header_size <= MAX_HEADER: raise ValueError('Invalid checkpoint header size')
        header = source.read(header_size)
        if len(header) != header_size: raise ValueError('Truncated checkpoint header')
        value = json.loads(header)
        payload = source.read(MAX_PAYLOAD + 1)
    if len(payload) > MAX_PAYLOAD or value.get('version') != 1:
        raise ValueError('Invalid checkpoint payload or version')
    expected = _metadata(identity=identity, stream=stream, completed=value.get('completed'),
                         total=total, state=value.get('state'), payload=payload, drained=True)
    if value != expected:
        raise ValueError('Checkpoint identity, stream, payload or metadata differs')
    return value, payload


def progress(*, phase, completed, total, active_seconds, waiting=False):
    """ETA uses observed active time; it never predicts platform wait time."""
    _identity(phase, 'phase')
    if (type(completed) is not int or type(total) is not int or
            not 0 <= completed <= total or total <= 0 or
            not isinstance(active_seconds, (int, float)) or
            not math.isfinite(active_seconds) or active_seconds < 0 or
            type(waiting) is not bool):
        raise ValueError('Invalid progress')
    eta = None if completed == 0 or waiting else active_seconds / completed * (total - completed)
    return {'phase': phase, 'completed': completed, 'total': total,
            'active_seconds': float(active_seconds), 'waiting': waiting,
            'eta_active_seconds': eta, 'observed_unix_time': time.time()}


@contextmanager
def guarded_budget():
    """Bind the existing business-priority guard to this experiment's limits.

    This is a scope for the single experiment controller, not a new admission
    policy. The original visibility, freshness and 60-second GPU admission,
    container ownership and release checks remain in the existing guard.
    """
    from . import cpu_fast_pipeline as shared
    previous = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EXECUTION, budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = NEW_LIMIT
            yield guard
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = previous


def accept_worker(attempt, output, *, identity, gpu):
    """Only actual terminal/release and matching science output are accepted.

    The caller must write any durable phase receipt after this check; existence
    of a worker result by itself cannot prove the GPU context was released.
    """
    from .common import read_json, sha_file
    from .speculating_experts import usable
    attempt, output = Path(attempt), Path(output)
    _identity(identity, 'identity')
    if type(gpu) is not bool or not usable(attempt, gpu):
        raise RuntimeError('Worker did not terminate and release its owned resources')
    result = read_json(output)
    if not isinstance(result, dict) or result.get('passed') is not True or result.get('identity') != identity:
        raise RuntimeError('Worker output is missing, failed or has the wrong identity')
    return {'identity': identity, 'gpu': gpu, 'attempt': str(attempt),
            'output_sha256': sha_file(output),
            'terminal_sha256': sha_file(attempt / 'terminal.json'),
            'release_sha256': sha_file(attempt / 'release.json')}
