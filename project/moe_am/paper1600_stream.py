"""One sequential method stream with atomic 80-request science commits.

The launcher supplies native model work, durable compact result writing,
checkpoint capture/restore, resource admission and progress callbacks.  The
coordinator never starts a model, downloads inputs or changes platform services.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
import traceback
from pathlib import Path

from .common import atomic_json, read_json, sha_file

BLOCK_SIZE = 80
SCHEMA = 'paper1600-sequential-stream-v1'


def _identity(arm, rows, binding):
    value = dict(schema=SCHEMA, arm=arm, binding=binding,
                 requests=[{'id': r['id'], 'category': r['category'],
                            'document_group': r['document_group']} for r in rows])
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def _validate_rows(rows):
    rows = tuple(rows)
    if not rows:
        raise ValueError('The stream cannot be empty')
    ids = []
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k]
                for k in ('id', 'category', 'document_group')):
            raise ValueError('Every stream request needs ID, category and document group')
        ids.append(row['id'])
    if len(set(ids)) != len(ids):
        raise ValueError('A stream cannot repeat a request')
    return rows


def _block_path(root, start, total):
    return root / ('block-%04d-%04d' % (start, min(start + BLOCK_SIZE, total)))


def _inside(folder, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('Output path must be relative to its block')
    original = folder / name
    resolved = original.resolve()
    if original.is_symlink() or not resolved.is_relative_to(folder.resolve()):
        raise ValueError('Output escaped the owned block')
    return original


def _read_completed(folder, identity, start, rows):
    path = folder / 'commit.json'
    if not path.exists():
        return None
    if folder.is_symlink() or path.is_symlink():
        raise ValueError('Block or completion receipt is a symlink')
    value = read_json(path)
    if (value.get('schema') != SCHEMA or value.get('identity') != identity
            or value.get('start') != start or value.get('end') != start + len(rows)
            or value.get('request_ids') != [r['id'] for r in rows]):
        raise ValueError('Committed block belongs to a different frozen stream')
    files = value.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('Committed block has no result files')
    for name, expected in files.items():
        target = _inside(folder, name)
        if not target.is_file() or sha_file(target) != expected:
            raise ValueError('Committed compact result has changed: ' + name)
    return value


def _post_seal_maintenance(folder, identity, record):
    """Read the separate post-commit journal; a crash may leave it absent."""
    path = folder / 'maintenance_after_seal.json'
    if path.is_symlink():
        raise ValueError('Post-seal maintenance journal is a symlink')
    if not path.exists():
        return None
    value = read_json(path)
    if (value.get('schema') != 'paper1600-post-seal-maintenance-v1'
            or value.get('identity') != identity or value.get('start') != record['start']
            or value.get('end') != record['end'] or value.get('commit_sha256') != sha_file(folder / 'commit.json')):
        raise ValueError('Post-seal maintenance journal identity differs')
    for key in ('block_seal_seconds', 'checkpoint_cleanup_seconds'):
        v = value.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError('Invalid post-seal maintenance duration')
    return value


def _discard_unsealed(folder, identity, start):
    if not folder.exists():
        return
    marker = folder / 'attempt.json'
    if not folder.is_symlink() and folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
        return
    if folder.is_symlink() or marker.is_symlink() or not marker.is_file():
        raise RuntimeError('Unsealed block is not an identifiable owned attempt')
    info = read_json(marker)
    if info.get('schema') != SCHEMA or info.get('identity') != identity or info.get('start') != start:
        raise RuntimeError('Unsealed block belongs to a different stream')
    if (folder / 'commit.json').exists():
        raise RuntimeError('A committed science block cannot be discarded')
    shutil.rmtree(folder)


def run(root, rows, *, arm, binding, run_one, write_result, save_checkpoint,
        restore_checkpoint, guard, budget, progress=lambda _: None):
    """Run one stream; only an entire committed block advances official state.

    ``write_result(folder, index, row, result)`` returns nonempty relative
    result file names. ``save_checkpoint(folder, end)`` writes the durable
    state for the *completed* block; ``restore_checkpoint(folder, end)`` must
    restore both true fine history and real expert GPU payload as applicable.
    On failure the caller must retire its worker; a fresh worker restores the
    latest sealed checkpoint and reruns the unsealed block.
    """
    if arm not in ('demand', 'local', 'fate'):
        raise ValueError('Unknown method stream')
    callbacks = (run_one, write_result, save_checkpoint, restore_checkpoint, guard, budget, progress)
    if not all(callable(x) for x in callbacks):
        raise TypeError('Every stream integration callback must be callable')
    rows = _validate_rows(rows)
    entered = time.perf_counter()
    maintenance = dict(result_write_seconds=0., checkpoint_write_seconds=0.,
                       block_seal_seconds=0., checkpoint_cleanup_seconds=0.)
    recovery_wall_seconds = 0.
    identity = _identity(arm, rows, binding)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / 'stream.json'
    cfg = dict(schema=SCHEMA, identity=identity, arm=arm, binding=binding,
               request_count=len(rows), block_size=BLOCK_SIZE)
    if cfg_path.exists():
        if cfg_path.is_symlink() or read_json(cfg_path) != cfg:
            raise ValueError('Existing stream configuration differs')
    else:
        atomic_json(cfg_path, cfg)
    committed = []
    for start in range(0, len(rows), BLOCK_SIZE):
        folder = _block_path(root, start, len(rows))
        record = _read_completed(folder, identity, start, rows[start:start + BLOCK_SIZE])
        if record is None:
            break
        committed.append(record)
    position = sum(len(record['request_ids']) for record in committed)
    previously_sealed_maintenance = {
        name: sum(float(record.get('maintenance_before_seal_seconds', {}).get(name, 0.)) for record in committed)
        for name in maintenance
    }
    missing_maintenance = []
    for record in committed:
        journal = _post_seal_maintenance(_block_path(root, record['start'], len(rows)), identity, record)
        if journal is None:
            missing_maintenance.append(record['start'])
        else:
            for name in ('block_seal_seconds', 'checkpoint_cleanup_seconds'):
                previously_sealed_maintenance[name] += journal[name]
    if missing_maintenance:
        # The crash may occur between commit and journal publication; no exact
        # duration can be recovered, so never report a misleading partial sum.
        for name in ('block_seal_seconds', 'checkpoint_cleanup_seconds'):
            previously_sealed_maintenance[name] = None
    # Never skip over an invalid/missing earlier block.
    for later in range(position + BLOCK_SIZE, len(rows), BLOCK_SIZE):
        if (_block_path(root, later, len(rows)) / 'commit.json').exists():
            raise ValueError('A committed block occurs after a missing block')
    if position:
        recovery_started = time.perf_counter()
        guard()
        last_start = ((position - 1) // BLOCK_SIZE) * BLOCK_SIZE
        checkpoint_dir = _block_path(root, last_start, len(rows)) / 'checkpoint'
        checkpoint_file = checkpoint_dir / 'checkpoint.json'
        if (checkpoint_dir.is_symlink() or checkpoint_file.is_symlink() or not checkpoint_file.is_file()
                or sha_file(checkpoint_file) != committed[-1].get('checkpoint_manifest_sha256')):
            raise ValueError('Latest committed checkpoint is missing or changed')
        restore_checkpoint(checkpoint_dir, position)
        recovery_wall_seconds = time.perf_counter() - recovery_started
    started = time.perf_counter()
    for start in range(position, len(rows), BLOCK_SIZE):
        maintenance_before = dict(maintenance)
        guard(); budget(0)
        end = min(start + BLOCK_SIZE, len(rows))
        folder = _block_path(root, start, len(rows))
        _discard_unsealed(folder, identity, start)
        folder.mkdir(parents=True)
        atomic_json(folder / 'attempt.json', dict(schema=SCHEMA, identity=identity, start=start))
        files = {}
        try:
            for index in range(start, end):
                guard(); budget(0)
                row = rows[index]
                result = run_one(row, index)
                work_started = time.perf_counter()
                names = write_result(folder, index, row, result)
                if not isinstance(names, (list, tuple)) or not names:
                    raise ValueError('Every request must supply compact durable results')
                for name in names:
                    target = _inside(folder, name)
                    if name in files or not target.is_file():
                        raise ValueError('Compact result file is missing or reused')
                    files[name] = sha_file(target)
                maintenance['result_write_seconds'] += time.perf_counter() - work_started
                elapsed = time.perf_counter() - started
                completed_here = index + 1 - position
                progress(dict(arm=arm, completed=index + 1, total=len(rows),
                              sealed=start, elapsed_seconds=elapsed,
                              estimated_remaining_seconds=(elapsed / completed_here * (len(rows)-index-1))))
            guard(); budget(0)
            work_started = time.perf_counter()
            checkpoint = save_checkpoint(folder / 'checkpoint', end)
            maintenance['checkpoint_write_seconds'] += time.perf_counter() - work_started
            if not isinstance(checkpoint, dict) or not checkpoint:
                raise ValueError('State checkpoint must return an explicit receipt')
            checkpoint_file = folder / 'checkpoint' / 'checkpoint.json'
            if checkpoint_file.is_symlink() or not checkpoint_file.is_file():
                raise ValueError('Checkpoint receipt file is missing')
            receipt = dict(schema=SCHEMA, identity=identity, start=start, end=end,
                           request_ids=[r['id'] for r in rows[start:end]],
                           files=files, checkpoint=checkpoint,
                           maintenance_before_seal_seconds={k: maintenance[k]-maintenance_before[k] for k in maintenance},
                           checkpoint_manifest_sha256=sha_file(checkpoint_file))
            work_started = time.perf_counter()
            atomic_json(folder / 'commit.json', receipt)
            _read_completed(folder, identity, start, rows[start:end])
            maintenance['block_seal_seconds'] += time.perf_counter() - work_started
            committed.append(receipt)
            # Keep just one *payload* checkpoint. Earlier result files and
            # block receipts stay intact; only last committed state resumes.
            if start:
                previous = _block_path(root, start-BLOCK_SIZE, len(rows)) / 'checkpoint'
                if previous.is_symlink():
                    raise RuntimeError('Prior checkpoint directory became a symlink')
                if previous.is_dir():
                    work_started = time.perf_counter()
                    shutil.rmtree(previous)
                    maintenance['checkpoint_cleanup_seconds'] += time.perf_counter() - work_started
            atomic_json(folder / 'maintenance_after_seal.json', dict(
                schema='paper1600-post-seal-maintenance-v1', identity=identity,
                start=start, end=end, commit_sha256=sha_file(folder / 'commit.json'),
                block_seal_seconds=maintenance['block_seal_seconds']-maintenance_before['block_seal_seconds'],
                checkpoint_cleanup_seconds=maintenance['checkpoint_cleanup_seconds']-maintenance_before['checkpoint_cleanup_seconds'],
                timing_scope='commit publication and verification; prior checkpoint deletion; journal publication excluded'))
        except BaseException as error:
            # Write separate failure evidence; never create a commit receipt.
            atomic_json(root / 'failures' / ('block-%04d-%d.json' % (start, time.time_ns())),
                dict(schema=SCHEMA, identity=identity,
                start=start, exception=repr(error), traceback=traceback.format_exc()))
            raise
    return dict(schema=SCHEMA, identity=identity, arm=arm, completed=len(rows),
                blocks=len(committed), this_run_wall_seconds=time.perf_counter()-started,
                recovery_wall_seconds=recovery_wall_seconds,
                maintenance_this_attempt_seconds=maintenance,
                maintenance_previously_sealed_seconds=previously_sealed_maintenance,
                maintenance_previously_sealed_incomplete_blocks=missing_maintenance,
                stream_total_this_attempt_seconds=time.perf_counter()-entered)
