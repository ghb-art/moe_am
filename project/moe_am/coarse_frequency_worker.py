"""Bounded worker over the sealed WildChat build split; no model forward."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import coarse_frequency_pipeline as pipeline

REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCE = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
BUILD = SOURCE / 'collection/build/trace_manifest_0800.json'
VALIDATION = SOURCE / 'collection/validation/trace_manifest.json'
CHECKPOINT_SCHEMA = 'coarse-frequency-worker-checkpoint-v1'


def validate_manifests(build, validation):
    for data, kind, count in ((build, 'build', 800), (validation, 'validation', 80)):
        if (not data.get('passed') or data.get('kind') != kind
                or data.get('model_revision') != REVISION
                or data.get('request_count') != count
                or len(data.get('traces', [])) != count):
            raise ValueError('Sealed manifest identity differs: ' + kind)
        ids = [str(row.get('id', '')) for row in data['traces']]
        groups = [str(row.get('document_group', '')) for row in data['traces']]
        if '' in ids or '' in groups or len(set(ids)) != len(ids):
            raise ValueError('Invalid request or document group identities')
    build_ids = {r['id'] for r in build['traces']}
    valid_ids = {r['id'] for r in validation['traces']}
    build_groups = {r['document_group'] for r in build['traces']}
    valid_groups = {r['document_group'] for r in validation['traces']}
    if build_ids & valid_ids or build_groups & valid_groups:
        raise ValueError('Build and validation data overlap')
    return valid_groups


def read_checkpoint(path, identity):
    path = Path(path)
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError('Checkpoint must be a regular file')
    value = read_json(path)
    state = value.get('state')
    if (value.get('schema') != CHECKPOINT_SCHEMA or value.get('identity') != identity
            or not isinstance(state, dict) or value.get('state_sha256') != digest(state)):
        raise ValueError('Checkpoint identity or checksum differs')
    return state


def write_checkpoint(path, identity, state, guard):
    guard()
    pipeline.budget(2 << 20)
    atomic_json(path, {'schema': CHECKPOINT_SCHEMA, 'identity': identity,
                       'state_sha256': digest(state), 'state': state, 'at': now()})


def publish_exclusive(path, value, guard):
    """Fsync then exclusively link; interrupted work never replaces a result."""
    guard()
    pipeline.budget(4 << 20)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode='w', encoding='utf8', prefix='.frequency-',
                                         dir=path.parent, delete=False)
    name = Path(handle.name)
    try:
        with handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        guard()
        os.link(name, path)
    finally:
        if name.exists():
            name.unlink()


def run(output, checkpoint, lease):
    output, checkpoint = Path(output).resolve(), Path(checkpoint).resolve()
    root = pipeline.ROOT.resolve()
    if output != root / 'selection.json' or checkpoint != root / 'checkpoint.json':
        raise ValueError('Output paths must be within the independent study')
    if output.exists():
        raise FileExistsError('A completed selection cannot be replaced')
    guard = lambda: check_lease(lease)
    guard()
    pipeline.budget(4 << 20)
    from .wildchat_bank import memory_snapshot, pool
    from .coarse_frequency_select import select
    import numpy as np

    build, validation = read_json(BUILD), read_json(VALIDATION)
    excluded = validate_manifests(build, validation)
    manifest_sha, validation_sha = sha_file(BUILD), sha_file(VALIDATION)
    sources = pipeline.sources()
    identity = {'build_sha256': manifest_sha, 'validation_sha256': validation_sha,
                'sources_sha256': digest(sources), 'numpy_version': np.__version__,
                'capacity': 2500, 'affinity': 0.4, 'revision': REVISION}
    resume = read_checkpoint(checkpoint, identity)
    started = time.monotonic()
    keys, rows, source_counts = pool(build['traces'], guard=guard)
    result = select(keys, rows, source_manifest_sha256=manifest_sha, capacity=2500,
                    affinity=0.4, guard=guard, validation_groups=excluded,
                    resume_state=resume,
                    checkpoint=lambda state: write_checkpoint(checkpoint, identity, state, guard))
    guard()
    if sha_file(BUILD) != manifest_sha or sha_file(VALIDATION) != validation_sha or pipeline.sources() != sources:
        raise RuntimeError('Input manifest or source code changed during selection')
    result.update(at=now(), identity=identity, source_manifest=str(BUILD),
                  validation_manifest=str(VALIDATION), validation_manifest_sha256=validation_sha,
                  source_counts=source_counts, candidate_key_bytes=int(keys['a'].nbytes + keys['m'].nbytes),
                  elapsed_seconds=time.monotonic() - started, memory=memory_snapshot(),
                  cpu_only=True, self_contained=False,
                  original_bank_modified=False, selected_value_storage='read-only original traces')
    publish_exclusive(output, result, guard)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('select',))
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--lease', required=True)
    args = parser.parse_args()
    result = run(args.output, args.checkpoint, args.lease)
    print(json.dumps({'selected_count': result['selected_count'], 'passed': result['passed']}))


if __name__ == '__main__':
    main()
