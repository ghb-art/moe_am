"""A two-part fixed coarse bank backed by an unchanged WildChat bank.

The new file contains *only* newly selected records.  A manifest identifies
selected old rows and binds both parts to SHA-256 digests.  Loading produces
one canonical-ordered NumPy bank compatible with ``FineState``; this copies
the selected data into RAM, never into a second on-disk copy of the old bank.
This module performs no inference or selection.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

import numpy as np

from .common import sha_file
from .fine_sim_lru_replay import as_numpy_bank, load_fixed_bank, stable_coordinate

SCHEMA = 'wildchat-diverse-split-bank-v1'
NAMES = ('keys_a', 'keys_m', 'values_a', 'values_m', 'flags')
LIMIT = 500_000_000
FREE_RESERVE = 20 * 1024**3


def _coordinate_check(coordinates):
    keys = []
    for c in coordinates:
        if (not isinstance(c, dict) or not isinstance(c.get('request_id'), str)
                or not c['request_id'] or type(c.get('decode_step')) is not int
                or c['decode_step'] < 1 or not isinstance(c.get('document_group'), str)
                or not c['document_group'] or not isinstance(c.get('category'), str)
                or not c['category']):
            raise ValueError('Each record needs request ID, decode >= 1, document group and category')
        keys.append(stable_coordinate(c))
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate record coordinates')
    return keys


def _tensor_bank(arrays, n):
    """Convert CPU arrays to the original safetensors BF16/FP32/uint8 schema."""
    import torch
    dims = {'keys_a': (25, n, 64), 'keys_m': (25, n, 64),
            'values_a': (n, 26, 2048), 'values_m': (n, 26, 2048),
            'flags': (25, n)}
    result = {}
    for name in NAMES:
        x = arrays[name]
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or tuple(x.shape) != dims[name]:
            raise ValueError('Invalid CPU tensor geometry: ' + name)
        if name.startswith('values_'):
            if x.dtype == torch.uint16:
                x = x.view(torch.bfloat16)  # reinterpret BF16 bits, do not numerically convert
            if x.dtype != torch.bfloat16:
                raise ValueError('Historical values must be raw BF16: ' + name)
        elif x.dtype != (torch.uint8 if name == 'flags' else torch.float32):
            raise ValueError('Unexpected tensor dtype: ' + name)
        result[name] = x.contiguous()
    return result


def _json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def _old_files(folder):
    """SHA-bind every regular file under the original bank, rejecting symlinks."""
    folder = Path(folder).resolve()
    found = {}
    def fail(error):
        raise error
    for parent, dirs, files in os.walk(folder, followlinks=False, onerror=fail):
        for name in sorted(dirs):
            entry = Path(parent) / name
            if entry.is_symlink():
                raise ValueError('Symlink in original bank: ' + str(entry))
        for name in sorted(files):
            entry = Path(parent) / name
            info = entry.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('Non-regular file in original bank: ' + str(entry))
            relative = entry.relative_to(folder).as_posix()
            found[relative] = {'bytes': info.st_size, 'sha256': sha_file(entry)}
    if 'manifest.json' not in found or 'bank.safetensors' not in found:
        raise ValueError('Original bank is missing required files')
    return dict(sorted(found.items()))


def export_split_bank(output_dir, old_dir, retained_rows, new_arrays, new_coordinates,
                      *, limit_bytes=LIMIT, free_reserve_bytes=FREE_RESERVE):
    """Export new rows and references to selected old rows, without copying old files.

    ``new_arrays`` uses the old bank geometry, with the new record count as its
    row axis. ``retained_rows`` are row indices into the sealed original bank.
    New coordinates need not be sorted; the manifest fixes canonical order.
    Output directory must not exist. Existing old bank files are verified by
    the original loader. On success return the output manifest.
    """
    from safetensors.torch import save_file

    old_dir, output_dir = Path(old_dir).resolve(), Path(output_dir).resolve()
    if type(limit_bytes) is not int or not 0 < limit_bytes <= LIMIT:
        raise ValueError('Bank limit cannot exceed 500,000,000 bytes')
    if type(free_reserve_bytes) is not int or free_reserve_bytes < 0:
        raise ValueError('Invalid disk reserve')
    if output_dir == old_dir or old_dir in output_dir.parents:
        raise ValueError('New bank must be outside the sealed original bank')
    if output_dir.exists():
        raise FileExistsError(output_dir)
    old_arrays, old_coords, _ = load_fixed_bank(old_dir)
    old_files = _old_files(old_dir)
    old_keys = _coordinate_check(old_coords)
    requested_rows = list(retained_rows)
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in requested_rows):
        raise ValueError('Original bank rows must be integers')
    rows = [int(i) for i in requested_rows]
    if len(rows) != len(set(rows)) or any(i < 0 or i >= len(old_keys) for i in rows):
        raise ValueError('Invalid or duplicate original bank row')
    new_coordinates = list(new_coordinates)
    new_keys = _coordinate_check(new_coordinates)
    tensors = _tensor_bank(new_arrays, len(new_coordinates))
    tagged = [(old_keys[i], 'old', i, old_coords[i]) for i in rows]
    tagged += [(key, 'new', i, new_coordinates[i]) for i, key in enumerate(new_keys)]
    tagged.sort(key=lambda x: x[0])
    if len(tagged) > 2000 or len({x[0] for x in tagged}) != len(tagged):
        raise ValueError('Bank must contain at most 2000 unique real records')
    logical_bytes = len(tagged) * 225_817
    if logical_bytes > limit_bytes:
        raise ValueError('Logical payload exceeds bank limit')
    old_backing = sum(x['bytes'] for x in old_files.values())
    # Calculate the complete JSON before writing: coordinates may include long
    # source paths, so a flat 64 KiB allowance is not enough for 2000 rows.
    delta_estimate = len(new_coordinates) * 225_817 + 65536
    row_manifest = [{'source': source, 'row': row, 'coordinate': coordinate}
                    for _, source, row, coordinate in tagged]
    draft = {'schema': SCHEMA, 'old_dir': str(old_dir), 'old_files': old_files,
             'new_file': {'name': 'new.safetensors', 'bytes': delta_estimate, 'sha256': 'f' * 64},
             'rows': row_manifest, 'records': len(tagged), 'logical_payload_bytes': logical_bytes,
             'old_shared_backing_bytes': old_backing, 'budget_bytes': limit_bytes,
             'minimum_free_bytes': free_reserve_bytes, 'total_shared_backing_bytes': limit_bytes}
    # Fixed five-tensor safetensors header is bounded by the 64 KiB allowance;
    # the extra 1 KiB covers changed decimal widths and small schema overhead.
    new_estimate = delta_estimate + len(_json_bytes(draft)) + 1024
    if old_backing + new_estimate > limit_bytes:
        raise ValueError('Existing backing plus new payload and manifest exceeds bank limit')
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_dir.parent).free - new_estimate < free_reserve_bytes:
        raise OSError('Insufficient disk reserve for new payload')
    tmp = Path(tempfile.mkdtemp(prefix='.' + output_dir.name + '.', dir=output_dir.parent))
    try:
        delta_path = tmp / 'new.safetensors'
        save_file(tensors, str(delta_path))
        manifest = {'schema': SCHEMA, 'old_dir': str(old_dir), 'old_files': old_files,
                    'new_file': {'name': delta_path.name, 'bytes': delta_path.stat().st_size,
                                 'sha256': sha_file(delta_path)},
                    'rows': row_manifest,
                    'records': len(tagged), 'logical_payload_bytes': logical_bytes,
                    'old_shared_backing_bytes': old_backing,
                    'budget_bytes': limit_bytes, 'minimum_free_bytes': free_reserve_bytes}
        # Account for the manifest itself; the decimal field width can change.
        manifest['total_shared_backing_bytes'] = 0
        while True:
            data = _json_bytes(manifest)
            total = old_backing + delta_path.stat().st_size + len(data)
            if total == manifest['total_shared_backing_bytes']:
                break
            manifest['total_shared_backing_bytes'] = total
        if total > limit_bytes:
            raise ValueError('Actual shared backing, including manifests, exceeds bank limit')
        (tmp / 'manifest.json').write_bytes(data)
        if shutil.disk_usage(tmp).free < free_reserve_bytes:
            raise OSError('Disk reserve crossed during export')
        os.rename(tmp, output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(tmp)
        raise


def load_split_bank(folder):
    """Verify both parts and return (numpy arrays, canonical coordinates, audit).

    Arrays are a new single resident allocation, valid inputs for FineState;
    values_a/m expose BF16 bit patterns as NumPy uint16, matching the old loader.
    """
    from safetensors.torch import load_file

    folder = Path(folder).resolve()
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Unexpected split bank schema')
    old_dir = Path(manifest['old_dir'])
    old_arrays, old_coords, _ = load_fixed_bank(old_dir)
    actual_old = _old_files(old_dir)
    if actual_old != manifest['old_files']:
        raise ValueError('Shared original bank identity changed')
    entry = manifest['new_file']
    if entry['name'] != 'new.safetensors':
        raise ValueError('Unexpected new-bank filename')
    delta_path = folder / entry['name']
    if delta_path.stat().st_size != entry['bytes'] or sha_file(delta_path) != entry['sha256']:
        raise ValueError('New bank identity changed')
    delta = load_file(str(delta_path), device='cpu')
    n_new = delta['values_a'].shape[0]
    delta = _tensor_bank(delta, n_new)
    old_np, new_np = as_numpy_bank(old_arrays), as_numpy_bank(delta)
    rows = manifest['rows']
    coords = [x['coordinate'] for x in rows]
    keys = _coordinate_check(coords)
    if keys != sorted(keys) or len(rows) != manifest['records'] or len(rows) > 2000:
        raise ValueError('Invalid canonical bank order or record count')
    n = len(rows)
    out = {'keys_a': np.empty((25, n, 64), np.float32),
           'keys_m': np.empty((25, n, 64), np.float32),
           'values_a': np.empty((n, 26, 2048), np.uint16),
           'values_m': np.empty((n, 26, 2048), np.uint16),
           'flags': np.empty((25, n), np.uint8)}
    for dst, item in enumerate(rows):
        source, index = item['source'], item['row']
        if type(index) is not int or source not in ('old', 'new'):
            raise ValueError('Malformed source reference')
        src, length = (old_np, len(old_coords)) if source == 'old' else (new_np, n_new)
        if not 0 <= index < length:
            raise ValueError('Source row out of range')
        if source == 'old' and item['coordinate'] != old_coords[index]:
            raise ValueError('Original source coordinate changed')
        for name in ('keys_a', 'keys_m', 'flags'):
            out[name][:, dst] = src[name][:, index]
        for name in ('values_a', 'values_m'):
            out[name][dst] = src[name][index]
    logical = sum(x.nbytes for x in out.values())
    total = sum(x['bytes'] for x in actual_old.values()) + delta_path.stat().st_size + manifest_path.stat().st_size
    if (logical != manifest['logical_payload_bytes'] or total != manifest['total_shared_backing_bytes']
            or sum(x['bytes'] for x in actual_old.values()) != manifest['old_shared_backing_bytes']
            or total > min(LIMIT, manifest['budget_bytes'])):
        raise ValueError('Bank storage accounting mismatch')
    return out, coords, {'records': n, 'logical_payload_bytes': logical,
                         'old_shared_backing_bytes': manifest['old_shared_backing_bytes'],
                         'new_file_bytes': entry['bytes'], 'total_shared_backing_bytes': total,
                         'manifest_sha256': sha_file(manifest_path)}
