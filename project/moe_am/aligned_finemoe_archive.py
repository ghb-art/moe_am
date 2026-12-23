"""Storage and host-only integrity checks for the original ExpertMapStore archive."""

from array import array
from ast import literal_eval
from hashlib import sha256
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from .aligned_finemoe import LAYOUTS, MAP_CAPACITY
from .common import atomic_json, read_json, sha_file


INDICES = {
    'deepseek': 'd2cdb2f325f6682cf3ad1ad2526a9f979d857390b579380c0331d975136e0acf',
    'qwen': '41b9356101ebf8e7519e150dc811f80c4226e727301fbb032b890f006ed0be83',
}


def _header(stream, dtype, shape):
    if stream.read(8) != b'\x93NUMPY\x01\x00':
        raise ValueError('Unexpected NPY version')
    size = struct.unpack('<H', stream.read(2))[0]
    if not 0 < size <= 4096:
        raise ValueError('Invalid FineMoE NPY header length')
    actual = literal_eval(stream.read(size).decode('ascii'))
    if actual != dict(descr=dtype, fortran_order=False, shape=shape):
        raise ValueError('FineMoE array shape or dtype mismatch')


def payload_hash(path, family):
    """Check the exact np.savez schema emitted by ExpertMapStore.export_store_data."""
    layout = LAYOUTS[family]
    h = sha256()
    with ZipFile(path) as z:
        if sorted(z.namelist()) != ['embeds.npy', 'maps.npy', 'version.npy'] or any(
                item.compress_type != ZIP_STORED for item in z.infolist()):
            raise ValueError('Unexpected FineMoE archive contents')
        with z.open('version.npy') as stream:
            _header(stream, '<i8', ())
            if stream.read(9) != struct.pack('<q', 1):
                raise ValueError('Unsupported FineMoE map version')
        for name, shape in [('embeds.npy', (MAP_CAPACITY, 2048)),
                            ('maps.npy', (MAP_CAPACITY, layout.layers, layout.experts))]:
            with z.open(name) as stream:
                _header(stream, '<f4', shape)
                width = shape[-1]
                remaining = math.prod(shape)
                while remaining:
                    n = min(remaining, 65536)
                    block = stream.read(n * 4)
                    if len(block) != n * 4:
                        raise ValueError('Truncated FineMoE payload')
                    h.update(block)
                    values = array('f', block)
                    if name == 'maps.npy':
                        if min(values) < 0 or any(not abs(sum(values[i:i+width]) - 1) <= 3e-5
                                                  for i in range(0, n, width)):
                            raise ValueError('Invalid probabilities in FineMoE history')
                    elif not all(map(math.isfinite, values)):
                        raise ValueError('Invalid FineMoE embeddings')
                    remaining -= n
                if stream.read(1):
                    raise ValueError('Trailing FineMoE map data')
    return h.hexdigest()


def verify_archive(family, directory, expected):
    root = Path(directory)
    data, record = root / 'maps.npz', root / 'manifest.json'
    if any(p.is_symlink() or not p.is_file() for p in (data, record)):
        raise ValueError('Expected a complete FineMoE map directory with maps.npz and manifest.json')
    manifest = read_json(record)
    if any(manifest.get(k) != value for k, value in expected.items()):
        raise ValueError('FineMoE map identity mismatch')
    if manifest.get('files') != {'maps.npz': sha_file(data)}:
        raise ValueError('FineMoE archive hash mismatch')
    if payload_hash(data, family) != manifest.get('map_sha256'):
        raise ValueError('FineMoE arrays do not match the collected history')
    return manifest


def publish_archive(context, store, frozen, expected):
    """Publish the manifest last. An interrupted export can never look complete."""
    if frozen['map_size'] != expected['map_size'] or frozen['dropped_updates']:
        raise ValueError('Incomplete FineMoE collection')
    root = Path(context.options['map_dir'])
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.collect-', dir=root) as temp:
        stage = Path(temp)
        data = store.export_store_data(stage / 'maps')
        record = dict(expected, map_sha256=frozen['map_sha256'],
                      files={'maps.npz': sha_file(data)})
        atomic_json(stage / 'manifest.json', record)
        verify_archive(context.family, stage, expected)
        context.guard()
        os.link(data, root / 'maps.npz')
        os.link(stage / 'manifest.json', root / 'manifest.json')
    return verify_archive(context.family, root, expected)
