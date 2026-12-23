"""Read-only identity and selection receipt for the independent sampled bank."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import os

from moe_am.common import atomic_json, digest, read_json, sha_file

PROJECT = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_sampled_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_coarse1000_sampled_v1')
RESULT = ROOT / 'selection'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SETTINGS = {'seed':17, 'candidate_per_request':8, 'query_per_request':4,
            'candidate_draw':128, 'candidate_block':64, 'query_block':256,
            'capacity':1000, 'quota_per_class':25, 'target_layers':list(range(1,27)),
            'similarity':'GPU FP32, TF32 disabled', 'gain':'FP64 weighted reduction',
            'raw_values':'native BF16 source references', 'first_decode_candidate':False}


def _need(value, message):
    if not value:
        raise RuntimeError(message)


def _file(path):
    path = Path(path)
    _need(not path.is_symlink() and path.is_file(), 'Missing or unsafe file: ' + str(path))
    return path


def prepare_config():
    """Freeze new package sources without modifying the old study identity."""
    from coarse1000_select_v2 import runner as old
    from moe_am import coarse1000_layer1_worker as legacy
    from .runtime import budget

    path = ROOT / 'config.json'
    if path.exists():
        return read_config()
    parent = old.read_config()
    package = PROJECT / 'coarse1000_sampled_v1'
    _need(package.is_dir() and not package.is_symlink(), 'Unsafe sampled source directory')
    files = sorted(package.glob('*.py'))
    _need(files and all(p.is_file() and not p.is_symlink() for p in files), 'Invalid sampled source')
    hashes = {str(p.relative_to(PROJECT)):sha_file(p) for p in files}
    old_checkpoint = _file(old.RESULT / 'checkpoint.json')
    # A deterministic identity lets an interrupted source copy resume in the
    # same directory.  Completion time is tracked by the owner receipts.
    body = {'schema':'coarse1000-sampled-gpu-v1', 'settings':SETTINGS,
            'revision':REVISION, 'parent_selection_identity':parent['identity'],
            'legacy_identity':parent['legacy_identity'],
            'continuation_identity':parent['continuation_identity'],
            'build_manifest_sha256':parent['build_manifest_sha256'],
            'validation_manifest_sha256':parent['validation_manifest_sha256'],
            'model_receipt_sha256':parent['model_receipt_sha256'],
            'baseline_sha256':sha_file(_file(legacy.OLD)),
            'old_checkpoint_sha256':sha_file(old_checkpoint),
            'source_sha256':hashes}
    config = {**body, 'identity':digest(body)}
    directory = EXECUTION / 'source' / config['identity']
    missing_bytes = 0
    for source in files:
        destination = directory / source.relative_to(PROJECT)
        if destination.exists() or destination.is_symlink():
            _need(sha_file(_file(destination)) == hashes[str(source.relative_to(PROJECT))],
                  'Incomplete snapshot differs: ' + str(destination))
        else:
            missing_bytes += source.stat().st_size
    budget(missing_bytes + (128 << 10))
    for source in files:
        destination = directory / source.relative_to(PROJECT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            _need(sha_file(_file(destination)) == hashes[str(source.relative_to(PROJECT))],
                  'Incomplete snapshot differs: ' + str(destination))
            continue
        fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix='.source-')
        try:
            with os.fdopen(fd, 'wb') as out, source.open('rb') as inp:
                shutil.copyfileobj(inp, out); out.flush(); os.fsync(out.fileno())
            _need(sha_file(temporary) == hashes[str(source.relative_to(PROJECT))], 'Source changed while copying')
            os.link(temporary, destination, follow_symlinks=False)
        finally:
            Path(temporary).unlink(missing_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    atomic_json(path, config)
    return read_config()


def read_config():
    """Verify the sampled code identity and its pinned old data identities."""
    from coarse1000_select_v2 import runner as old

    config = read_json(_file(ROOT / 'config.json'))
    _need(isinstance(config, dict) and config.get('schema') == 'coarse1000-sampled-gpu-v1'
          and config.get('identity') == digest({k:v for k,v in config.items() if k != 'identity'}),
          'Sampled configuration identity differs')
    parent = old.read_config()
    for key in ('continuation_identity', 'build_manifest_sha256', 'model_receipt_sha256'):
        _need(config.get(key) == parent.get(key), 'Old data identity differs: ' + key)
    _need(config.get('parent_selection_identity') == parent.get('identity'),
          'Old selection source identity differs')
    _need(config.get('settings') == SETTINGS and config.get('revision') == REVISION,
          'Sampled method or model revision differs')
    sources = config.get('source_sha256')
    _need(isinstance(sources, dict) and sources, 'Sampled source inventory missing')
    package = PROJECT / 'coarse1000_sampled_v1'
    _need(package.is_dir() and not package.is_symlink(), 'Unsafe sampled source directory')
    actual_sources = {str(p.relative_to(PROJECT)) for p in package.glob('*.py')}
    _need(actual_sources == set(sources), 'Sampled source inventory changed')
    for name, expected in sources.items():
        relative = Path(name)
        _need(not relative.is_absolute() and '..' not in relative.parts
              and relative.parts[0] == 'coarse1000_sampled_v1', 'Unsafe source name')
        current = _file(PROJECT / relative)
        frozen = _file(EXECUTION / 'source' / config['identity'] / relative)
        _need(sha_file(current) == expected and sha_file(frozen) == expected,
              'Sampled source or snapshot changed: ' + name)
    return config


def verify_selection_receipt(config):
    """Return source-bound selection and coverage after their owner finishes."""
    _need(config == read_config(), 'Selection configuration changed')
    receipt = read_json(_file(RESULT / 'complete.json'))
    selection_path = _file(RESULT / 'selection.json')
    coverage_path = _file(RESULT / 'coverage.json.gz')
    _need(receipt.get('schema') == 'coarse1000-sampled-selection-v1'
          and receipt.get('passed') is True and receipt.get('identity') == config['identity']
          and receipt.get('selection_sha256') == sha_file(selection_path)
          and receipt.get('coverage_sha256') == sha_file(coverage_path),
          'Sampled selection receipt differs')
    selection = read_json(selection_path)
    n = selection.get('selected_count')
    _need(selection.get('passed') is True and selection.get('model_revision') == REVISION
          and selection.get('source_manifest_sha256') == config['build_manifest_sha256']
          and selection.get('run_identity') == config['identity']
          and type(n) is int and 0 < n <= 1000
          and len(selection.get('representatives', [])) == n,
          'Sampled selection geometry or provenance differs')
    for phase in ('gpu_selection', 'gpu_coverage'):
        proof = receipt.get(phase)
        _need(isinstance(proof, dict) and proof.get('passed') is True, 'Missing owner proof: ' + phase)
        attempt = Path(proof.get('attempt', ''))
        _need(not attempt.is_symlink() and attempt.is_dir()
              and attempt.resolve().is_relative_to((EXECUTION / 'guard' / 'attempts').resolve()),
              'Unsafe selection owner: ' + phase)
        for name in ('terminal.json', 'release.json', 'complete.json'):
            _need(sha_file(_file(attempt / name)) == proof.get(name + '_sha256'),
                  'Selection owner evidence changed: ' + phase + '/' + name)
        terminal, release, complete = (read_json(attempt / name) for name in
                                       ('terminal.json', 'release.json', 'complete.json'))
        _need(terminal.get('ExitCode') == 0 and terminal.get('Running') is False
              and terminal.get('Pid') == 0 and terminal.get('OOMKilled') is False
              and release.get('released') is True and complete.get('passed') is True
              and complete.get('GPU') is True
              and release.get('gpu_release', {}).get('verified') is True,
              'Selection owner not normally released: ' + phase)
    return {'passed':True, 'identity':config['identity'],
            'continuation_identity':config['continuation_identity'],
            'build_manifest_sha256':config['build_manifest_sha256'],
            'model_receipt_sha256':config['model_receipt_sha256'],
            'selection_path':str(selection_path), 'selection_sha256':receipt['selection_sha256'],
            'coverage_sha256':receipt['coverage_sha256'], 'selected_count':n}
