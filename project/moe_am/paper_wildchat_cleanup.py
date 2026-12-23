"""One-time cleanup of the seven explicitly authorized old artifact sets."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from pathlib import Path

ROOT = Path('/opt/moe/data/results')
OUT = Path('/opt/moe/data/execution/deepseek_paper_wildchat1600_v1/cleanup')
EXPECTED = {'spec': 1, 'profile': 4, 'memory': 120, 'five': 18,
            'mechanism': 50, 'history': 2, 'sim': 2400}


def groups():
    r = ROOT
    return {
        'spec': [r/'deepseek_speculating_experts_v1/calibration/estimator_data.safetensors'],
        'profile': [r/'local_cross_layer_noextra_v1'/d/f'torch_profile_{s}.json'
                    for d in ('profile', 'profile_live') for s in ('early', 'late')],
        'memory': [p for p in (r/'local_cross_layer_noextra_v1/memory').rglob('*')
                   if p.suffix in ('.csv', '.log') and p.is_file()],
        'five': list((r/'deepseek_five_core_comparison_v1/timing/profile').glob('*/traces/*.json.gz')),
        'mechanism': list((r/'deepseek_mechanism_comparison_v1/accuracy/requests').glob('*/events.parquet')),
        'history': [r/'deepseek_history_prediction_v1/prediction_events.jsonl',
                    r/'deepseek_history_prediction_v1/evaluation/c4/prediction_events.jsonl'],
        'sim': list((r/'deepseek_wildchat_fine_sim_lru_v1/evaluation').rglob('*.jsonl.gz')),
    }


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def open_references(inodes, paths):
    found = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            descriptors = list((proc/'fd').iterdir())
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
        for fd in descriptors:
            try:
                s = fd.stat()
                if (s.st_dev, s.st_ino) in inodes:
                    found.append((proc.name, str(fd)))
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                continue
        try:
            with (proc/'maps').open() as maps:
                for line in maps:
                    if any(p in line for p in paths):
                        found.append((proc.name, 'maps'))
                        break
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
    return found


def main():
    if OUT.exists():
        raise RuntimeError('Cleanup receipt already exists; do not repeat')
    gs = groups()
    if {k: len(v) for k, v in gs.items()} != EXPECTED:
        raise RuntimeError('Authorized file inventory changed; no deletion performed')
    entries = []
    by_inode = {}
    for group, files in gs.items():
        for path in sorted(files):
            if path.is_symlink() or not path.resolve(strict=True).is_relative_to(ROOT.resolve()):
                raise RuntimeError(f'Unsafe cleanup path: {path}')
            s = path.stat()
            if not stat.S_ISREG(s.st_mode):
                raise RuntimeError(f'Not a regular file: {path}')
            key = (s.st_dev, s.st_ino)
            if key not in by_inode:
                by_inode[key] = digest(path)
            entries.append(dict(group=group, path=str(path), dev=s.st_dev, ino=s.st_ino,
                                size=s.st_size, mtime_ns=s.st_mtime_ns, sha256=by_inode[key]))
    if sum(next(e['size'] for e in entries if (e['dev'], e['ino']) == key)
           for key in by_inode) != 2_281_408_569:
        raise RuntimeError('Authorized unique byte count changed; no deletion performed')
    refs = open_references(set(by_inode), {e['path'] for e in entries})
    if refs:
        raise RuntimeError(f'Files still open or mapped: {refs[:10]}')
    OUT.mkdir(parents=True)
    manifest = dict(status='prepared', created_unix=time.time(), groups=EXPECTED,
                    unique_bytes=2_281_408_569, files=entries,
                    limitation='Old per-event replay and profiler details listed here will be unavailable; reports retained.')
    path = OUT/'manifest.json'
    with path.open('x') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    # Recheck after manifest creation so the removal applies to the inventoried identities.
    if open_references(set(by_inode), {e['path'] for e in entries}):
        raise RuntimeError('A cleanup candidate became open; no deletion performed')
    for e in entries:
        p = Path(e['path']); s = p.stat()
        if (p.is_symlink() or (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) !=
                (e['dev'], e['ino'], e['size'], e['mtime_ns'])):
            raise RuntimeError(f'Candidate changed during cleanup: {p}')
    removed = []
    try:
        for e in entries:
            Path(e['path']).unlink()
            removed.append(e['path'])
    finally:
        with (OUT/'outcome.json').open('x') as f:
            json.dump(dict(status='complete' if len(removed) == len(entries) else 'partial',
                           removed=removed, finished_unix=time.time()), f, ensure_ascii=False)
            f.flush(); os.fsync(f.fileno())
    print(json.dumps(dict(removed=len(removed), unique_bytes=manifest['unique_bytes'],
                          manifest=str(path)), ensure_ascii=False))


if __name__ == '__main__':
    main()
