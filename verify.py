#!/usr/bin/env python3
"""Verify public files and re-compute both WildChat latency reports without loading weights."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read(name):
    return json.loads((ROOT / name).read_bytes())


def validate_files():
    index = {}
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        sha, name = line.split('  ', 1)
        target = ROOT / name
        require(name not in index and re.fullmatch(r'[0-9a-f]{64}', sha), name)
        require(target.resolve() == target and target.is_relative_to(ROOT) and target.is_file(), name)
        with target.open('rb') as src:
            require(file_digest(src, 'sha256').hexdigest() == sha, name)
        index[name] = sha
    print(f'Checked {len(index):,} file hashes.', flush=True)
    return index


def verify_runtime(index):
    with (ROOT / 'verification/runtime.csv').open(encoding='utf-8', newline='') as src:
        runs = list(csv.DictReader(src))
    require(len(runs) == len({r['proof'] for r in runs}) == 28, 'Runtime table')
    for r in runs:
        name = r['proof']
        require(name in index, name)
        data = read(name)
        cfg = read(Path(name).with_name('config.json'))
        require(data['passed'] and r['gpu_released'] == 'True' and r['exit_code'] == '0', name)
        require(0 < data['peak_sample_bytes'] == int(r['gpu_sample_peak_bytes'])
                <= cfg['budget_bytes'] == int(r['gpu_limit_bytes']), name)
        require(int(r['requests']) == data['requests'] == cfg['requests'], name)
        for key in ('family', 'split', 'task'):
            require(cfg[key] == r[key], name)
    for tier, count, matched in [('d1', 79, 79), ('d2', 52, 34)]:
        rows = read('verification/' + tier + '.json')
        require(len(rows) == count and sum(r['snapshot_matches'] for r in rows) == matched, tier)
        for r in rows:
            path = r['path']
            require(index[path] == r['public_sha256'], path)
            key = Path(path).stem if path.startswith('project/moe_am/') else path.removeprefix('project/')
            for config in r['configs']:
                require(config in index and read(config)['sources'][key] == r['original_sha256'], config)
    print('Verified 28 resource records and 131 source version records.', flush=True)


def main():
    verify_runtime(validate_files())
    for entry in ['dataset/restore.py', 'results/verify_results.py']:
        subprocess.run([sys.executable, '-B', str(ROOT / entry)], check=True)


if __name__ == '__main__':
    main()
