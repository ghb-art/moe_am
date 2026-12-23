#!/usr/bin/env python3
"""Recover the exact official weight shards for the WildChat experiments.

Python 3.9+ with the standard library. Run restore_metadata.py for the model metadata first. Existing targets are always checked and never overwritten.
Re-run after interruption to resume a .partial file when supported by the server.
Only the two pinned public Hugging Face repositories are supported.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PINS = {
    'deepseek-ai/DeepSeek-V2-Lite': ('604d5664dddd88a0433dbae533b7fe9472482de0', 'DeepSeek-V2-Lite-604d5664', 4),
    'Qwen/Qwen3.6-35B-A3B': ('995ad96eacd98c81ed38be0c5b274b04031597b0', 'Qwen3.6-35B-A3B-995ad96e', 26),
}
CHUNK = 8 << 20


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, record):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size == record['size'],
          f'Missing file or wrong size: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(CHUNK), b''):
            digest.update(data)
    check(digest.hexdigest() == record['sha256'], f'SHA256 mismatch: {path}')


def partial(path):
    return path.with_name(path.name + '.partial')


def remaining(path, item):
    temp = partial(path)
    offset = temp.stat().st_size if temp.exists() else 0
    check(offset <= item['size'], f'Oversized partial file: {temp}')
    return item['size'] - offset


def plan(root, entry):
    repo = entry['repo']
    revision, dirname, total = PINS[repo]
    check((entry['revision'], entry['directory']) == (revision, dirname), 'Unexpected model revision or directory')
    directory = root / dirname
    check(not directory.is_symlink(), f'Unexpected model directory link: {directory}')
    files = {item['path']: item for item in entry['files']}
    check(len(files) == len(entry['files']) == total, f'Incomplete or duplicate manifest for {repo}')
    receipt = directory / '.moe_am_verified.json'
    recorded = {}
    if receipt.exists():
        meta = json.loads(receipt.read_bytes())
        check((meta['repo'], meta['revision']) == (repo, revision), f'Revision mismatch: {receipt}')
        recorded = meta['files']
    index = directory / 'model.safetensors.index.json'
    if index.exists():
        check(set(json.loads(index.read_bytes())['weight_map'].values()) == set(files), f'Index mismatch: {index}')
    for n, (name, item) in enumerate(sorted(files.items()), 1):
        width = 6 if total == 4 else 5
        check(name == f'model-{n:05d}-of-{total:0{width}d}.safetensors', f'Unexpected shard: {name}')
        check(type(item['size']) is int and item['size'] > 0 and re.fullmatch('[a-f0-9]{64}', item['sha256']),
              f'Invalid manifest entry: {name}')
        if recorded:
            check(all(recorded[name][k] == item[k] for k in ('size','sha256')), f'Receipt mismatch: {name}')
        target = directory / name
        check(not target.is_symlink() and not partial(target).is_symlink(), f'Unexpected link: {target}')
        url = f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
        yield target, item, url, recorded.get(name, {}).get('mtime_ns')


def download(target, item, url, mtime_ns):
    temp = partial(target)
    offset = temp.stat().st_size if temp.exists() else 0
    size = item['size']
    check(0 <= offset <= size, f'Oversized partial file: {temp}')
    if offset < size:
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        with urlopen(Request(url, headers=headers), timeout=180) as response:
            check(response.geturl().startswith('https://'), 'Expected HTTPS')
            if response.status == 206:
                check(response.headers.get('Content-Range') == f'bytes {offset}-{size-1}/{size}',
                      f'Unexpected resume offset: {temp}')
            elif response.status == 200:
                offset = 0
            else:
                raise ValueError(f'HTTP status {response.status}')
            with temp.open('ab' if offset else 'wb') as stream:
                while offset < size:
                    data = response.read(min(CHUNK, size-offset))
                    if not data:
                        break
                    stream.write(data)
                    offset += len(data)
                stream.flush()
                os.fsync(stream.fileno())
    verify(temp, item)
    if mtime_ns is not None:
        os.utime(temp, ns=(temp.stat().st_atime_ns, mtime_ns))
    os.link(temp, target)
    temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='models.json')
    parser.add_argument('--root', type=Path, required=True, help='parent directory of the model folders')
    parser.add_argument('--repo', choices=list(PINS), help='select only one model')
    parser.add_argument('--reserve-gib', type=float, default=20.5, help='free space to retain after downloading')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify-only', action='store_true', help='check all selected hashes offline')
    mode.add_argument('--dry-run', action='store_true', help='inspect planned downloads without hashing or writing')
    args = parser.parse_args()
    check(args.reserve_gib >= 0, 'Negative reserve')
    root = args.root.resolve()
    models = json.loads(args.manifest.read_bytes())['models']
    entries = [m for m in models if not args.repo or m['repo'] == args.repo]
    check(entries and len({m['repo'] for m in entries}) == len(entries), 'Missing or duplicate model')
    jobs = [job for m in entries for job in plan(root, m)]
    outstanding = [(p,item) for p,item,_,_ in jobs if not p.exists()]
    missing = sum(remaining(p,item) for p,item in outstanding)
    print(f'Selected {len(jobs)} shards. Remaining download size {missing:,} bytes.', flush=True)
    if args.dry_run:
        return
    if not args.verify_only:
        root.mkdir(parents=True, exist_ok=True)
        reserved = int(args.reserve_gib * (1 << 30))
        check(shutil.disk_usage(root).free >= missing + reserved, 'Not enough free disk space for the selected weights')
    for p,item,url,mtime in jobs:
        if args.verify_only or p.exists():
            verify(p, item)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            check(shutil.disk_usage(p.parent).free >= remaining(p,item) + reserved, 'Insufficient disk space')
            download(p, item, url, mtime)
        print(f'OK {p}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except HTTPError as error:
        raise SystemExit(f'Download failed with HTTP {error.code}. Re-run to resume.') from None
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
