#!/usr/bin/env python3
"""Fetch or check model configuration and tokenizer files. No weights or remote code."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import urlopen

from restore_models import PINS, check

FILES = {'config.json', 'generation_config.json', 'model.safetensors.index.json',
         'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'merges.txt', 'vocab.json'}


def entries(root, selected, tokenizer_only):
    models = json.loads(Path(__file__).with_name('models.json').read_bytes())['models']
    check(len(models) == len(PINS) and {m['repo'] for m in models} == PINS.keys(), 'Invalid models')
    for m in models:
        repo = m['repo']
        if selected and repo != selected:
            continue
        revision, name, _ = PINS[repo]
        check((m['revision'], m['directory']) == (revision, name), repo)
        check(set(m['metadata']) <= FILES and 'tokenizer.json' in m['metadata'], 'Unexpected metadata')
        for filename, item in m['metadata'].items():
            if tokenizer_only and filename != 'tokenizer.json':
                continue
            path = root / name / filename
            check(not path.is_symlink() and not path.parent.is_symlink(), 'Refusing symlink')
            check(0 < item['size'] < 32 << 20, 'Unexpected file size')
            yield path, item, f'https://huggingface.co/{repo}/resolve/{revision}/{filename}'


def ensure(job, verify_only):
    path, item, url = job
    present = path.exists()
    if present or verify_only:
        check(path.is_file() and path.stat().st_size == item['size'], f'Missing or changed file {path}')
        data = path.read_bytes()
    else:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=45) as stream:
                    check(stream.geturl().startswith('https://'), 'Expected HTTPS')
                    data = stream.read(item['size'] + 1)
                break
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    check(len(data) == item['size'] and sha256(data).hexdigest() == item['sha256'], f'File mismatch {path}')
    if not present:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open('xb') as stream:
            stream.write(data)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--repo', choices=list(PINS))
    parser.add_argument('--tokenizer-only', action='store_true', help='only tokenizer.json')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    jobs = list(entries(args.root.resolve(), args.repo, args.tokenizer_only))
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [(p[0], pool.submit(ensure, p, args.verify_only)) for p in jobs]
        failures = []
        for path, task in tasks:
            try:
                task.result()
                print(f'OK {path}', flush=True)
            except (ValueError, OSError) as exc:
                failures.append((path, type(exc).__name__))
    if failures:
        raise SystemExit('Check failed for ' + ', '.join(f'{p} ({reason})' for p, reason in failures))


if __name__ == '__main__':
    main()
