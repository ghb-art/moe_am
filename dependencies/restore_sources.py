"""Fetch or check only the source files in sources.json. No packages are installed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time
from urllib.error import URLError
from urllib.request import build_opener, HTTPRedirectHandler


class DirectOnly(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(url, digest):
    for attempt in range(3):
        try:
            with build_opener(DirectOnly).open(url, timeout=35) as src:
                data = src.read(4 << 20)
            break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if sha256(data).hexdigest() != digest:
        raise ValueError("unexpected source digest")
    return data


def safe_path(name):
    path = PurePosixPath(name)
    if (path.is_absolute() or '..' in path.parts or not path.parts or str(path) != name
            or not re.fullmatch(r'[a-zA-Z0-9_./-]+', name)):
        raise ValueError(f'invalid path in lock file: {name!r}')
    return path


def entries(lock, projects):
    seen = set()
    for key in sorted(projects):
        project = lock[key]
        repo, rev = project['repository'], project['commit']
        if not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+', repo) or not re.fullmatch(r'[a-f0-9]{40}', rev):
            raise ValueError('invalid project reference')
        for name, item in project['files'].items():
            dest = safe_path(item['path'])
            digest = item['sha256']
            if dest in seen or not re.fullmatch('[a-f0-9]{64}', digest):
                raise ValueError('duplicate destination or invalid hash')
            seen.add(dest)
            yield dest, f'https://raw.githubusercontent.com/{repo}/{rev}/{safe_path(name)}', digest


def materialize(root, job, fetch):
    relative, url, digest = job
    dest = root / relative
    if dest.resolve() != dest:
        raise ValueError("symlink in output path")
    if not dest.exists():
        if not fetch:
            raise FileNotFoundError("missing file")
        data = download(url, digest)
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open('xb') as stream:
            stream.write(data)
    if not dest.is_file() or dest.stat().st_size > (4 << 20) or sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError("existing file differs, refused to overwrite")


def main():
    lock = json.loads(Path(__file__).with_name('sources.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='dedicated destination directory')
    parser.add_argument('--project', action='append', choices=sorted(lock), help='repeat to select multiple projects')
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--fetch', action='store_true', help='fetch missing files, then verify')
    actions.add_argument('--verify', action='store_true', help='verify offline')
    args = parser.parse_args()
    jobs = list(entries(lock, set(args.project or lock)))
    root = args.root.resolve()
    errors = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        running = [(job[0], pool.submit(materialize, root, job, args.fetch)) for job in jobs]
        for path, future in running:
            try:
                future.result()
            except (OSError, ValueError) as exc:
                print(f'{path}: {exc}', file=sys.stderr)
                errors += 1
    print(f'Checked {len(jobs)-errors}/{len(jobs)} source files')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
