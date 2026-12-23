"""Qwen-only resumable download with elapsed I/O included in pacing.

The original downloader remains unchanged. This adapter preserves its file,
identity and lease checks, and reads its rate setting dynamically. The sole
transport behavior change is how an elapsed chunk is charged to the deadline.
"""
from pathlib import Path
import json
import re
import shutil
import time
import urllib.request

from . import assets
from .common import check_lease


def download(entry, row, *, lease_path=None,
             download_endpoint=assets.OFFICIAL_DOWNLOAD_ENDPOINT, no_proxy=False):
    download_endpoint = assets.normalize_download_endpoint(download_endpoint)
    directory = Path(entry['path']);directory.mkdir(parents=True, exist_ok=True)
    target = directory / row['rfilename']
    if target.exists():
        raise RuntimeError('Refuse to overwrite existing incompatible model asset: ' + str(target))
    partial = target.with_name(target.name + '.incomplete')
    have = partial.stat().st_size if partial.exists() else 0
    expected = row['size']
    if have > expected:
        raise ValueError('Partial asset longer than official size')
    url = f"{download_endpoint}/{entry['repo']}/resolve/{entry['revision']}/{row['rfilename']}"
    if have < expected:
        check_lease(lease_path)
        print(json.dumps({'phase': 'model_asset_download_started', 'repo': entry['repo'],
            'file': target.name, 'download_endpoint': download_endpoint,
            'download_no_proxy': no_proxy, 'resume_bytes': have, 'total_bytes': expected}), flush=True)
        request = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
        open_url = (urllib.request.build_opener(urllib.request.ProxyHandler({})).open
                    if no_proxy else urllib.request.urlopen)
        with open_url(request, timeout=25) as response:
            if have and response.status != 206:
                raise RuntimeError('Server did not honor resume range; preserve partial file')
            if have:
                matched = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                if not matched or int(matched[1]) != have or int(matched[3]) != expected or int(matched[2]) != expected - 1:
                    raise RuntimeError('Resume Content-Range differs from pinned asset; preserve partial')
            start = time.monotonic();received = 0;last_print = start;deadline = start
            with partial.open('ab') as stream:
                while True:
                    check_lease(lease_path)
                    block = response.read(1 << 20)
                    if not block:
                        break
                    if shutil.disk_usage(directory).free < (20 << 30) + len(block):
                        raise RuntimeError('Model download disk reserve reached')
                    stream.write(block);received += len(block)
                    if have + received > expected:
                        raise ValueError('Official response exceeds model asset size')
                    # Reading/writing this block consumes its pacing budget.
                    # Reset after a long stall; do not bank unused burst credit.
                    deadline = max(deadline + len(block) / assets.RATE, time.monotonic())
                    while time.monotonic() < deadline:
                        check_lease(lease_path)
                        time.sleep(max(0., min(.25, deadline - time.monotonic())))
                    if time.monotonic() - last_print >= 20:
                        stream.flush()
                        print(json.dumps({'phase': 'model_asset_downloading', 'repo': entry['repo'],
                            'file': target.name, 'bytes': have + received, 'total_bytes': expected}), flush=True)
                        last_print = time.monotonic()
                stream.flush();__import__('os').fsync(stream.fileno())
    if not assets.matches(partial, row):
        raise RuntimeError('Downloaded asset SHA/size differs from pinned official source')
    partial.replace(target)
    print(json.dumps({'phase': 'model_asset_verified', 'repo': entry['repo'], 'file': target.name,
                      'bytes': expected}), flush=True)
