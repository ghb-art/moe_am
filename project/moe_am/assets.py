"""Pinned official model assets; single stream, bounded rate, resumable weights."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.request
import urllib.error
import urllib.parse

from .common import atomic_json, check_lease, read_json, sha_file, BusinessBusy, now
from .spec import MODELS

RATE = 8 << 20
OFFICIAL_DOWNLOAD_ENDPOINT = 'https://huggingface.co'
METADATA = {'config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
            'special_tokens_map.json', 'tokenizer.model', 'added_tokens.json', 'vocab.json',
            'merges.txt', 'chat_template.jinja', 'model.safetensors.index.json'}

def normalize_download_endpoint(endpoint):
    """A public HTTPS file origin, optionally with a clean path prefix."""
    if not isinstance(endpoint, str) or not endpoint or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in endpoint):
        raise ValueError('Download endpoint must be a clean HTTPS URL')
    try:
        parsed = urllib.parse.urlsplit(endpoint)
        parsed.port  # Reject malformed ports before an endpoint reaches launch logs.
    except ValueError as exc:
        raise ValueError('Download endpoint must be a clean HTTPS URL') from exc
    if (parsed.scheme != 'https' or not parsed.hostname or '\\' in parsed.netloc or parsed.username is not None
            or parsed.password is not None or '?' in endpoint or '#' in endpoint
            or not re.fullmatch(r'(?:/[A-Za-z0-9._~-]+)*/?', parsed.path)
            or any(part in {'.', '..'} for part in parsed.path.split('/'))):
        raise ValueError('Download endpoint requires HTTPS without credentials, query or fragment')
    return urllib.parse.urlunsplit(('https', parsed.netloc, parsed.path.rstrip('/'), '', ''))

def info_for(entry):
    url = f"https://huggingface.co/api/models/{entry['repo']}/revision/{entry['revision']}?blobs=true"
    with urllib.request.urlopen(url, timeout=25) as response:
        info = json.load(response)
    if info['sha'] != entry['revision']:
        raise ValueError('Official revision differs')
    return info

def matches(path, row, *, prior=None):
    if not path.is_file() or path.stat().st_size != row['size']:
        return False
    lfs = row.get('lfs') or {}
    if lfs.get('sha256'):
        if prior:
            record = prior.get(path.name, {})
            if record.get('sha256') == lfs['sha256'] and record.get('size') == path.stat().st_size and record.get('mtime_ns') == path.stat().st_mtime_ns:
                return True
        return sha_file(path) == lfs['sha256']
    content = path.read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
    return blob == row['blobId']

def download(entry, row, *, lease_path=None, download_endpoint=OFFICIAL_DOWNLOAD_ENDPOINT, no_proxy=False):
    download_endpoint = normalize_download_endpoint(download_endpoint)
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
                    deadline = max(deadline, time.monotonic()) + len(block) / RATE
                    while time.monotonic() < deadline:
                        check_lease(lease_path)
                        time.sleep(max(0., min(.25, deadline - time.monotonic())))
                    if time.monotonic() - last_print >= 20:
                        stream.flush()
                        print(json.dumps({'phase': 'model_asset_downloading', 'repo': entry['repo'],
                            'file': target.name, 'bytes': have + received, 'total_bytes': expected}), flush=True)
                        last_print = time.monotonic()
                stream.flush();__import__('os').fsync(stream.fileno())
    if not matches(partial, row):
        raise RuntimeError('Downloaded asset SHA/size differs from pinned official source')
    partial.replace(target)
    print(json.dumps({'phase': 'model_asset_verified', 'repo': entry['repo'], 'file': target.name,
                      'bytes': expected}), flush=True)

def ensure(keys, kind='metadata', lease_path=None, overrides=None, *, download_endpoint=OFFICIAL_DOWNLOAD_ENDPOINT, no_proxy=False):
    download_endpoint = normalize_download_endpoint(download_endpoint)
    summaries = {}
    for key in keys:
        check_lease(lease_path)
        entry = dict(MODELS[key]);entry['path'] = (overrides or {}).get(key, entry['path'])
        info = info_for(entry)
        rows = [x for x in info['siblings'] if x['rfilename'] in METADATA or
                (kind == 'weights' and x['rfilename'].endswith('.safetensors'))]
        directory = Path(entry['path']);directory.mkdir(parents=True, exist_ok=True)
        prior_path = directory / '.moe_am_verified.json'
        previous = read_json(prior_path) if prior_path.exists() else {}
        if previous and (previous.get('repo') != entry['repo'] or previous.get('revision') != entry['revision']):
            raise RuntimeError('Existing asset verification belongs to a different official revision')
        prior = previous.get('files', {})
        verified = dict(prior)
        remaining = sum(x['size'] - min(x['size'], (directory / (x['rfilename'] + '.incomplete')).stat().st_size
                        if (directory / (x['rfilename'] + '.incomplete')).exists() else 0)
                        for x in rows if not (directory / x['rfilename']).exists())
        if shutil.disk_usage(directory).free < remaining + (20 << 30):
            raise RuntimeError('Insufficient capacity for remaining official model assets plus reserve')
        for row in rows:
            check_lease(lease_path)
            path = directory / row['rfilename']
            if not matches(path, row, prior=verified):
                download(entry, row, lease_path=lease_path, download_endpoint=download_endpoint, no_proxy=no_proxy)
            verified[path.name] = {'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns,
                'sha256': (row.get('lfs') or {}).get('sha256') or sha_file(path), 'blob_id': row.get('blobId')}
            core = {'repo': entry['repo'], 'revision': entry['revision'], 'files': dict(verified)}
            if {k:previous.get(k) for k in core} != core:
                previous = dict(core, verified_at=now())
                atomic_json(prior_path, previous)
        index = read_json(directory / 'model.safetensors.index.json')
        shards = set(index['weight_map'].values())
        complete = all((directory / name).is_file() for name in shards)
        if kind == 'weights' and not complete:
            raise RuntimeError('Official model weights are incomplete after download')
        summaries[key] = {'repo': entry['repo'], 'revision': entry['revision'], 'path': str(directory),
            'required_weight_shards': len(shards), 'weight_files_present': sum((directory / n).is_file() for n in shards),
            'complete_checkpoint': complete, 'metadata_verified': True}
    return summaries

def main():
    p = argparse.ArgumentParser();p.add_argument('--models', default='deepseek,qwen35,mixtral')
    p.add_argument('--kind', choices=['metadata', 'weights'], default='metadata')
    p.add_argument('--lease-path');p.add_argument('--model-path', action='append', default=[])
    p.add_argument('--download-endpoint', type=normalize_download_endpoint, default=OFFICIAL_DOWNLOAD_ENDPOINT)
    p.add_argument('--download-no-proxy', action='store_true')
    p.add_argument('--receipt', required=True);a=p.parse_args()
    overrides=dict(x.split('=', 1) for x in a.model_path)
    try:
        result=ensure(a.models.split(','),a.kind,a.lease_path,overrides,
                      download_endpoint=a.download_endpoint,no_proxy=a.download_no_proxy)
        atomic_json(a.receipt, {'passed': True, 'kind': a.kind, 'models': result, 'completed_at': now()})
    except BusinessBusy:
        raise SystemExit(75)

if __name__ == '__main__': main()
