"""Reuse the verified bounded asset transport with the new model registry."""
import argparse
import email.utils
import json
import math
import time
import urllib.error

from . import assets
from .common import BusinessBusy, atomic_json, check_lease, now
from .joint_spec import MODELS


def retry_delay(error, attempt):
    """Respect Retry-After and use bounded exponential backoff otherwise."""
    delay = min(600., 30. * (2 ** min(attempt, 5)))
    header = error.headers.get('Retry-After') if error.headers else None
    if header:
        try:
            seconds = float(header)
        except ValueError:
            try:
                seconds = email.utils.parsedate_to_datetime(header).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                seconds = 0.
        if 0 <= seconds < float('inf'):
            delay = max(delay, seconds)
    return delay


def wait_for_retry(seconds, lease_path):
    deadline = time.monotonic() + seconds
    while True:
        check_lease(lease_path)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(1., remaining))


def ensure(keys, kind='metadata', lease_path=None, overrides=None, *, rate_mib=16., **options):
    if any(k not in MODELS for k in keys):
        raise ValueError('Joint assets only support deepseek, qwen3 and tokenizer-only mixtral')
    if kind == 'weights' and 'mixtral' in keys:
        raise ValueError('Mixtral weights are outside this campaign')
    if not math.isfinite(rate_mib) or not 1 <= rate_mib <= 32:
        raise ValueError('Download rate must be between 1 and 32 MiB/s')
    previous = assets.MODELS
    previous_rate = assets.RATE
    try:
        assets.MODELS = MODELS
        assets.RATE = int(rate_mib * (1 << 20))
        for attempt in range(13):
            try:
                return assets.ensure(keys, kind, lease_path, overrides, **options)
            except urllib.error.HTTPError as error:
                if error.code != 429 or attempt == 12:
                    raise
                delay = retry_delay(error, attempt)
                error.close()
                print(json.dumps({'phase':'model_asset_rate_limited', 'http_status':429,
                                  'retry_after_seconds':delay, 'retry_number':attempt+1}), flush=True)
                wait_for_retry(delay, lease_path)
    finally:
        assets.MODELS = previous
        assets.RATE = previous_rate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', default=','.join(MODELS))
    p.add_argument('--kind', choices=['metadata', 'weights'], default='metadata')
    p.add_argument('--lease-path')
    p.add_argument('--model-path', action='append', default=[])
    p.add_argument('--download-endpoint', type=assets.normalize_download_endpoint,
                   default=assets.OFFICIAL_DOWNLOAD_ENDPOINT)
    p.add_argument('--download-no-proxy', action='store_true')
    p.add_argument('--download-rate-mib', type=float, default=16.)
    p.add_argument('--receipt', required=True)
    a = p.parse_args()
    try:
        print(json.dumps({'phase':'model_asset_rate_configured', 'max_mib_per_second':a.download_rate_mib,
                          'kind':a.kind, 'single_connection':True}), flush=True)
        result = ensure(a.models.split(','), a.kind, a.lease_path,
                        dict(x.split('=', 1) for x in a.model_path),
                        download_endpoint=a.download_endpoint, no_proxy=a.download_no_proxy,
                        rate_mib=a.download_rate_mib)
        atomic_json(a.receipt, {'passed':True, 'kind':a.kind, 'models':result,
                               'registry':'joint-qwen3-v2', 'download_rate_mib_per_second':a.download_rate_mib,
                               'completed_at':now()})
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
