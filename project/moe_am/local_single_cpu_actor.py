"""CPU single-predictor actor with fail-closed, metadata-cached lease checks.

The platform's existing external GPU guard remains mandatory. Its lease is
atomically replaced on updates. Every actor message stats that lease; JSON is
read only on identity/metadata changes. Prediction and commit check again
after any stream dependency wait. No global guard function is monkeypatched.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import time

from .common import BusinessBusy
from .local_single_async import SinglePredictionActor


class CachedLease:
    """Fail closed on unknown/busy/stale lease using the guard's exact fields."""

    def __init__(self, path, *, clock=time.time, max_bytes=1 << 20):
        if not path:
            raise ValueError('A live external guard lease is mandatory')
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('Invalid lease size bound')
        self.path, self.clock, self.max_bytes = Path(path), clock, max_bytes
        self._key, self._data = None, None
        self.stats = {'checks': 0, 'stat_calls': 0, 'file_reads': 0,
                      'cache_hits': 0, 'unstable_retries': 0}

    @staticmethod
    def _identity(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def _stat(self):
        self.stats['stat_calls'] += 1
        st = self.path.stat()
        if not stat.S_ISREG(st.st_mode) or st.st_size > self.max_bytes:
            raise BusinessBusy('Guard lease is not a bounded regular file')
        return st

    def _read_stable(self):
        for _ in range(3):
            with self.path.open('rb') as f:
                before = os.fstat(f.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_size > self.max_bytes:
                    raise BusinessBusy('Guard lease is not a bounded regular file')
                raw = f.read(self.max_bytes+1)
                after = os.fstat(f.fileno())
            self.stats['file_reads'] += 1
            current = self._stat()
            if (len(raw) <= self.max_bytes and self._identity(before) == self._identity(after)
                    and self._identity(after) == self._identity(current)):
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise BusinessBusy('Guard lease is not an object')
                return self._identity(current), data
            self.stats['unstable_retries'] += 1
        raise BusinessBusy('Guard lease changed repeatedly during validation')

    def check(self):
        self.stats['checks'] += 1
        try:
            current = self._stat()
            if self._key != self._identity(current):
                self._key, self._data = self._read_stable()
            else:
                self.stats['cache_hits'] += 1
            data = self._data
            expiry, available = data.get('expires_at'), data.get('host_available_bytes')
            if (data.get('idle') is not True or isinstance(expiry, bool)
                    or not isinstance(expiry, (int,float)) or not math.isfinite(expiry)
                    or self.clock() > expiry or isinstance(available, bool)
                    or not isinstance(available, (int,float)) or not math.isfinite(available)
                    or available < (24 << 30)):
                raise BusinessBusy('Business lease busy, unknown, stale or memory reserve reached')
        except BusinessBusy:
            raise
        except (OSError, UnicodeError, ValueError, TypeError, OverflowError, json.JSONDecodeError) as exc:
            raise BusinessBusy('Business lease unavailable or invalid') from exc


class CpuPredictionActor(SinglePredictionActor):
    """FIFO CPU predictor, preserving identical bounded/error behavior."""

    def __init__(self, predictor, *, lease_path, prepare=None,
                 max_pending_bytes=1 << 30, max_messages=32768):
        self.cached_lease = CachedLease(lease_path)
        transfer_prepare = prepare or (lambda _: None)
        def checked_prepare(msg):
            self.cached_lease.check()
            transfer_prepare(msg)
            if msg.kind in ('predict', 'finish'):
                # A finish marker may wait for GPU work. Recheck after waiting,
                # rather than relying on a lease that was valid before it.
                self.cached_lease.check()
        # The parent actor's per-message check_lease(None) is a no-op. The
        # wrapper instead performs stat-based checks without mutating globals.
        super().__init__(predictor, prepare=checked_prepare, lease_path=None,
                         max_pending_bytes=max_pending_bytes, max_messages=max_messages)

    def finish(self):
        rows, stats = super().finish()
        stats['lease_cache'] = dict(self.cached_lease.stats)
        stats['external_guard_required'] = True
        stats['lease_check_policy'] = 'stat each message; stable lease contents cached; recheck after prediction/commit dependency wait'
        return rows, stats


def make_cpu_actor(predictor, stream, *, lease_path, **kwargs):
    """Use proven CUDA event/record_stream handling for D2H branch transfer."""
    from .history_live_hooks import cuda_actor_prepare
    return CpuPredictionActor(predictor, lease_path=lease_path,
        prepare=lambda msg: cuda_actor_prepare(stream, msg), **kwargs)
