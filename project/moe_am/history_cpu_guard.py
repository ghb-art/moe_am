"""Private CPU-only admission for history preflight while existing GPU work runs.

This is deliberately separate from the GPU campaign monitor: it never grants
GPU admission, never changes platform services, and never publishes its lease
as the shared latest GPU lease. Existing GPU processes are pinned by both PID
and Linux process start time; any new or unidentifiable process fails closed.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import shutil
import time

from . import guard as legacy
from .common import atomic_json
from .joint_guard import Monitor as GPUMonitor

POLICY = 'history_cpu_only_existing_gpu_processes_v1'


def process_starttime(pid):
    """Return field 22, parsing after the final ')' in Linux /proc/PID/stat."""
    if type(pid) is not int or pid <= 0:
        raise ValueError('GPU process PID is invalid')
    value = Path('/proc', str(pid), 'stat').read_text()
    head, sep, tail = value.rpartition(')')
    if not sep or not head.startswith(str(pid) + ' ('):
        raise ValueError('GPU process stat is malformed')
    fields = tail.split()
    if len(fields) < 20 or not fields[19].isdigit():
        raise ValueError('GPU process start time is missing')
    return int(fields[19])


def cpu_snapshot(state, baseline, identity=process_starttime, *, now=None):
    """Derive CPU admission while retaining the complete original observation.

    `baseline` is captured once from a valid observation and never expanded.
    The existing PID set may shrink, but a new PID or a recycled PID blocks.
    """
    out = deepcopy(state)
    out['admission_policy'] = POLICY
    out['original_gpu_idle'] = state.get('idle')
    blockers = state.get('gpu_service_blockers', [])
    out['original_gpu_blockers'] = list(blockers) if isinstance(blockers, list) else ['Malformed original blockers']
    pids = state.get('foreign_gpu_pids')
    reasons = []
    observed = {}
    now = time.time() if now is None else now
    stamp = state.get('time')
    if (not isinstance(stamp, (int, float)) or isinstance(stamp, bool)
            or not math.isfinite(stamp) or not 0 <= now - stamp <= 4):
        reasons.append('GPU/business observation stale or unknown')
    gpu = state.get('gpu')
    if (not isinstance(gpu, dict) or any(type(gpu.get(k)) is not int for k in ('free_bytes','total_bytes','utilization'))
            or gpu['total_bytes'] <= 0 or not 0 <= gpu['free_bytes'] <= gpu['total_bytes']
            or not 0 <= gpu['utilization'] <= 100):
        reasons.append('GPU resource observation unavailable or malformed')
    if (state.get('error') or not isinstance(pids, list)
            or any(type(pid) is not int or pid <= 0 for pid in pids)
            or len(set(pids)) != len(pids)):
        reasons.append('GPU process inventory unavailable or malformed')
    else:
        try:
            for pid in pids:
                if type(pid) is not int or pid <= 0:
                    raise ValueError('Malformed PID')
                start = identity(pid)
                if type(start) is not int or start < 0:
                    raise ValueError('Malformed process start time')
                observed[pid] = start
        except (OSError, ValueError, TypeError):
            reasons.append('GPU process identity unavailable or malformed')
    if not reasons:
        if baseline is None:
            baseline = dict(observed)
        elif any(pid not in baseline or baseline[pid] != start for pid, start in observed.items()):
            reasons.append('New or recycled GPU process observed')
    # Re-run the original health predicates with just the explicitly pinned
    # PID list suppressed. vLLM state, counters, observer errors and GPU typo
    # work retain their original fail-closed behavior.
    health_input = deepcopy(state)
    health_input['foreign_gpu_pids'] = []
    healthy, health_reasons = legacy.gpu_services_idle(health_input)
    reasons.extend(health_reasons)
    out['idle'] = bool(healthy and not reasons)
    out['gpu_service_blockers'] = reasons
    out['cpu_allowed_gpu_processes'] = [{'pid':pid,'starttime':start} for pid,start in sorted((baseline or {}).items())]
    out['cpu_observed_gpu_processes'] = [{'pid':pid,'starttime':start} for pid,start in sorted(observed.items())]
    return out, baseline


class Monitor(GPUMonitor):
    """Monitor an isolated CPU-only lease; the GPU monitor is unchanged."""
    def __init__(self, *args, allowed_pids, identity=process_starttime, **kwargs):
        super().__init__(*args, **kwargs)
        self._cpu_identity = identity
        if not isinstance(allowed_pids, (set, frozenset)):
            raise ValueError('Explicit initial GPU PID set is required')
        self._cpu_gpu_baseline = {}
        for pid in allowed_pids:
            if type(pid) is not int or pid <= 0:
                raise ValueError('Explicit GPU PID set is malformed')
            start = identity(pid)
            if type(start) is not int or start < 0:
                raise ValueError('Initial GPU process identity is malformed')
            self._cpu_gpu_baseline[pid] = start

    def wait(self, gpu=False):
        if gpu:
            raise RuntimeError('CPU-only history monitor cannot authorize GPU tasks')
        return super().wait(gpu=False)

    def _loop(self):
        while not self.stop.is_set():
            state, self._cpu_gpu_baseline = cpu_snapshot(
                legacy.snapshot(), self._cpu_gpu_baseline, self._cpu_identity)
            state = self._combine_visibility(state)
            # _combine_visibility reports the parent GPU policy; restore the
            # explicit CPU identity so workers and audits cannot confuse it.
            state['admission_policy'] = POLICY
            state['observed_at'] = time.time()
            state['expires_at'] = state['observed_at'] + 4
            visible = state['platform_gpu_visibility']
            if visible['passed']:
                remaining = max(0., self.visibility_max_age - visible['age_seconds'])
                state['expires_at'] = min(state['expires_at'], state['observed_at'] + remaining)
            state['data_free_bytes'] = shutil.disk_usage(legacy.DATA).free
            if legacy.running_allowed(state):
                self.idle_since = self.idle_since or time.monotonic()
            else:
                self.idle_since = None
            state['idle_seconds'] = time.monotonic() - self.idle_since if self.idle_since else 0
            self.state = state
            atomic_json(self.path, state)
            # No write to latest_lease.json: the GPU controller owns its own
            # independently enforced lease and must never consume this one.
            self.stop.wait(self.poll)


HistoryCPUMonitor = Monitor
