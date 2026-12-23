"""Private CPU-only admission while already-observed platform GPU work runs.

The container has no GPU devices and CUDA_VISIBLE_DEVICES is empty. This
adapter cannot authorize a GPU launch. The real-model smoke keeps the original
GPU-priority monitor, unchanged. Existing quotas, visibility, freshness, memory,
disk budgets and PID/start-time checks remain enforced.
"""
from copy import deepcopy
import math
import time

from .history_cpu_guard import process_starttime

POLICY = 'incremental_cpu_only_known_gpu_v1'
CPU_ONLY_IGNORED = frozenset((
    'GPU manager is not unloaded', 'GPU manager pending active or unknown',
    'GPU manager queued active or unknown', 'GPU manager leases active or unknown',
    'vllm_running active or unknown', 'vllm_waiting active or unknown',
    'Non-experiment GPU process present or unknown'))


def cpu_snapshot(state, baseline, identity=process_starttime, *, now=None):
    value = deepcopy(state)
    value['original_gpu_idle'] = state.get('idle')
    blockers = state.get('gpu_service_blockers', [])
    value['original_gpu_blockers'] = list(blockers) if isinstance(blockers, list) else ['Malformed original blockers']
    value['admission_policy'] = POLICY
    reasons = [r for r in value['original_gpu_blockers'] if r not in CPU_ONLY_IGNORED]
    now = time.time() if now is None else now
    stamp = state.get('time')
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or not 0 <= now-stamp <= 4 or state.get('error')):
        reasons.append('CPU observation stale or unknown')
    visibility = state.get('platform_gpu_visibility')
    if not isinstance(visibility, dict) or visibility.get('passed') is not True:
        reasons.append('Platform GPU visibility not verified')
    health = state.get('vllm_health')
    if not isinstance(health, dict): health = {}
    def counter(number):
        return (type(number) in (int, float) and math.isfinite(number)
                and number >= 0 and int(number) == number)
    if (health.get('status') != 'healthy' or 'error' not in health or health['error'] is not None
            or health.get('state') not in ('ready', 'unloaded')
            or any(not counter(health.get(k)) for k in ('pending', 'queued', 'leases'))
            or any(not counter(state.get(k)) for k in ('vllm_running', 'vllm_waiting'))):
        reasons.append('Platform GPU health/counters unknown')
    gpu = state.get('gpu')
    if not isinstance(gpu, dict): gpu = {}
    if (any(type(gpu.get(k)) is not int for k in ('free_bytes', 'total_bytes', 'utilization'))
            or not 0 <= gpu.get('free_bytes', -1) <= gpu.get('total_bytes', 0)
            or gpu.get('total_bytes', 0) <= 0 or not 0 <= gpu.get('utilization', -1) <= 100):
        reasons.append('GPU observation malformed')
    pids, observed = state.get('foreign_gpu_pids'), {}
    if (not isinstance(pids, list) or any(type(p) is not int or p <= 0 for p in pids)
            or len(pids) != len(set(pids))):
        reasons.append('GPU process inventory unknown')
    else:
        try:
            observed = {p: identity(p) for p in pids}
            if any(type(start) is not int or start < 0 for start in observed.values()):
                raise ValueError('Invalid process identity')
        except (OSError, ValueError, TypeError):
            reasons.append('GPU process identity unknown')
    if not reasons:
        if baseline is None:
            baseline = dict(observed)
        elif any(baseline.get(p) != start for p, start in observed.items()):
            reasons.append('New or recycled GPU process observed')
    value['idle'] = not reasons
    value['gpu_service_blockers'] = reasons
    value['cpu_allowed_gpu_processes'] = [{'pid': p, 'starttime': s} for p, s in sorted((baseline or {}).items())]
    return value, baseline


def cpu_monitor_type(parent):
    class CpuOnlyMonitor(parent):
        def __init__(self, *args, **kwargs):
            self._cpu_baseline = None
            super().__init__(*args, **kwargs)

        def _combine_visibility(self, state, **kwargs):
            value = super()._combine_visibility(state, **kwargs)
            value, self._cpu_baseline = cpu_snapshot(value, self._cpu_baseline)
            return value

        def wait(self, gpu=False):
            if gpu:
                raise RuntimeError('CPU-only monitor cannot authorize GPU work')
            return super().wait(gpu=False)
    return CpuOnlyMonitor
