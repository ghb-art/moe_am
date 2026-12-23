"""Recognize a tracked root irreversibly exiting in the matched Linux kernel.

An exiting task can still be R/S/D while exit_mm releases large pinned maps.
PF_EXITING is read only for an already sealed worker's exact PID/start time;
Docker terminal, original cleanup, exit zero and NVML release remain required.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import platform
import re

from .common import atomic_json, sha_file
from .gamma_fullgpu_exit_guard_v4 import ExitFinalization as BaseFinalization

KERNEL = '6.8.0-111-generic'
HEADER = '/lib/modules/6.8.0-111-generic/build/include/linux/sched.h'
HEADER_SHA = 'b6f48ef169fd0ca1c1d20da47836f18bec4120e5def4147dd8043b60963ae494'
PF_EXITING = 0x00000004


def kernel_contract():
    return {'kernel_release': KERNEL, 'sched_header': HEADER,
        'sched_header_sha256': HEADER_SHA, 'pf_exiting': PF_EXITING,
        'proc_stat_flags_field': 9, 'proc_stat_start_time_field': 22,
        'scope': 'matched Linux kernel; PF_EXITING does not prove GPU release'}


def verify_kernel_contract():
    path = Path(HEADER)
    if (platform.release() != KERNEL or not path.is_file() or sha_file(path) != HEADER_SHA
            or re.search(r'^#define\s+PF_EXITING\s+0x00000004\b', path.read_text(), re.M) is None):
        raise RuntimeError('Kernel exit-flag contract differs; refuse finalization adaptation')
    return kernel_contract()


def exiting_root(guard, pid, starts):
    if len(starts) != 1:
        raise RuntimeError('Finalization needs exactly one previously tracked root identity')
    expected = next(iter(starts))
    first = guard.process_identity(pid)
    if first is None:
        return {'state': 'absent', 'pid': pid, 'expected_start_time': expected}
    if first['start_time'] != expected:
        raise RuntimeError('Container root PID has been reused')
    try:
        stat = (Path('/proc')/str(pid)/'stat').read_text()
    except FileNotFoundError:
        return {'state': 'absent', 'pid': pid, 'expected_start_time': expected}
    end = stat.rfind(')')
    fields = stat[end + 1:].split()
    if (end < 0 or len(fields) <= 19 or not fields[6].isdigit()
            or not fields[19].isdigit() or int(fields[19]) != expected):
        raise RuntimeError('Container root stat/identity changed or is malformed')
    flags = int(fields[6])
    evidence = {'state': fields[0], 'pid': pid, 'expected_start_time': expected,
        'flags': flags, 'pf_exiting': bool(flags & PF_EXITING), 'first_identity': first}
    second = guard.process_identity(pid)
    evidence['second_identity'] = second
    if second is None:
        evidence['state'] = 'absent'
        return evidence
    if second['start_time'] != expected:
        raise RuntimeError('Container root identity was reused during exit observation')
    if fields[0] in ('Z', 'X') and first == second:
        return evidence
    if flags & PF_EXITING:
        # The kernel flag is irreversible: this exact task is in do_exit.
        # cgroup membership may already be removed before exit_mm completes.
        return evidence
    raise RuntimeError('Root is not proven exiting: ' + repr(evidence))


class ExitFinalization(BaseFinalization):
    def __init__(self, guard, evidence, allowed, worker_complete, **kwargs):
        self.kernel = verify_kernel_contract()
        super().__init__(guard, evidence, allowed, worker_complete,
                         root_state=exiting_root, **kwargs)

    def save(self):
        atomic_json(self.evidence, {
            'scope': 'sealed worker + tracked exiting kernel task; final release remains mandatory',
            'kernel_contract': self.kernel,
            'maximum_finalization_seconds': self.guard.CLEANUP_TIMEOUT_S,
            'original_cleanup_timeout_seconds': self.guard.CLEANUP_TIMEOUT_S,
            'timeout_scope': 'two separate bounded phases; live business permission required',
            'docker_inspect_timeout_seconds': self.guard.DOCKER_INSPECT_TIMEOUT_S,
            'shrinks_docker_query_timeout': False, 'observations': self.rows})


@contextmanager
def installed(guard, evidence, allowed, *, worker_complete):
    before = guard.BoundContainer, guard.track_owned
    wrapper = ExitFinalization(guard, evidence, allowed, worker_complete)
    guard.BoundContainer, guard.track_owned = wrapper.bound_class, wrapper.track
    try:
        yield wrapper
    finally:
        guard.BoundContainer, guard.track_owned = before
        wrapper.save()
