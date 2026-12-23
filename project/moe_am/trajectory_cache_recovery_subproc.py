"""Keep the existing CPU-only lease monitor in a different process from audit.

The worker parent and its one verification child share the same 2-CPU/4-GiB
systemd cgroup and I/O limits.  The child rechecks all original scientific
artifacts and reuses immutable existing evidence; no model or GPU work runs.
Unknown/stale/business-busy state still terminates the child, unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from .common import atomic_json, check_lease, now, sha_file
from . import trajectory_expert_cache_live_bench as bench
from . import trajectory_cache_live_recovery_control as control

RECOVERY_SHA256='92550331e20c9b43d4bf2e417bdeccaec0e48f703192c59242aec01368d093c4'
CONTROL_SHA256='cf10ead5c8961d98985e779d39442da6c20dbbad4a8546d78f21cdda4ecf2baf'


def checked_sources():
    source=Path(__file__).with_name('trajectory_cache_live_recovery.py')
    control_source=Path(control.__file__)
    if sha_file(source)!=RECOVERY_SHA256 or sha_file(control_source)!=CONTROL_SHA256:
        raise RuntimeError('Frozen recovery or resource-control source changed')
    return dict(recovery=RECOVERY_SHA256,original_control=CONTROL_SHA256,subprocess_control=sha_file(__file__))


def systemd_command(unit):
    cmd=control.command(unit)
    if cmd[-3:]!=['-m','moe_am.trajectory_cache_live_recovery_control','worker']:
        raise RuntimeError('Original protected unit command changed')
    cmd[-2]='moe_am.trajectory_cache_recovery_subproc'
    return cmd


def _cgroup(pid):
    rows=Path('/proc')/str(pid)/'cgroup'
    matches=[line.split('::',1)[1] for line in rows.read_text().splitlines() if line.startswith('0::')]
    if len(matches)!=1:raise RuntimeError('Cannot identify process cgroup')
    return matches[0]


def _stop_child(child):
    """Only this owned verifier may be stopped; never touch platform processes."""
    if child.poll() is not None:return
    child.terminate()
    try:child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        child.kill();child.wait(timeout=5)


def wait_verified(child, lease_check, *, sleep=time.sleep):
    while True:
        code=child.poll()
        if code is not None:
            if code:raise RuntimeError('Independent CPU verifier exited with code '+str(code))
            return
        try:
            lease_check()
        except BaseException as error:
            try:_stop_child(child)
            except BaseException as cleanup:error.add_note('Owned verifier termination failed: '+repr(cleanup))
            raise
        sleep(.2)


def worker():
    """Run *within* the admitted systemd unit, never alongside model work."""
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    limits=control.actual_limits();bench.budget(2<<20);sources=checked_sources()
    folder=bench.EX/'recovery/subprocess_control';folder.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex
    logfile=folder/(token+'.log');started=time.monotonic()
    with bench.guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=bench.ROOT,execution=bench.EX,poll=1) as monitor:
            configure(monitor,bench.ROOT,bench.MODEL)
            monitor.wait(gpu=False)
            check_lease(str(monitor.path))
            argv=[sys.executable,'-u','-m','moe_am.trajectory_cache_live_recovery','recover',
                  '--lease-path',str(monitor.path)]
            with logfile.open('xb') as log:
                child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT)
                try:
                    owner_cgroup=_cgroup(os.getpid());child_cgroup=_cgroup(child.pid)
                    if child_cgroup!=owner_cgroup:
                        raise RuntimeError('CPU verifier escaped its parent resource cgroup')
                    atomic_json(folder/(token+'.started.json'),dict(phase='verifying',
                        parent_pid=os.getpid(),child_pid=child.pid,cgroup=owner_cgroup,
                        same_cgroup=True,limits=limits,lease=str(monitor.path),
                        sources=sources,at=now()))
                    wait_verified(child,lambda:check_lease(str(monitor.path)))
                except BaseException as error:
                    try:_stop_child(child)
                    except BaseException as cleanup:error.add_note('Owned verifier termination failed: '+repr(cleanup))
                    raise
            after=control.actual_limits()
            if checked_sources()!=sources:raise RuntimeError('Verified source changed during audit')
            receipt=bench.EX/'receipts/measure.json'
            if not receipt.is_file():raise RuntimeError('Verifier completed without a recovery receipt')
            check_lease(str(monitor.path))
            result=dict(passed=True,cpu_only=True,model_or_gpu_compute=False,
                recovered_receipt_sha256=sha_file(receipt),child_log_sha256=sha_file(logfile),
                same_cgroup=True,limits_before=limits,limits_after=after,
                elapsed_seconds=time.monotonic()-started,at=now())
            atomic_json(folder/(token+'.complete.json'),result)
            return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('launch','worker'))
    args=parser.parse_args()
    if args.command=='worker':
        print(json.dumps(worker(),ensure_ascii=False,sort_keys=True));return
    unit='moe-trajectory-recovery-'+uuid.uuid4().hex[:12]
    result=subprocess.run(systemd_command(unit),text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    print(json.dumps(dict(unit=unit,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),ensure_ascii=False))
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
