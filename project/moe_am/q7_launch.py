"""Guarded, single-GPU controller for the independent Q7 admission trial."""
from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import time

from . import retrace_span_bench as sb
from .common import atomic_json, digest, now, read_json
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.q7_launch'
UNIT = 'moe-retrace-q7-admission-20261220-v1'
ROOT = sb.ROOT.with_name('deepseek_retrace_q7_admission_v1')
EXECUTION = sb.EXECUTION.with_name(ROOT.name)
PHASES = (('calibration', 'off'), ('eval', 'A'), ('eval', 'B'))

# Reuse the production B controller, including the lower-case Docker label
# repair. Each stage obtains a fresh lease, waits for 60 s idle, rechecks under
# the shared GPU owner lock and verifies release. A revoked partial flow has no
# measurement receipt. Its next attempt starts with a fresh cache and history.
progress = rebind(sb.prior.progress, ROOT=ROOT)
accepted = rebind(sb.prior.accepted, ROOT=ROOT)
budget = rebind(sb.hp.budget, ROOT=ROOT, EXECUTION=EXECUTION)
cpu = rebind(sb.prior.queue.stage_attempt, ROOT=ROOT, EXECUTION=EXECUTION,
             budget=budget, publish=progress)
_stage = rebind(sb.full.stage, ROOT=ROOT, EXECUTION=EXECUTION,
                ENTRY=ENTRY, budget=budget, progress=progress)
_launch = rebind(sb.prior.launch, ENTRY=ENTRY, UNIT=UNIT)


def launch():
    command = _launch()
    # Retain evidence in the trial directory and journal. A failed transient
    # controller should not reserve the unit name on a subsequent clean launch.
    return [command[0], '--collect', *command[1:]]


def run_arm(phase, arm, cfg):
    if (phase, arm) not in PHASES:
        raise ValueError('Unknown Q7 phase or arm')
    if (cfg['requests'] != 80 or cfg['gpu_sample_bytes'] != 13_000_000_000
            or cfg['expert_slots'] != 428 or cfg['top_k'] != 6
            or cfg['prefill_arm'] != 'B' or cfg['caps'] != [6]*26):
        raise ValueError('Q7 requires the fixed 80-request, 13 GB, 428-slot, B + Top-6 configuration')
    if digest(cfg) != digest(read_json(ROOT / phase / arm / 'config.json')):
        raise ValueError('Configuration on disk differs from requested Q7 arm')
    result = accepted(phase, arm)
    if result is None:
        budget(24 << 20)
        _stage(phase, arm, cfg)
        result = accepted(phase, arm)
    if result is None:
        raise RuntimeError(f'{phase}/{arm} missing a released measurement')
    return result


def run():
    limits = sb.prior.queue.require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / 'complete.json').is_file():
            seal = read_json(ROOT / 'complete.json')
            if not seal['passed']:
                raise RuntimeError('The existing Q7 receipt is not marked complete')
            sb.prior.queue.checked_outputs(ROOT, seal['files'])
            return
        if (EXECUTION / 'gpu_inflight_or_unknown.json').exists():
            raise RuntimeError('GPU ownership not verified on the previous attempt')
        try:
            usage = budget(24 << 20)
            command = shlex.join(launch()) + '\n'
            if not (ROOT / 'REPRODUCE.txt').exists():
                (ROOT / 'REPRODUCE.txt').write_text(command, encoding='utf-8')
            if not (ROOT / 'controller.json').exists():
                atomic_json(ROOT / 'controller.json', dict(
                    at=now(), unit=UNIT, command=launch(), controller_limits=limits,
                    storage=usage, policy='site_gpu_service_only_v1', idle_seconds=60,
                    guarded_gpu='moe_am.gamma_async_guard.run_gpu_container',
                    execution=str(EXECUTION)))
            from . import q7_admission
            q7_admission.run()
        except Exception as exc:
            progress('failed', reason=repr(exc))
            raise


def status():
    value = dict(unit=sb.prior.service_state(UNIT), root=str(ROOT), arms={})
    for phase, arm in PHASES:
        folder = ROOT / phase / arm
        receipt = folder / 'measurement.json'
        owner = ROOT / 'owners' / f'prefill-{phase}-{arm}.json'
        value['arms'][f'{phase}/{arm}'] = dict(
            configured=(folder / 'config.json').is_file(),
            committed=read_json(receipt)['requests'] if receipt.is_file() and owner.is_file() else 0)
    for file in ('status', 'complete'):
        p = ROOT / f'{file}.json'
        if p.is_file():
            data = read_json(p)
            value[file] = data if file == 'status' else {k:data[k] for k in ('passed','at') if k in data}
    lease = EXECUTION / 'guard/latest_lease.json'
    if lease.is_file():
        state = read_json(lease)
        value['last_observation'] = dict(
            expired=state.get('expires_at',0) < time.time(),
            **{k:state[k] for k in ('idle','idle_seconds','error','gpu_service_blockers') if k in state})
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch','status','report','run','build','worker','engine'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'status':
        status()
    elif args.action == 'run':
        run()
    else:
        from . import q7_admission
        if args.action in ('worker', 'engine'):
            if not args.job or args.job.resolve().parent != EXECUTION / 'jobs':
                parser.error('Expected a Q7 job in the guarded execution directory')
            job = read_json(args.job)
            if (job['phase'], job['arm']) not in PHASES:
                parser.error('Unrecognized Q7 attempt')
            q7_admission.execute(args.action, args.job)
        elif args.action == 'report':
            q7_admission.report()
        else:
            q7_admission.build()


if __name__ == '__main__':
    main()
