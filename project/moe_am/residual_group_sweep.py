"""Run the four paired early-residual prediction plans on the native engine."""

import argparse
import fcntl
from pathlib import Path
import shlex
import shutil
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import residual_anchor_bench as previous, residual_group_sweep_replay as replay
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .residual_group_sweep_core import PLANS


ROOT, EXECUTION = replay.ROOT, replay.EXECUTION
ENTRY = 'moe_am.residual_group_sweep'
UNIT = 'moe-residual-group-sweep-live-20261127-v2'
ARMS = tuple(PLANS)
SEQUENCE = tuple(('smoke', method) for method in ARMS) + tuple(
    ('timing0', method) for method in ('6544', '77', '6788', 'single6'))
SOURCES = (*replay.CPU_SOURCES, Path(__file__), Path(__file__).with_name('residual_group_sweep_live.py'),
           Path(__file__).with_name('residual_group_sweep_report.py'))
publish = _derive(previous.publish, (), ROOT=ROOT)
budget = replay.budget


def replay_proof():
    configuration = read_json(ROOT/'replay_config.json')
    folder = ROOT/'replay'
    proof = read_json(folder/'complete.json')
    owner = read_json(ROOT/'replay_owner.json')
    if (configuration != replay.configuration() or proof['binding'] != digest(configuration)
            or not proof['passed'] or proof['cuda_initialized'] or proof['requests'] != 80
            or not proof['same_top6_6544_6788']
            or set(proof['events']) != set(ARMS)
            or len(set(proof['events'].values())) != 1
            or owner['proof_sha256'] != sha_file(folder/'complete.json')
            or not usable(Path(owner['attempt']), False)):
        raise ValueError('The four-plan CPU replay is incomplete')
    checked_outputs(folder, proof['files'])
    return proof


def generate_config():
    prior = read_json(previous.ROOT/'config.json')
    if previous.configuration() != prior:
        raise ValueError('The reference engine, bank, weights or inputs changed')
    proof = replay_proof()
    return dict(prior, sequence=[list(pair) for pair in SEQUENCE], smoke_requests=1,
                timing_requests=8, timing_rounds=1, pending_experts=19,
                plans={name: list(plan.caps) for name, plan in PLANS.items()},
                anchor_sources={name: [plan.source(a) for a in plan.anchors] for name, plan in PLANS.items()},
                replay_from=sha_file(ROOT/'replay/complete.json'), replay_events=proof['events'],
                new_sources={path.name: sha_file(path) for path in SOURCES})


def verify_config(config):
    if {path.name: sha_file(path) for path in SOURCES} != config['new_sources']:
        raise ValueError('The group-sweep source set changed')
    native = Path('/work/moe_infinity') / previous.engine.EXTENSION
    if sha_file(native) != config['native_sha256']:
        raise ValueError('The residual dispatch repair changed')


def launch(entry=ENTRY, unit=UNIT):
    command = previous.command()
    command[1] = '--unit=' + unit
    command[command.index('-m') + 1] = entry
    return command


def control():
    from . import official_infinity_engine_trial as mounts
    from .paper1600_run_control import require_controller_limits
    from .residual_group_sweep_report import report

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        end = ROOT/'complete.json'
        if end.is_file():
            checked_outputs(ROOT, read_json(end)['files'])
            return
        config = generate_config()
        path = ROOT/'config.json'
        if path.is_file() and config != read_json(path):
            raise ValueError('The frozen group comparison changed')
        budget(12 << 20)
        atomic_json(path, config)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            shutil.copyfile(source, snapshot/source.name)
        (ROOT/'REPRODUCE.txt').write_text(
            shlex.join(launch(replay.REPLAY_ENTRY, 'moe-residual-group-sweep-replay-20261127-reproduce'))+'\n'
            + shlex.join(launch())+'\n', encoding='utf-8')
        attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                          ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
        try:
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='residual_group_sweep', policy='lru', round=0, binding=digest(config))
            with patch.object(mounts, 'STAGE', previous.engine.STAGE), mounts.mounts():
                attempt('residual_group_sweep', ROOT/'measurement.json', None, gpu=True, job=job)
            publish('report')
            files = report(ROOT, config)
            budget()
            atomic_json(end, dict(passed=True, files=files, measurement_sha256=sha_file(ROOT/'measurement.json'),
                replay_sha256=config['replay_from'], config_sha256=sha_file(path),
                owner_sha256=sha_file(ROOT/'owners/residual_group_sweep.json')))
            checked_outputs(ROOT, files)
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


def validate_cell(folder, config, phase, arm):
    count = config['smoke_requests'] if phase == 'smoke' else config['timing_requests']
    binding = digest(config)
    if read_json(folder/'complete.json') != dict(passed=True, rows=count, binding=binding):
        raise ValueError('Unsealed live request stream')
    rows = [read_json(folder/f'{i:03d}.json') for i in range(count)]
    setup = read_json(folder/'setup.json')
    if setup['initial_residency']['resident_bytes'] or rows[0]['before_resident_bytes']:
        raise ValueError('Shared expert budget requires each stream to start empty')
    plan = PLANS[arm]
    for i, row in enumerate(rows):
        steps = row['decode_steps']
        if ((row['id'], row['index'], row['arm'], row['phase'], row['binding']) !=
                (config['full_ids'][i], i, arm, phase, binding)
                or not 0 < steps <= (8 if phase == 'smoke' else 64)
                or row['anchor_queries'] != steps * len(plan.anchors)
                or row['input_d2h_bytes'] != steps * (54 + len(plan.inputs)) * 4096
                or (i and rows[i-1]['after_resident_bytes'] != row['before_resident_bytes'])):
            raise ValueError(f'Stream geometry or request identity differs at {phase}/{arm}/{i}')
        if phase == 'smoke':
            sizes = [plan.width(l) for l in range(2, 27)] * steps
            coordinates = [(t, l) for t in range(steps) for l in range(2, 27)]
            if (row['bf16_residual_checks'] != row['anchor_queries']
                    or [tuple(v[:2]) for v in row['forecasts']] != coordinates
                    or [tuple(v[:2]) for v in row['offers']] != coordinates
                    or any(len(ids) != 6 or len(set(ids)) != 6 for _, _, ids in row['forecasts'])
                    or [len(ids) for _, _, ids in row['offers']] != sizes
                    or any(offer[:6] != forecast[:len(offer)]
                           for (_, _, offer), (_, _, forecast) in zip(row['offers'], row['forecasts'], strict=True))):
                raise ValueError('Live forecast lost coverage, ordering or raw residual identity')
    if not sum(row['decode_prefetch_copies'] for row in rows):
        raise ValueError('No completed speculative copies on the live stream')
    return rows


def validate_smokes(config):
    short = {m: validate_cell(ROOT/'smoke'/m, config, 'smoke', m)[0] for m in ARMS}
    base = short['6544']
    return {m: dict(steps=row['decode_steps'], residual_checks=row['bf16_residual_checks'],
        generation_matches=(base['generated_ids'], base['stop_reason']) == (row['generated_ids'], row['stop_reason']),
        native_route_differences=sum(a != b for a,b in zip(base['native_ids'], row['native_ids'])),
        original_top6_forecast_matches=sum(a == b for a,b in zip(base['forecasts'], row['forecasts'])))
        for m, row in short.items()}


worker = _derive(previous.worker, (
    ("count = 2 if phase == 'smoke' else config['timing_requests']",
     "count = config['smoke_requests'] if phase == 'smoke' else config['timing_requests']"),
    ("('smoke', 'early')", "('smoke', ARMS[-1])"),
    ("len(SEQUENCE[4:]) * config['timing_requests']",
     "len(ARMS) * config['timing_requests']"),
), ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, verify_config=verify_config, SEQUENCE=SEQUENCE, ARMS=ARMS,
   validate_cell=validate_cell, validate_smokes=validate_smokes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'stream', 'status'))
    parser.add_argument('--job', type=Path)
    parser.add_argument('--phase', choices=('smoke', 'timing0'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--lease', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'stream':
        from .residual_group_sweep_live import stream

        stream(args, ROOT, budget)
    else:
        for name in ('status.json', 'replay_progress.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
