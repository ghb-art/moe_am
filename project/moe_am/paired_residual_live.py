"""One fresh paired WildChat stream with 64-direction residual prefetch and demand LRU."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import shlex
import shutil

from . import idle_twoahead as previous, paired_residual_speed as replay
from .common import atomic_json, digest, now, read_json, sha_file

ROOT = previous.ROOT.with_name('deepseek_wildchat_lru24g_paired_residual_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
PROJECT = previous.PROJECT
baseline = previous.baseline
PREDICTOR = 'residual64_projected'
UNIT = 'moe-wildchat-residual-live-20261126-v1'
ARMS = ('A', 'B')
CELLS = tuple((stage, arm, 0) for stage in ('smoke', 'timing') for arm in ARMS)
NATIVE = ('id', 'category', 'decode_steps', 'generated_sha256', 'native_expert_sha256', 'stop_reason')
SOURCE_NAMES = ('paired_residual_live.py', 'paired_residual_live_runtime.py', 'paired_residual_live_report.py')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def budget(extra=0):
    values = previous.disk_budget(extra, root=ROOT, execution=EXECUTION)
    if values['new_bytes'] + extra > 64 << 20:
        raise RuntimeError('The live residual comparison reached its 64 MiB artifact budget')
    return values


def publish(phase, **fields):
    values = dict(phase=phase, updated=now(), **fields)
    atomic_json(ROOT/'status.json', values)
    print(json.dumps(values, ensure_ascii=False), flush=True)


def cell(stage, arm, round_no):
    return ROOT/'runs'/stage/'lru'/arm/f'r{round_no}'


def label(stage, arm):
    return f'residual_{stage}_{arm.lower()}'


def schedule():
    return CELLS


def configuration():
    historic = previous.configuration()
    sealed = read_json(replay.ROOT/'complete.json')
    artifact = read_json(replay.ROOT/'worker_complete.json')
    quality = read_json(replay.ROOT/'summary.json')
    cfg_path = replay.ROOT/'config.json'
    old = read_json(cfg_path)
    require(sealed['passed'] and artifact['passed']
            and sealed['worker_sha256'] == sha_file(replay.ROOT/'worker_complete.json')
            and artifact['config_sha256'] == sha_file(cfg_path)
            and (old['coarse'], old['fine'], old['attention_weight']) == (384, 64, .4),
            'Sealed 64-direction CPU evidence changed')
    baseline.checked_outputs(replay.ROOT, artifact['files'])
    build = quality['evidence']['build']
    native_path = replay.EXECUTION/'build'/build['source_sha256'][:12]/build['binary']
    require(build['binary_sha256'] == sha_file(native_path) and build['torch'] == '2.11.0+cu130',
            'The pinned CPU extension is unavailable')
    for name, stamp in old['sources'].items():
        require(sha_file(name) == stamp, f'Sealed prediction source differs at {name}')
    sources = dict(historic['sources'])
    extra = tuple(Path(name) for name in old['sources']) + tuple(Path(__file__).with_name(n) for n in SOURCE_NAMES)
    extra += (Path(__file__).with_name('paired_residual_replay.py'), Path(__file__).with_name('history_evaluation.py'))
    sources.update({str(path.relative_to(PROJECT)): sha_file(path) for path in extra})
    return dict(historic, sources=sources, rounds=1, arms=dict(A='demand_lru', B=PREDICTOR),
                schedule=[list(cell) for cell in CELLS], predictor=PREDICTOR,
                model_revision=old['model_revision'], lead=1, prefetch_top_k=6,
                calibration_path=str(replay.ROOT/'calibration.json'),
                calibration_sha256=artifact['files']['calibration.json'],
                replay_receipt_sha256=sha_file(replay.ROOT/'complete.json'),
                extension=dict(path=str(native_path), sha256=build['binary_sha256'], torch=build['torch']))


def accepted_rows(stage, arm, cfg):
    from .speculating_experts import usable

    folder = cell(stage, arm, 0)
    path = folder/'complete.json'
    marker = read_json(path)
    owner_path = ROOT/'owners'/f'{label(stage, arm)}.json'
    owner = read_json(owner_path)
    attempt = Path(owner['attempt'])
    size = 2 if stage == 'smoke' else 80
    require(owner['gpu'] is True and Path(owner['proof']) == path and owner['sha256'] == sha_file(path)
            and owner['terminal_sha256'] == sha_file(attempt/'terminal.json')
            and owner['release_sha256'] == sha_file(attempt/'release.json') and usable(attempt, True),
            'Owner terminal and GPU release could not be proved')
    require(marker['passed'] is True and marker['stage'] == stage and marker['arm'] == arm
            and marker['policy'] == 'lru' and marker['round'] == 0 and marker['rows'] == size
            and marker['binding'] == digest(cfg) and marker['order_sha256'] == cfg['order_sha256']
            and marker['setup_sha256'] == sha_file(marker['setup_path']), 'Worker receipt differs')
    baseline.checked_outputs(folder, marker['files'])
    with (folder/'requests.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require([int(row['index']) for row in rows] == list(range(size))
            and len({row['id'] for row in rows}) == size, 'Incomplete request order')
    for row in rows:
        steps = int(row['decode_steps'])
        forecasts = steps*25 if arm == 'B' else 0
        require(0 <= steps <= 64 and int(row['predictions']) == forecasts
                and int(row['quality_events']) == (max(steps-1, 0)*25 if arm == 'B' else 0)
                and float(row['device_sample_peak']) <= cfg['sample_bytes'], 'Wrong native event coverage or GPU sample')
        if arm == 'A':
            require(int(row['decode_prefetch_copies']) == 0 and not row['prediction_sha256'],
                    'Demand control issued speculative work')
        if stage == 'smoke':
            require(steps == 8 and int(row['prediction_smoke_count']) == forecasts, 'Live smoke replay mismatch')
    return marker, rows


def verify_pair(stage, cfg):
    groups = {arm: accepted_rows(stage, arm, cfg) for arm in ARMS}
    a, b = (groups[arm][1] for arm in ARMS)
    require([tuple(row[field] for field in NATIVE) for row in a] ==
            [tuple(row[field] for field in NATIVE) for row in b], 'Native routes, IDs or stopping changed')
    for row in a + b:
        demand = int(row['decode_demand_copies'])
        prefetch = int(row['decode_prefetch_copies'])
        require(int(row['decode_transfer_bytes']) == (demand + prefetch)*17_301_504,
                'Physical expert-copy accounting differs')
    return groups


def launch_command():
    args = ['systemd-run', f'--unit={UNIT}', f'--working-directory={PROJECT}',
            '-p', 'CPUQuota=200%', '-p', 'MemoryMax=4G', '-p', 'Nice=15', '-p', 'IOAccounting=yes']
    for device in ('/dev/disk/by-label/MOE_SYSTEM', '/dev/disk/by-label/MOE_DATA'):
        args.extend(('-p', f'IOReadBandwidthMax={device} 134217728', '-p', f'IOWriteBandwidthMax={device} 33554432'))
    return [*args, '/usr/bin/python3', '-B', '-m', 'moe_am.paired_residual_live', 'run']


def run():
    from paper80_v2.resident import _derive
    from .paper1600_run_control import require_controller_limits
    from .paired_residual_live_report import write_report

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    (EXECUTION/'source').mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        cfg = configuration()
        path = ROOT/'config.json'
        require(not path.exists() or read_json(path) == cfg, 'Previously frozen configuration changed')
        budget(16 << 20)
        atomic_json(path, cfg)
        for name in SOURCE_NAMES:
            shutil.copyfile(Path(__file__).with_name(name), EXECUTION/'source'/name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch_command())+'\n', encoding='utf-8')
        attempt = _derive(baseline.stage_attempt,
            (("'moe_am.cache_followup_live'", "'moe_am.paired_residual_live'"),),
            ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
        try:
            for stage, arm, round_no in CELLS:
                if stage == 'timing' and arm == 'A':
                    smoke = verify_pair('smoke', cfg)
                    atomic_json(ROOT/'smoke_verified.json', dict(passed=True, both_arms=True,
                        requests_per_arm=2, native_decode_per_arm=16, same_replay_predictions=400,
                        live_anchors_bitwise_checked=400,
                        receipts={key: sha_file(cell('smoke', key, 0)/'complete.json') for key in smoke}))
                out = cell(stage, arm, round_no)
                publish(stage, arm=arm, request_progress=str(out/'progress.json'))
                job = dict(stage=stage, arm=arm, policy='lru', round=round_no, binding=digest(cfg),
                           output=str(out), config_sha256=sha_file(path))
                attempt(label(stage, arm), out/'complete.json', None, gpu=True, job=job)
            publish('report')
            paired = verify_pair('timing', cfg)
            report = write_report(ROOT, paired, cfg)
            atomic_json(ROOT/'complete.json', dict(passed=True, requests=80, arms=2,
                config_sha256=sha_file(path), smoke_sha256=sha_file(ROOT/'smoke_verified.json'),
                report_sha256=sha_file(report), timing_owners={key: sha_file(ROOT/'owners'/f'{label("timing",key)}.json')
                                                               for key in ARMS}))
            publish('complete', report=str(report.parent/'summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        from .paired_residual_live_runtime import worker
        if args.job is None:
            parser.error('worker requires --job')
        worker(args.job)
    else:
        status = ROOT/'status.json'
        if not status.exists():
            print('not started')
            return
        values = read_json(status)
        progress = Path(values['request_progress']) if 'request_progress' in values else None
        if progress is not None and progress.exists():
            values['progress'] = read_json(progress)
        print(json.dumps(values, ensure_ascii=False))


if __name__ == '__main__':
    main()
