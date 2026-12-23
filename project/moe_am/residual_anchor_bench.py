"""Guarded comparison of two true-residual handoffs and the existing 6544."""

import argparse
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import sys
from time import monotonic
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import infinity6544 as original, residual_anchor_native as engine
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, check_lease, digest, now, read_json, sha_file


ROOT = original.ROOT.with_name('deepseek_residual_anchor_v3')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
REPLAY_SOURCE = ROOT.with_name('deepseek_residual_anchor_v2')
ENTRY = 'moe_am.residual_anchor_bench'
UNIT = 'moe-residual-anchor-20261127-v3'
ARMS = ('lru', 'prefetch6544', 'direct', 'early')
SEQUENCE = tuple(('smoke', arm) for arm in ARMS) + tuple(
    ('timing0', arm) for arm in ('prefetch6544', 'early', 'lru', 'direct'))
SOURCES = tuple(Path(__file__).with_name(name) for name in (
    'residual_anchor_core.py', 'residual_anchor_capture.py',
    'residual_anchor_replay.py', 'residual_anchor_bench.py', 'residual_anchor_report.py',
    'residual_anchor_native.py',
))


def budget(extra=0):
    from .paper_wildchat_supervisor import budget as check

    result = check(extra, root=ROOT, execution=EXECUTION)
    if result['new_bytes'] + extra > 64 << 20:
        raise RuntimeError('The residual anchor trial reached 64 MiB')
    return result


def publish(phase, **fields):
    value = dict(phase=phase, at=now(), **fields)
    atomic_json(ROOT/'status.json', value)
    print(value, flush=True)


def configuration():
    from .history_bank_capacity import cohorts
    from .paper1600_run_control import MODEL_PATH

    previous = original.configuration()
    path = original.ROOT/'config.json'
    if previous != read_json(path):
        raise ValueError('The existing engine, bank or request order changed')
    build = engine.verify()
    if build['old_sha256'] != previous['native_sha256']:
        raise ValueError('A different native engine was repaired')
    return dict(previous, sequence=[list(pair) for pair in SEQUENCE],
                previous_config_sha256=sha_file(path), timing_requests=8, timing_rounds=1,
                development_ids=[row['id'] for row in cohorts()['development']],
                model_receipt_sha256=sha_file(Path(MODEL_PATH)/'.moe_am_verified.json'),
                anchor_sources=dict(current=[1,5,9,13,17,21,25], early=[1,4,8,12,16,20,24]),
                native_sha256=build['native_sha256'], native_repair=build,
                replay_receipt_sha256=sha_file(REPLAY_SOURCE/'replay/complete.json'),
                new_sources={path.name: sha_file(path) for path in SOURCES})


def command():
    return [f'--unit={UNIT}' if s.startswith('--unit=') else ENTRY if s == original.ENTRY else s
            for s in original.command()]


def verify_config(config):
    for name, key in (('new_sources', SOURCES), ('source_sha256', (original.SOURCE/n for n in original.SOURCES))):
        if {path.name: sha_file(path) for path in key} != config[name]:
            raise ValueError(f'Changed experiment source set {name}')


def run_replay(config):
    previous = read_json(REPLAY_SOURCE/'config.json')
    data = read_json(REPLAY_SOURCE/'replay/complete.json')
    binding = read_json(REPLAY_SOURCE/'owners/replay.json')
    inputs = ('predictor', 'development_ids', 'model_receipt_sha256', 'anchor_sources', 'source_sha256')
    if (any(previous[k] != config[k] for k in inputs)
            or any(previous['new_sources'][name] != config['new_sources'][name]
                   for name in ('residual_anchor_core.py', 'residual_anchor_replay.py'))
            or not data['passed'] or data['cuda_initialized'] or data['binding'] != digest(previous)
            or data['request_count'] != 80 or data['identical_direct_events'] != data['early_events']
            or binding['proof_sha256'] != config['replay_receipt_sha256']
            or binding['proof_sha256'] != sha_file(REPLAY_SOURCE/'replay/complete.json')
            or not usable(Path(binding['attempt']), False)):
        raise ValueError('CPU handoff equivalence is incomplete')
    folder = ROOT/'replay'
    folder.mkdir(exist_ok=True)
    checked_outputs(REPLAY_SOURCE/'replay', data['files'])
    for name in data['files']:
        shutil.copyfile(REPLAY_SOURCE/'replay'/name, folder/name)
    shutil.copyfile(REPLAY_SOURCE/'replay/complete.json', folder/'complete.json')
    checked_outputs(folder, data['files'])
    atomic_json(folder/'source.json', dict(root=str(REPLAY_SOURCE), worker=binding,
        explanation='The repaired GPU dispatch ownership is outside the frozen CPU replay.'))


def control():
    from .official_infinity_engine_trial import mounts
    from . import official_infinity_engine_trial as upstream
    from .paper1600_run_control import require_controller_limits
    from .residual_anchor_report import report

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        end = ROOT/'complete.json'
        if end.is_file():
            checked_outputs(ROOT, read_json(end)['files'])
            return
        config = configuration()
        cfg_path = ROOT/'config.json'
        if cfg_path.is_file() and read_json(cfg_path) != config:
            raise ValueError('The saved trial has a different configuration')
        budget(16 << 20)
        atomic_json(cfg_path, config)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for path in SOURCES:
            shutil.copyfile(path, snapshot/path.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(command()) + '\n', encoding='utf-8')
        attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                          ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
        try:
            publish('replay')
            run_replay(config)
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='residual_anchor', policy='lru', round=0, binding=digest(config))
            with patch.object(upstream, 'STAGE', engine.STAGE), mounts():
                attempt('residual_anchor', ROOT/'measurement.json', None, gpu=True, job=job)
            publish('report')
            files = report(ROOT, config)
            atomic_json(end, dict(passed=True, files=files, config_sha256=sha_file(cfg_path),
              measurement_sha256=sha_file(ROOT/'measurement.json'),
              release_owner_sha256=sha_file(ROOT/'owners/residual_anchor.json')))
            checked_outputs(ROOT, files)
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


def validate_cell(folder, config, phase, arm):
    count = 2 if phase == 'smoke' else config['timing_requests']
    proof = read_json(folder/'complete.json')
    if proof != dict(passed=True, rows=count, binding=digest(config)):
        raise ValueError('Unsealed request stream')
    rows = [read_json(folder/f'{i:03d}.json') for i in range(count)]
    setup = read_json(folder/'setup.json')
    if setup['initial_residency']['resident_bytes'] or rows[0]['before_resident_bytes']:
        raise ValueError('Native LRU must start empty')
    for i, row in enumerate(rows):
        steps = row['decode_steps']
        if ((row['id'], row['index'], row['arm'], row['phase'], row['binding']) !=
                (config['full_ids'][i], i, arm, phase, digest(config))
                or row['decode_demand_copies'] + row['decode_prefetch_copies'] <= 0
                or not 0 < steps <= (8 if phase == 'smoke' else 64)
                or (i and rows[i-1]['after_resident_bytes'] != row['before_resident_bytes'])):
            raise ValueError(f'Wrong request identity, expert cache or decode count at {phase}/{arm}/{i}')
        if arm == 'lru':
            if row['decode_prefetch_copies']:
                raise ValueError('Demand-only LRU submitted prefetch')
        elif (row['anchor_queries'] != 7 * steps or row['input_d2h_bytes'] <
              steps * (54 if arm == 'prefetch6544' else 61) * 4096):
            raise ValueError('Missing real residual or branch traffic')
    if arm != 'lru' and not sum(r['decode_prefetch_copies'] for r in rows):
        raise ValueError('No completed speculative expert transfers')
    return rows


def validate_smokes(config):
    controls = {arm: validate_cell(ROOT/'smoke'/arm, config, 'smoke', arm) for arm in ARMS}
    for base, current, direct, early in zip(*(controls[arm] for arm in ARMS), strict=True):
        fields = ('generated_ids', 'stop_reason', 'native_ids')
        if any(base[key] != row[key] for row in (current, direct, early) for key in fields):
            raise ValueError('Short native routes or generation differ')
        if (current['forecasts'] != direct['forecasts'] or
                any(row['bf16_residual_checks'] != 7 * row['decode_steps'] for row in (direct, early))):
            raise ValueError('Real-GPU BF16 handoff or current-anchor predictions differ')
    return dict(requests=2, identical_native=True, identical_direct_forecasts=True,
                direct_residuals=sum(r['bf16_residual_checks'] for r in controls['direct']),
                early_residuals=sum(r['bf16_residual_checks'] for r in controls['early']))


def worker(job_path):
    import pynvml

    config_path = ROOT/'config.json'
    job, config = read_json(job_path), read_json(config_path)
    if digest(config) != job['binding']:
        raise ValueError('Wrong guarded experiment binding')
    verify_config(config)
    lease, nonce = job['lease_path'], job['attempt_nonce']
    env = dict(os.environ, PYTHONPATH=':'.join(['/opt/moe/project', '/work', '/work/stage',
        f'/work/{original.STORE_REL}', '/opt/moe/data/runtime_deps']),
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['LD_LIBRARY_PATH'] = ':'.join(['/usr/local/lib/python3.12/site-packages/torch/lib',
        '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib', env.get('LD_LIBRARY_PATH', '')])
    folder = ROOT/'attempts'/nonce
    folder.mkdir(parents=True)
    pynvml.nvmlInit()
    device = pynvml.nvmlDeviceGetHandleByIndex(0)
    peak = 0

    def sample():
        nonlocal peak
        peak = max(peak, int(pynvml.nvmlDeviceGetMemoryInfo(device).used))
        if peak > config['gpu_sample_bytes']:
            raise RuntimeError(f'GPU sample {peak} exceeds the 24 GB experiment budget')

    start = monotonic()
    try:
        store = Path('/dev/shm/official-store')
        original.child([sys.executable, '-B', '-m', 'moe_store.cli', 'convert', '/work/model-overlay',
                        str(store), '--partition-size', str(1 << 30)], folder/'store.log', lease, env, sample)
        parts = list(store.glob('store_data_*'))
        if len(parts) != 30 or sum(p.stat().st_size for p in parts) != 31_413_051_392:
            raise ValueError('Incorrect offload store geometry')
        atomic_json(folder/'store.json', dict(seconds=monotonic()-start, sample_peak_bytes=peak))
        files = {}
        for phase, arm in SEQUENCE:
            check_lease(lease)
            path = ROOT/phase/arm
            if not path.is_dir():
                out = folder/f'{phase}_{arm}'
                count = 2 if phase == 'smoke' else config['timing_requests']
                last = -1
                peak = 0

                def progress():
                    nonlocal last
                    done = len(list(out.glob('???.json')))
                    if done != last:
                        atomic_json(ROOT/'progress.json', dict(phase=phase, arm=arm, completed=done,
                            total=count, sample_peak_bytes=peak, at=now()))
                        last = done

                original.child([sys.executable, '-B', '-m', ENTRY, 'stream', '--phase', phase,
                    '--arm', arm, '--lease', str(lease), '--output', str(out)],
                    folder/f'{phase}_{arm}.log', lease, env, sample, progress)
                validate_cell(out, config, phase, arm)
                atomic_json(out/'sample.json', dict(peak_device_bytes=peak))
                path.parent.mkdir(exist_ok=True)
                out.rename(path)
            validate_cell(path, config, phase, arm)
            files.update({str(p.relative_to(ROOT)): sha_file(p) for p in path.glob('*.json')})
            if (phase, arm) == ('smoke', 'early'):
                atomic_json(ROOT/'smoke_checks.json', validate_smokes(config))
                files['smoke_checks.json'] = sha_file(ROOT/'smoke_checks.json')
        measure = {k: job[k] for k in ('stage', 'arm', 'policy', 'round', 'binding')}
        measured = len(SEQUENCE[4:]) * config['timing_requests']
        atomic_json(ROOT/'measurement.json', dict(**measure, passed=True, files=files,
            seconds=monotonic()-start, smoke=validate_smokes(config), measured=measured))
        atomic_json(job['completion_hint'], dict(nonce=nonce, identity=job['identity'],
                    stage=job['hint_stage'], resources_closed=True, completed=measured, at=now()))
    finally:
        pynvml.nvmlShutdown()


def stream(args):
    from contextlib import ExitStack
    from functools import partial

    from . import infinity6544_capture, infinity6544_predictor, infinity6544_stream, infinity6544_transport
    from .residual_anchor_capture import Buffers, DiagnosticTransport, make_capture
    from .residual_anchor_core import load_predictor

    args.config = ROOT/'config.json'
    one = _derive(infinity6544_stream.one_request, (
        ('            intercept = Capture(model, observer, pool, predictor, row, transport, guard, smoke)',
         '            if smoke:\n'
         '                transport.bind_topology(engine.get_topology(model))\n'
         '            intercept = Capture(model, observer, pool, predictor, row, transport, guard, smoke)'),
        ("            result['forecasts'] = intercept.request.forecasts",
         "            result['forecasts'] = intercept.request.forecasts\n"
         "            result['prefetch_diagnostic'] = transport.measurements(native_ids)"),
    ))
    run = _derive(infinity6544_stream.run, (
        ('    limit, maximum = modes(args.phase)',
         "    limit, maximum = (2, 9) if args.phase == 'smoke' else (cfg['timing_requests'], 65)"),
        ("        if args.arm == 'prefetch6544':", "        if args.arm != 'lru':"),
        ('pinned_prediction_bytes=0 if pool is None else pool.values.nbytes',
         "pinned_prediction_bytes=(0 if pool is None else pool.values.nbytes + "
         "getattr(getattr(pool, 'anchors', None), 'nbytes', 0) + "
         "getattr(pool.residuals, 'nbytes', 0))"),
    ), one_request=one)
    with ExitStack() as scopes:
        scopes.enter_context(patch.object(original, 'budget', budget))
        if args.arm in ('direct', 'early'):
            earlier = args.arm == 'early'
            scopes.enter_context(patch.multiple(infinity6544_capture, Buffers=Buffers, Capture=make_capture(earlier)))
            scopes.enter_context(patch.object(infinity6544_predictor, 'load_predictor',
                                             partial(load_predictor, earlier=earlier)))
        if args.phase == 'smoke':
            scopes.enter_context(patch.object(infinity6544_transport, 'Transport', DiagnosticTransport))
        run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'status', 'worker', 'replay', 'stream'))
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
        stream(args)
    elif args.action == 'replay':
        from .residual_anchor_replay import run

        config = read_json(ROOT/'config.json')
        verify_config(config)
        run(ROOT, config, budget, lambda: check_lease(args.lease))
    else:
        for name in ('status.json', 'replay_progress.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())


if __name__ == '__main__':
    main()
