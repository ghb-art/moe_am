"""One same-engine comparison of MoE-Infinity demand LRU and 6544 prefetch."""
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
from time import monotonic, sleep
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, load_requests, now, read_json, sha_file
from .infinity6544_native_build import BUILD, EXTENSION, STAGE
from .official_infinity_worker import PAPER, INPUT_SHA, PAYLOAD, SLOTS

ROOT = Path('/opt/moe/data/results/deepseek_infinity_6544_v1')
EXECUTION = BUILD.parent
NATIVE = ROOT.parent/'deepseek_official_infinity_lru80_v1'
PREDICTOR = ROOT.parent/'deepseek_wildchat_lru24g_paired_residual_6544_v2'
STORE_REL = 'store-source/moe-store-b39cffc69e92132b52831398af4f3dc76e2a5640'
SEQUENCE = (('smoke', 'lru'), ('smoke', 'prefetch6544'),
            ('formal', 'prefetch6544'), ('formal', 'lru'))
SOURCE = Path(__file__).resolve().parent
ENTRY = 'moe_am.infinity6544'
GPU_LIMIT = 24_000_000_000
SOURCES = ('infinity6544.py', 'infinity6544_capture.py', 'infinity6544_predictor.py',
           'infinity6544_transport.py', 'infinity6544_stream.py', 'infinity6544_native_build.py',
           'infinity6544_scheduled.inc', 'infinity6544_report.py')


def budget(additional=0):
    from .paper_wildchat_supervisor import budget as existing_budget

    result = existing_budget(additional, root=ROOT, execution=EXECUTION)
    if result['new_bytes'] + additional > 64 << 20:
        raise RuntimeError('The new experiment reached 64 MiB of result and execution files')
    return result


def publish(phase, **fields):
    data = dict(phase=phase, at=now(), **fields)
    atomic_json(ROOT/'status.json', data)
    print(data, flush=True)


def configuration():
    origin_path = PREDICTOR/'config.json'
    previous = read_json(origin_path)
    old_done = read_json(PREDICTOR/'complete.json')
    prior_origin = NATIVE/'official_engine_standalone/config.json'
    upstream = read_json(prior_origin)
    build = read_json(BUILD/'build.json')
    inputs = PAPER/'inputs/repeat80.jsonl'
    if (not old_done['passed'] or old_done['config_sha256'] != sha_file(origin_path)
            or previous['input_sha256'] != INPUT_SHA or sha_file(inputs) != INPUT_SHA
            or [p['id'] for p in load_requests(inputs)] != previous['full_ids']
            or not build['passed'] or build['sha256'] != sha_file(STAGE/'moe_infinity'/EXTENSION)
            or build['original_sha256'] != upstream['store_extension']
            or upstream['overlay_manifest'] != sha_file(STAGE/'model-overlay-sources.json')):
        raise ValueError('Upstream engine, predictions or request stream changed')
    return dict(
        full_ids=previous['full_ids'], input_sha256=INPUT_SHA, engine_commit=upstream['commit'],
        overlay_sha256=upstream['overlay_manifest'], original_engine_sha256=build['original_sha256'],
        native_sha256=build['sha256'], native_patch_sha256=build['patch_sha256'],
        model_revision=previous['model_revision'], expert_quota_bytes=SLOTS * PAYLOAD,
        gpu_sample_bytes=GPU_LIMIT, torch_allocator_bytes=22_000_000_000,
        caps=previous['prediction_caps'], anchors=previous['anchors'],
        predictor={key: previous[key] for key in ('coarse', 'fine', 'extension', 'attention_percent',
                 'calibration_path', 'calibration_sha256', 'history_binding')},
        comparison='one warm stream per arm, cold at first request', sequence=[list(s) for s in SEQUENCE],
        source_sha256={name: sha_file(SOURCE/name) for name in SOURCES},
        from_predictor=sha_file(origin_path), from_engine=sha_file(prior_origin), seed=17)


def command():
    # Freeze the controller template here so launch planning needs no prior results.
    previous = "systemd-run --unit=moe-infinity-lru80-standalone --working-directory=/opt/moe/project -p CPUQuota=200% -p MemoryMax=4G -p Nice=15 -p IOAccounting=yes -p 'IOReadBandwidthMax=/dev/disk/by-label/MOE_SYSTEM 134217728' -p 'IOWriteBandwidthMax=/dev/disk/by-label/MOE_SYSTEM 33554432' -p 'IOReadBandwidthMax=/dev/disk/by-label/MOE_DATA 134217728' -p 'IOWriteBandwidthMax=/dev/disk/by-label/MOE_DATA 33554432' /usr/bin/python3 -B -m moe_am.official_infinity_engine_trial run --small-store --standalone"
    args = shlex.split(previous)
    args[1] = '--unit=moe-infinity-6544-v4'
    args[args.index('-m') + 1:] = [ENTRY, 'run']
    return args


def control():
    from paper80_v2.resident import _derive
    from .cache_followup_queue import stage_attempt, checked_outputs
    from .paper1600_run_control import require_controller_limits
    from . import official_infinity_engine_trial as upstream

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = ROOT/'complete.json'
        if seal.exists():
            checked_outputs(ROOT, read_json(seal)['files'])
            return
        cfg = configuration()
        path = ROOT/'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('The interrupted execution used different source files')
        budget(12 << 20)
        atomic_json(path, cfg)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for name in SOURCES:
            shutil.copyfile(SOURCE/name, snapshot/name)
        (ROOT/'REPRODUCE.txt').write_text(
            '# Starting from the upstream build described in the prior result\n'
            'python3 -B -m moe_am.infinity6544_native_build\n'
            + shlex.join(command()) + '\n')
        job = dict(stage='timing', policy='lru', arm='infinity_6544', round=0, binding=digest(cfg))
        run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                            ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
        try:
            publish('waiting_for_idle_gpu')
            with patch.object(upstream, 'STAGE', STAGE), upstream.mounts():
                run_stage('infinity6544', ROOT/'measurement.json', None, gpu=True, job=job)
            publish('report')
            from .infinity6544_report import report
            files = report(ROOT)
            rel = sha_file(ROOT/'owners/infinity6544.json')
            atomic_json(seal, dict(passed=True, files=files, owner_sha256=rel,
                                   configuration_sha256=sha_file(path)))
            checked_outputs(ROOT, files)
            publish('complete')
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


def child(command, path, lease, env, sample, progress=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as output:
        proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            while proc.poll() is None:
                check_lease(lease)
                sample()
                if progress is not None:
                    progress()
                sleep(.12)
            if proc.returncode:
                raise RuntimeError(f'Worker exited {proc.returncode}, see {path}')
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def compare(phase, cfg):
    total = 2 if phase == 'smoke' else 80
    copies = []
    for index, rid in enumerate(cfg['full_ids'][:total]):
        lru, pref = (read_json(ROOT/phase/arm/f'{index:03d}.json') for arm in ('lru', 'prefetch6544'))
        for name, result in [('lru', lru), ('prefetch6544', pref)]:
            if (result['id'], result['index'], result['arm'], result['binding']) != (rid, index, name, digest(cfg)):
                raise ValueError('Wrong request identity in comparison')
        fields = ('generated_ids', 'stop_reason', 'native_ids') if phase == 'smoke' else ('generated_ids', 'stop_reason')
        if any(lru[k] != pref[k] for k in fields):
            raise RuntimeError(f'Same-engine generation or checked native routes differ for {rid}')
        if lru['decode_prefetch_copies'] or lru['prefetch']:
            raise ValueError('Demand baseline unexpectedly issued prefetch')
        copies.append(pref['decode_prefetch_copies'])
    if sum(copies) == 0:
        raise RuntimeError('The adapter did not measure any actual native H2D prefetches')
    return dict(requests=total, predicted_copy_sum=sum(copies),
                generated_ids_matching=total, native_route_comparison=phase == 'smoke')


def worker(job_path):
    import pynvml

    job = read_json(job_path)
    cfg_path = ROOT/'config.json'
    cfg = read_json(cfg_path)
    lease, attempt = job['lease_path'], job['attempt_nonce']
    if (digest(cfg) != job['binding'] or
            {name: sha_file(SOURCE/name) for name in SOURCES} != cfg['source_sha256']):
        raise ValueError('Runtime source identity changed')
    env = dict(os.environ, PYTHONPATH=':'.join(['/opt/moe/project', '/work', '/work/stage',
                f'/work/{STORE_REL}', '/opt/moe/data/runtime_deps']),
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['LD_LIBRARY_PATH'] = ':'.join(['/usr/local/lib/python3.12/site-packages/torch/lib',
                                       '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib',
                                       env.get('LD_LIBRARY_PATH', '')])
    run_path = ROOT/'attempts'/attempt
    run_path.mkdir(parents=True)
    pynvml.nvmlInit()
    dev = pynvml.nvmlDeviceGetHandleByIndex(0)
    peak = 0

    def sample():
        nonlocal peak
        peak = max(peak, int(pynvml.nvmlDeviceGetMemoryInfo(dev).used))
        if peak > cfg['gpu_sample_bytes']:
            raise RuntimeError(f'GPU sample {peak} exceeds {cfg["gpu_sample_bytes"]}')

    try:
        check_lease(lease)
        started = monotonic()
        if not all((ROOT/phase/arm/'complete.json').is_file() for phase, arm in SEQUENCE):
            child([sys.executable, '-B', '-m', 'moe_store.cli', 'convert', '/work/model-overlay',
                   '/dev/shm/official-store', '--partition-size', str(1 << 30)],
                  run_path/'store.log', lease, env, sample)
            files = list(Path('/dev/shm/official-store').glob('store_data_*'))
            if len(files) != 30 or sum(f.stat().st_size for f in files) != 31_413_051_392:
                raise ValueError('Converted store geometry differs from the audited upstream run')
            atomic_json(run_path/'store.json', dict(seconds=monotonic()-started, partitions=len(files)))
        files = {}
        for phase, arm in SEQUENCE:
            path = ROOT/phase/arm
            if not (path/'complete.json').exists():
                check_lease(lease)
                output = run_path/f'{phase}_{arm}'
                previous = -1
                def progress():
                    nonlocal previous
                    n = len(list(output.glob('???.json')))
                    if n != previous:
                        atomic_json(ROOT/'progress.json',
                            dict(phase=phase, method=arm, completed=n, total=2 if phase=='smoke' else 80,
                                 at=now(), peak_device_bytes=peak, attempt=attempt))
                        previous = n
                child([sys.executable, '-B', '-m', 'moe_am.infinity6544_stream',
                       '--phase', phase, '--arm', arm, '--config', str(cfg_path),
                       '--lease', str(lease), '--output', str(output)],
                      run_path/f'{phase}_{arm}.log', lease, env, sample, progress)
                if read_json(output/'complete.json')['binding'] != digest(cfg):
                    raise ValueError('Unexpected child completion identity')
                path.parent.mkdir(exist_ok=True)
                output.rename(path)
            limit = 2 if phase == 'smoke' else 80
            rows = [read_json(path/f'{i:03d}.json') for i in range(limit)]
            setup = read_json(path/'setup.json')
            if (rows[0]['before_resident_bytes'] != 0 or setup['initial_residency']['resident_bytes'] != 0
                    or any(a['after_resident_bytes'] != b['before_resident_bytes'] for a,b in zip(rows, rows[1:]))):
                raise ValueError('Unexpected between-request cache reset')
            files.update({str(p.relative_to(ROOT)): sha_file(p) for p in path.glob('*.json')})
            atomic_json(run_path/'peak.json', dict(peak_device_bytes=peak, method=arm, phase=phase))
            if arm == 'prefetch6544' and phase == 'smoke' or phase == 'formal' and arm == 'lru':
                atomic_json(run_path/f'{phase}_paired.json', compare(phase, cfg))
        samples = [read_json(p)['peak_device_bytes'] for p in (ROOT/'attempts').glob('*/peak.json')]
        published = {k: job[k] for k in ('stage', 'policy', 'arm', 'round', 'binding')}
        atomic_json(ROOT/'measurement.json', dict(**published, passed=True, files=files,
            peak_device_bytes=max([peak, *samples]), smoke=compare('smoke', cfg),
            formal=compare('formal', cfg), elapsed_last_attempt_seconds=monotonic()-started))
        atomic_json(job['completion_hint'], dict(nonce=attempt, identity=job['identity'],
            stage=job['hint_stage'], resources_closed=True, completed=160, at=now()))
    finally:
        pynvml.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'report':
        from .infinity6544_report import report
        report(ROOT)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).exists():
                print((ROOT/name).read_text())


if __name__ == '__main__':
    main()
