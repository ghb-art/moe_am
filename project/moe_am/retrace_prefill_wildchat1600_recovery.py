"""Seal the completed Prefill baseline and resume with the correct sample path."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
import subprocess

from paper80_v2.resident import _derive

from . import retrace_prefill_wildchat1600 as full
from .common import atomic_json, digest, read_json, sha_file
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.retrace_prefill_wildchat1600_recovery'
UNIT = 'moe-retrace-prefill-wildchat1600-20261215-v2'
SOURCE = Path(__file__).resolve()
FAILED = full.EXECUTION / 'guard/attempts/ecf-prefill-full-a_20261215T015452_7947c840'
RECOVERY_FILE = 'recovery/baseline_finalize.json'
RECOVERY = full.ROOT / RECOVERY_FILE
FOLDER = full.ROOT / full.SCOPE / 'A'
PROOF = FOLDER / 'measurement.json'
OWNER = full.ROOT / 'owners/prefill-full-A.json'
launch = rebind(full.launch, ENTRY=ENTRY, UNIT=UNIT)
stage = rebind(full.stage, ENTRY=ENTRY)


def baseline_evidence():
    from .gamma_async_guard import BoundContainer, remaining_owned_gpu

    job_path = Path(read_json(FAILED / 'launch.json')['argv'][-1])
    job = read_json(job_path)
    cfg = read_json(FOLDER / 'config.json')
    if ((job['arm'], job['phase'], job['policy'], job['binding']) != ('A', full.SCOPE, 'timing', digest(cfg))
            or cfg['requests'] != full.COUNT or job_path.parent != full.EXECUTION / 'jobs'):
        raise ValueError('The failed finalizer is not the fixed baseline job')
    attempt = FOLDER / 'attempts' / job['attempt_nonce']
    done, terminal, release = (read_json(FAILED / name) for name in ('complete.json', 'terminal.json', 'release.json'))
    if (done['passed'] or done['business_revoked'] or terminal['ExitCode'] != 1 or terminal['OOMKilled']
            or terminal['Status'] != 'exited' or terminal['Running'] or terminal['Pid']
            or not release['released'] or not release['gpu_release']['verified']
            or release['container_id'] != done['container_id']):
        raise ValueError('The original baseline has no verified terminal release')
    log = (FAILED / 'worker.log').read_text()
    wrong_path = full.EXECUTION / 'workers' / attempt.name / 'sample_peak.json'
    segment, peak = (read_json(attempt / name) for name in ('segment.json', 'sample_peak.json'))
    if (not log.rstrip().endswith(f"FileNotFoundError: [Errno 2] No such file or directory: '{wrong_path}'")
            or segment['error'] is not None or segment['start'] != 0 or segment['method'] != 'A'
            or segment['peak_sample_bytes'] != peak['peak_sample_bytes']
            or not 0 < peak['peak_sample_bytes'] <= cfg['gpu_sample_bytes']
            or not (attempt / 'engine.log').read_text().rstrip().endswith(f'full/A {full.COUNT}/{full.COUNT}')):
        raise ValueError('The failure is not the diagnosed post-measurement sample path error')
    owner = BoundContainer(release['name'], release['attempt_tag'], container_id=release['container_id'])
    current = owner.inspect(owner.name)
    known = {}
    for row in release['known_container_processes']:
        known.setdefault(row['pid'], set()).add(row['start_time'])
    if current is None or current[0] != terminal or remaining_owned_gpu(owner.container_id, known):
        raise ValueError('The original GPU release differs on reinspection')

    expected = full.cohort()[full.SCOPE]
    rows = full.prefill.queue.completed_rows(FOLDER, expected, job['binding'])
    if len(rows) != full.COUNT or [row['id'] for row in rows] != cfg['request_ids']:
        raise ValueError('The fixed baseline is missing request receipts')
    reference = Path(cfg['decode_reference']) / 'requests'
    for index, row in enumerate(rows):
        full.prefill.upstream.alpha.verify_native(row, read_json(reference / f'{index:04d}.json'))
        times = (row['ttft_ms'], row['tpot_ms'])
        if (row['attempt'] != attempt.name or any(not isfinite(t) or t < 0 for t in times if t is not None)
                or type(row['prefill_weight_copies']) is not int or row['prefill_weight_copies'] < 0):
            raise ValueError(f'Invalid original baseline receipt at index {index}')
    if sha_file(FOLDER / 'smoke.json') != sha_file(attempt / 'smoke.json'):
        raise ValueError('The source smoke receipt changed')
    files = [FOLDER / 'requests' / f'{index:04d}.json' for index in range(full.COUNT)]
    files.extend([FOLDER / 'smoke.json', attempt / 'sample_peak.json', attempt / 'segment.json'])
    measurement = dict(**{key: job[key] for key in ('stage', 'policy', 'arm', 'round', 'binding')},
        passed=True, requests=full.COUNT, files={str(p.relative_to(FOLDER)): sha_file(p) for p in files},
        peak_sample_bytes=peak['peak_sample_bytes'], segments=[attempt.name], attempt=str(attempt),
        seconds=segment['seconds'], recovered_after_finalize_error=True)
    originals = [job_path, attempt / 'engine.log', *(FAILED / name for name in
        ('complete.json', 'terminal.json', 'release.json', 'worker.log'))]
    return measurement, {str(path): sha_file(path) for path in originals}


def seal_baseline():
    measurement, originals = baseline_evidence()
    full.prefill.freeze(PROOF, measurement)
    full.prefill.freeze(RECOVERY, dict(passed=True, source_sha256=sha_file(SOURCE),
        original_attempt=str(FAILED), original_files=originals, measurement_sha256=sha_file(PROOF),
        recovered_requests=full.COUNT, original_guard_exit_code=1, gpu_released=True))
    full.prefill.freeze(OWNER, dict(attempt=str(FAILED), gpu=True, proof=str(PROOF), sha256=sha_file(PROOF),
        terminal_sha256=sha_file(FAILED / 'terminal.json'), release_sha256=sha_file(FAILED / 'release.json'),
        recovery_sha256=sha_file(RECOVERY)))


def usable(attempt, gpu):
    if attempt != FAILED:
        return full.usable(attempt, gpu)
    receipt = read_json(RECOVERY)
    return (gpu and receipt['passed'] and receipt['gpu_released'] and receipt['original_attempt'] == str(attempt)
            and receipt['source_sha256'] == sha_file(SOURCE) and receipt['measurement_sha256'] == sha_file(PROOF)
            and all(sha_file(Path(path)) == expected for path, expected in receipt['original_files'].items()))


measurements = rebind(full.measurements, usable=usable)
baseline = rebind(full.baseline, measurements=measurements)
initialize = rebind(full.initialize_request, accepted=baseline)


class Requests(full.Requests):
    __init__ = rebind(full.Requests.__init__, initialize_request=initialize)


worker = _derive(full.prefill.live.worker, (
    ("        queue.progress(run.family, run.method, 'initializing', completed=first, total=queue.COUNT)",
     "        run.progress('initializing')"),
    ("peaks = [queue.EXECUTION / 'workers' / key / 'sample_peak.json' for key in segments]",
     "peaks = [run.folder / 'attempts' / key / 'sample_peak.json' for key in sorted(segments)]"),
    ("    atomic_json(run.folder / 'measurement.json', dict(",
     "    files.update({str(p.relative_to(run.folder)): sha_file(p) for p in peaks})\n"
     "    files['smoke.json'] = sha_file(run.folder / 'smoke.json')\n"
     "    atomic_json(run.folder / 'measurement.json', dict("),
), Requests=Requests)
engine = rebind(full.engine, Requests=Requests)


def run_arm(phase, arm, cfg):
    if arm == 'A':
        seal_baseline()
    else:
        rebind(full.run_arm, stage=stage)(phase, arm, cfg)


report = _derive(full.report, ((
    "'GPU 中断后重放已保存的前缀以恢复暖缓存，重放耗时另存。', '',",
    "'GPU 中断后重放已保存的前缀以恢复暖缓存，重放耗时另存。', '',\n"
    "             'A 组的逐题计时已在原实机运行中写完。收尾读取显存记录的路径出错，原运行按异常退出保存。'\n"
    "             '本报告使用经逐题核验的原始计时和原 GPU 采样记录。', '',",
),), measurements=measurements)


run = _derive(full.run, ((
    "files = ['schedule.json', 'REPRODUCE.txt', 'report/summary.md', 'report/metrics.json']",
    "files = ['schedule.json', 'REPRODUCE.txt', 'report/summary.md', 'report/metrics.json', RECOVERY_FILE]",
),), run_arm=run_arm, measurements=measurements, report=report,
    launch=launch, RECOVERY_FILE=RECOVERY_FILE)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'engine'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        summary, _ = baseline_evidence()
        print(dict(requests=summary['requests'], gpu_released=True, peak_sample_bytes=summary['peak_sample_bytes']))
    elif args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action in ('worker', 'engine'):
        from unittest.mock import patch

        if read_json(RECOVERY)['source_sha256'] != sha_file(SOURCE):
            raise ValueError('The Prefill finalization recovery source changed')
        with full.workspace(read_json(args.job)), patch.object(full.prefill.queue, 'ENTRY', ENTRY):
            (worker if args.action == 'worker' else engine)(args.job)
    else:
        try:
            run()
        except Exception as error:
            full.progress('interrupted', error=repr(error))
            raise
