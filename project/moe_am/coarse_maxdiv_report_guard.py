"""Run the small paired report within the existing CPU-only resource guard."""
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from . import coarse_maxdiv_pipeline as experiment


def main():
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    report = Path(__file__).with_name('coarse_maxdiv_report.py')
    before = sha_file(report)
    if not read_json(experiment.EX/'evaluate.json')['passed']:
        raise ValueError('Four sealed paired validation streams required')
    if read_json(experiment.EX/'contracts.json')['sources'] != experiment.sources():
        raise ValueError('Frozen experiment sources changed')
    experiment.budget(4 << 20)
    old = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = experiment.ROOT, experiment.EX, experiment.budget
    try:
        with installed(evidence_path=experiment.EX/'report_ownership.json'), shared.guarded() as guard:
            guard.RUN_LIMIT = 128 << 20
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=experiment.ROOT, execution=experiment.EX, poll=1) as monitor:
                configure(monitor, experiment.ROOT, Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664'))
                argv = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                        'OPENBLAS_NUM_THREADS=1', 'python3', '-m', 'moe_am.coarse_maxdiv_report',
                        '--lease', str(monitor.path)]
                attempt = run_cpu_container(monitor, argv, label='paired-report')
        if not usable(attempt, False) or sha_file(report) != before:
            raise RuntimeError('Report worker or source identity was not verified')
        atomic_json(experiment.EX/'report.json', {'passed': True, 'at': now(), 'attempt': str(attempt),
                    'worker_sha256': before, 'report_sha256': sha_file(experiment.ROOT/'README.md'),
                    'release_sha256': sha_file(attempt/'release.json'), 'budget': experiment.budget()})
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = old


if __name__ == '__main__':
    main()
