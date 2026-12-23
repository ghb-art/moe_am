"""Controller for the DeepSeek residual increment ablation."""
import argparse
from pathlib import Path
from unittest.mock import patch

from coarse1000_sampled_v1 import runtime
from .common import atomic_json, read_json, sha_file
from .paper_wildchat_supervisor import budget as study_budget

NAME = 'deepseek_residual_increment_ablation_v1'
ROOT = Path('/opt/moe/data/results') / NAME
EXECUTION = Path('/opt/moe/data/execution') / NAME
PREVIOUS = ROOT.parent / 'deepseek_wildchat_weight_sweep_v1'
TEST = ROOT.parent / 'deepseek_wildchat_fine_sim_lru_v1/collection/test/trace_manifest.json'
PHASES = ('capture', 'development', 'confirmation', 'report')


def budget(extra=0):
    result = study_budget(extra, root=ROOT, execution=EXECUTION)
    if result['new_bytes'] + extra > 256 << 20:
        raise RuntimeError('Residual study 256 MiB result budget reached')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('run', 'status', *PHASES))
    parser.add_argument('--worker', metavar='LEASE')
    args = parser.parse_args()
    if args.phase == 'status':
        for phase in PHASES:
            print(phase, 'sealed' if (ROOT / (phase + '_owner.json')).exists() else 'pending')
        for path in sorted(ROOT.glob('*.progress.json')):
            print(path.name, read_json(path))
        return
    if args.worker:
        if args.phase == 'capture':
            from .residual_increment_capture import capture
            capture(args.worker)
        elif args.phase == 'report':
            from .residual_increment_report import report
            report()
        else:
            from .residual_increment_replay import run
            run(args.phase, args.worker)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    for phase in PHASES if args.phase == 'run' else (args.phase,):
        owner = ROOT / (phase + '_owner.json')
        result = ROOT / (phase + '.json')
        if owner.exists():
            if sha_file(result) != read_json(owner)['sha256']:
                raise ValueError(f'{phase} receipt changed')
            continue
        def command(lease):
            threads = '4' if phase == 'capture' else '1'
            return ['env', 'OMP_NUM_THREADS='+threads, 'OPENBLAS_NUM_THREADS='+threads,
                    'MKL_NUM_THREADS='+threads, *([] if phase == 'capture' else ['CUDA_VISIBLE_DEVICES=']),
                    'python3', '-B', '-m', 'moe_am.residual_increment_study', phase, '--worker', lease]
        with patch.object(runtime, 'ROOT', ROOT), patch.object(runtime, 'EXECUTION', EXECUTION), \
                patch.object(runtime, 'budget', budget):
            runner = runtime.run_gpu if phase == 'capture' else runtime.run_cpu
            attempt = runner(command, label='residual-'+phase)
        atomic_json(owner, {'attempt': str(attempt), 'sha256': sha_file(result),
                            'source_sha256': {p.name: sha_file(p) for p in Path(__file__).parent.glob('residual_increment_*.py')}})
        print(phase, attempt, flush=True)


if __name__ == '__main__':
    main()
