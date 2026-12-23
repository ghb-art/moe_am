"""Post-hoc coarse/FIFO quality-cost pairing and FIFO/SIM availability audit.

Only sealed JSON/CSV logs are read. No predictor, model, Gate or GPU run is
started. All output goes to a new directory, preserving the completed study.
"""
from pathlib import Path
from contextlib import contextmanager
import argparse
import json
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file

BASE = Path('/opt/moe/project')
SOURCE = Path('/opt/moe/data/results/deepseek_wildchat_fine_sim_lru_v1')
ROOT = Path('/opt/moe/data/results/deepseek_fine_evidence_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_fine_evidence_v1')
CAP = 256 << 20
TESTS = ('tests.test_fine_difference_state', 'tests.test_fine_evidence_pairs',
         'tests.test_fine_evidence_summary')


def sources():
    names = ('fine_evidence.py','fine_difference_state.py','fine_evidence_pairs.py','fine_evidence_summary.py')
    paths = [BASE/'moe_am'/n for n in names]
    paths += [BASE/(n.replace('.','/')+'.py') for n in TESTS]
    return {str(p):sha_file(p) for p in paths}


def budget(additional=0):
    from .fine_sim_lru_spec import budget as original_budget
    from .gamma_gc_budget_guard_v1 import tree_bytes
    value = original_budget(additional)
    used = tree_bytes(ROOT)+tree_bytes(EXECUTION)
    if used+additional > CAP:
        raise RuntimeError('New post-hoc evidence would exceed256MiB; preserve old data and stop')
    return dict(value, new_analysis_bytes=used, new_analysis_limit=CAP)


def identity():
    original = read_json(SOURCE/'complete.json')
    if original.get('passed') is not True or original.get('requirements_verified') != 54:
        raise RuntimeError('The original completed comparison is not sealed')
    for path, expected in original['source_hashes'].items():
        if sha_file(path) != expected:
            raise RuntimeError('Original frozen implementation changed: '+path)
    data = {'sources':sources(),'parent_completion_sha256':sha_file(SOURCE/'complete.json'),
        'test_manifest_sha256':sha_file(SOURCE/'collection/test/trace_manifest.json'),
        'model_revision':original['model_revision'],'seeds':[17,23],
        'scope':'Existing logs only; no new accuracy/prediction/timing/model run',
        'keep_FIFO_reference':True,'SIM_search_index_unchanged':True,
        'new_artifact_limit_bytes':CAP,'global_limit_bytes':36<<30,'disk_reserve_bytes':20<<30}
    return dict(data, identity=digest(data))


def worker(lease):
    import torch
    torch.set_num_threads(1)
    check_lease(lease); budget(32 << 20)
    before = identity(); started = time.monotonic()
    tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not tests.wasSuccessful() or tests.skipped:
        raise RuntimeError('Post-hoc CPU contracts failed or skipped')
    atomic_json(ROOT/'contracts.json',{'passed':True,'at':now(),'tests':tests.testsRun,
        'skipped':0,'CUDA_initialized':torch.cuda.is_initialized(),'identity':before['identity']})
    from .fine_evidence_summary import summarize
    from .fine_evidence_pairs import analyze_pairs
    paired = summarize(SOURCE,ROOT/'paired')
    check_lease(lease); budget()
    last_budget = time.monotonic()
    def observe():
        nonlocal last_budget
        check_lease(lease)
        current = time.monotonic()
        if current-last_budget >= 2:
            budget(); last_budget=current
    attributed = analyze_pairs(SOURCE,ROOT/'attribution',seeds=(17,23),lease=lease,
                               guard=observe,sample_limit=24)
    if paired.get('passed') is not True or attributed.get('passed') is not True:
        raise RuntimeError('Post-hoc evidence output did not pass')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU-only evidence initialized CUDA')
    if identity() != before:
        raise RuntimeError('Input identities or sources changed during analysis')
    check_lease(lease); budget()
    atomic_json(ROOT/'worker_complete.json',{'passed':True,'at':now(),'binding':before,
        'paired':paired,'attribution':attributed,'CUDA_initialized':False,
        'wall_seconds':time.monotonic()-started,'no_prediction_or_model_reexecution':True})


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old = shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space = ROOT,EXECUTION,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = CAP
            yield guard
    finally:
        shared.ROOT,shared.EXECUTION,shared.space = old


def run():
    from .history_prediction import configure
    from .fine_sim_lru_spec import MODEL
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True,exist_ok=True); EXECUTION.mkdir(parents=True,exist_ok=True)
    before = identity(); budget(32 << 20)
    if (ROOT/'release_complete.json').exists():
        result = read_json(ROOT/'release_complete.json')
        if result['binding'] != before or sha_file(ROOT/'worker_complete.json') != result['worker_sha256']:
            raise RuntimeError('Completed evidence identity differs')
        return result
    for path,expected in before['sources'].items():
        target = EXECUTION/'source'/before['identity']/Path(path).relative_to(BASE)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(path,target)
        if sha_file(target) != expected:raise RuntimeError('Evidence source snapshot differs')
    atomic_json(ROOT/'run_config.json',before)
    with guarded() as guard:
        cls = cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                'OPENBLAS_NUM_THREADS=1','python3','-m','moe_am.fine_evidence',
                'run','--worker','--lease-path',str(monitor.path)]
            while True:
                try:
                    attempt = run_cpu_container(monitor,argv,label='fine-evidence')
                    break
                except BusinessBusy:monitor.rearm()
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    if (terminal.get('Running') is not False or terminal.get('Pid') != 0
            or terminal.get('ExitCode') != 0 or terminal.get('OOMKilled')
            or release.get('released') is not True or identity()!=before):
        raise RuntimeError('Evidence worker failed or resources were not released')
    proof=read_json(ROOT/'worker_complete.json')
    if proof.get('passed') is not True or proof['binding']!=before:
        raise RuntimeError('Evidence worker receipt differs')
    result={'passed':True,'at':now(),'binding':before,'attempt':str(attempt),
        'worker_sha256':sha_file(ROOT/'worker_complete.json'),
        'terminal_sha256':sha_file(attempt/'terminal.json'),'release_sha256':sha_file(attempt/'release.json')}
    atomic_json(ROOT/'release_complete.json',result)
    print(json.dumps({'passed':True,'result':str(ROOT/'release_complete.json')}))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('run','audit','status'))
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--lease-path',type=Path)
    args=parser.parse_args()
    if args.worker:worker(args.lease_path)
    elif args.command=='run':run()
    elif args.command=='audit':print(json.dumps({'binding':identity(),'resources':budget()},ensure_ascii=False,indent=2))
    else:
        print(json.dumps({'released':(ROOT/'release_complete.json').exists(),
            'worker_complete':(ROOT/'worker_complete.json').exists(),'root':str(ROOT)},ensure_ascii=False))


if __name__=='__main__':main()
