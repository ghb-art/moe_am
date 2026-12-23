"""Independent fixed-representative DeepSeek history tools.

Importing or inspecting this entry never launches GPU work. New source
collection must wait for authorized space and the gated LMSYS source. The
selector/export/replay tools are usable with a committed full-history bank.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import unittest

from .common import atomic_json, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse_bank_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_coarse_bank_v1')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
EVALUATION = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json')
COARSE_BYTES = 500_000_000
CURRENT_GLOBAL_BYTES = 32 << 30
TESTS = ('tests.test_coarse_sources','tests.test_coarse_selection',
         'tests.test_coarse_layout','tests.test_coarse_history')
FILES = ('coarse_bank.py','coarse_sources.py','coarse_selection.py','coarse_layout.py',
         'coarse_history.py','coarse_replay.py')


def source_hashes():
    paths = [Path(__file__).with_name(name) for name in FILES]
    paths += [Path('/opt/moe/project')/(name.replace('.','/')+'.py') for name in TESTS]
    return {str(path):sha_file(path) for path in paths}


def space(additional=0):
    """Keep the existing allowance until a new explicit user choice is recorded."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    used = tree_bytes(Path('/opt/moe/data/results')) + tree_bytes(Path('/opt/moe/data/execution'))
    if used + additional > CURRENT_GLOBAL_BYTES:
        raise RuntimeError('Existing32GiB total result allowance is insufficient')
    if shutil.disk_usage('/opt/moe/data').free < (20<<30) + additional:
        raise RuntimeError('20GiB free-space reserve would be violated')
    return used


def audit():
    """Small read-only prerequisite inventory; no authentication secrets read."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .coarse_sources import SOURCES
    used = tree_bytes(Path('/opt/moe/data/results')) + tree_bytes(Path('/opt/moe/data/execution'))
    result = {'at':now(),'model':'deepseek-ai/DeepSeek-V2-Lite',
        'model_revision':'604d5664dddd88a0433dbae533b7fe9472482de0',
        'coarse_bank_budget_bytes':COARSE_BYTES,'budget_scope':'self-contained coarse bank files, not processRSS',
        'source_requests_per_domain':100,'max_true_decode_steps':64,
        'maximum_source_tokens':19200,'maximum_candidate_endpoints':18900,
        'sources':SOURCES,'evaluation_manifest':str(EVALUATION),
        'evaluation_manifest_sha256':sha_file(EVALUATION),
        'evaluation_requests':len(read_json(EVALUATION)['traces']),
        'global_result_limit_bytes':CURRENT_GLOBAL_BYTES,'current_result_and_execution_bytes':used,
        'remaining_result_bytes':CURRENT_GLOBAL_BYTES-used,
        'disk_free_bytes':shutil.disk_usage('/opt/moe/data').free,
        'disk_reserve_bytes':20<<30,
        'coarse_only_query_policy':'fixed offline full300 versus nested representative subsets; no online fine bank',
        'collection_started':False,
        'blockers':['LMSYS authorized source path or credential required',
                    'New collection space/total-budget decision pending'],
        'cleanup_proposal':str(EXECUTION/'qwen_weight_cleanup_proposal.json')}
    return result


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    previous = base.ROOT,base.EXECUTION,base.space
    base.ROOT,base.EXECUTION,base.space = ROOT,EXECUTION,space
    try:
        with base.guarded() as guard:
            yield guard
    finally:
        base.ROOT,base.EXECUTION,base.space = previous


def tests():
    """Synthetic correctness only, using the existing2CPU/4GiB guard."""
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before = source_hashes()
    space(8<<20)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            attempt = run_cpu_container(monitor,
                ['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                 'OPENBLAS_NUM_THREADS=1','python3','-m','moe_am.coarse_bank','tests','--worker'],
                 label='coarse-synthetic-tests')
    if source_hashes()!=before:
        raise RuntimeError('Source changed during CPU tests')
    atomic_json(ROOT/'cpu_tests.json',{'passed':True,'at':now(),'sources':before,
                'attempt':str(attempt),'log_sha256':sha_file(attempt/'worker.log')})


def select_bank(full_path, count, output):
    """Select first, export only actual paired rows; no whole-library duplication."""
    from .coarse_layout import open_bank,write_bank
    from .coarse_history import valid_flags
    from .coarse_selection import select_representatives
    bank = open_bank(full_path,budget=10<<30)
    coordinates = bank['coordinates']
    valid = valid_flags(bank['flags'])
    selected = select_representatives(bank['keys'],valid,
        [(c['request_id'],c['decode_step']) for c in coordinates],
        [c['request_id'] for c in coordinates],[c['domain'] for c in coordinates],
        count,document_groups=[c['document_group'] for c in coordinates],layers=tuple(range(2,27)))
    indices = selected['selected_indices']
    coverage = {'summary':selected['coverage_summary'],'rows':selected['coverage_rows']}
    provenance = {**bank['manifest']['provenance'],
        'full_bank_sha256':sha_file(Path(full_path)/'manifest.json'),
        'selection':'exact lazy facility coverage, domain/request/target equal',
        'selection_numerics':'FP64 similarity/reduction over frozen FP32 keys',
        'selection_count':len(indices),'online_history':False,
        'coverage_frequency_changes_query_score':False}
    proof = write_bank(output,bank['values_a'],bank['values_m'],bank['scales'],
        bank['keys'],bank['flags'],coordinates,selected_rows=indices,
        coverage=coverage,provenance=provenance,budget=COARSE_BYTES)
    # Greedy order/gains are small audit data outside the operational bank.
    atomic_json(Path(output).parent/(Path(output).name+'_selection.json'),selected)
    return proof


def cpu_stage(args):
    """All scientific commands share the existing CPU resource/business guard."""
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .common import BusinessBusy
    output = Path(args.output).resolve() if args.output else None
    if output is None or not output.is_relative_to(ROOT.resolve()):
        raise ValueError('Use a new output directory within '+str(ROOT))
    for value in (args.bank,args.source_manifest):
        if value and not Path(value).resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('New source banks/manifests must be within the independent result root')
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    space(8<<20)
    argv = ['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
            'OPENBLAS_NUM_THREADS=1','python3','-m','moe_am.coarse_bank',args.command,'--worker']
    for name in ('bank','source_manifest','count','output'):
        value = getattr(args,name,None)
        if value is not None:
            argv.extend(['--'+name.replace('_','-'),str(value)])
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            while True:
                try:
                    attempt = run_cpu_container(monitor,argv,label='coarse-'+args.command)
                    break
                except BusinessBusy:
                    monitor.rearm()
    atomic_json(ROOT/(args.command+'_release.json'),{'passed':True,'at':now(),
                'attempt':str(attempt),'sources':source_hashes()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=('audit','tests','build','select','accuracy','status'))
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--source-manifest')
    parser.add_argument('--bank')
    parser.add_argument('--count',type=int)
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.command in ('build','select','accuracy') and not args.worker:
        cpu_stage(args)
        return
    if args.command=='audit':
        print(json.dumps(audit(),ensure_ascii=False,indent=2))
    elif args.command=='status':
        marker = ROOT/'status.json'
        print(json.dumps(read_json(marker) if marker.exists() else {
            'phase':'code_preparation','collection_started':False,
            'note':'Waiting for new storage authorization and authorized LMSYS source'},ensure_ascii=False))
    elif args.command=='tests':
        if args.worker:
            import torch
            torch.set_num_threads(1)
            result = unittest.TextTestRunner(verbosity=2).run(
                unittest.defaultTestLoader.loadTestsFromNames(TESTS))
            if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
                raise SystemExit(1)
        else:
            tests()
    elif args.command=='build':
        if not args.source_manifest or not args.output:
            parser.error('build needs --source-manifest and --output')
        space(10<<30)  # planned build cannot silently exceed the old total allowance
        from .coarse_replay import context
        from .coarse_history import build_full
        gate,_,_ = context(MODEL)
        build_full(args.source_manifest,args.output,gate,budget=10<<30)
    elif args.command=='select':
        if not args.bank or not args.output or args.count is None:
            parser.error('select needs --bank, --output and --count')
        space(COARSE_BYTES)
        select_bank(args.bank,args.count,args.output)
    elif args.command=='accuracy':
        if not args.bank or not args.output:
            parser.error('accuracy needs --bank and --output')
        space(32<<20)
        from .coarse_replay import evaluate
        evaluate(args.bank,EVALUATION,args.output,MODEL)


if __name__=='__main__':
    main()
