"""Fresh eight-category WildChat: fixed coarse versus coarse + FIFO64.

Native generation only supplies truth.  Prediction costs are CPU replay costs;
this entry never starts a prefetch performance campaign or an old controller.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .wildchat_spec import CATEGORIES

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_wildchat_oneahead_v1')
EX = Path('/opt/moe/data/execution/deepseek_wildchat_oneahead_v1')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
CAP = 1280 << 20
PHASES = ('audit', 'collect', 'evaluate', 'report')
FILES = tuple('moe_am/wildchat_oneahead_'+name+'.py' for name in
              ('bench','data','collect','replay','evaluate','report')) + tuple(
    'tests/test_wildchat_oneahead_'+name+'.py' for name in
              ('bench','data','collect','replay','evaluate','report'))
TESTS = tuple(p[:-3].replace('/','.') for p in FILES if p.startswith('tests/'))
REUSED = ('coarse_replay.py','wildchat_bank.py','fine_sim_lru_data.py',
    'fine_sim_lru_replay.py','fine_sim_lru_state.py','fifo_capacity_core.py',
    'cpu_incremental_actor.py','prefetch_residual_native.py',
    'prefetch_residual_native.cpp','history_bitwidth_native.py','history_bitwidth_kernel.cpp',
    'history_bitwidth_codec.py','cpu_background_actor.py','local_single_cpu_actor.py',
    'local_single_packet.py','wildchat_spec.py','coarse_selection.py')


def require(ok, text):
    if not ok:
        raise ValueError(text)


def model_path():
    from .prefetch_p75_bench import MODEL
    return Path(MODEL)


MODEL = model_path()


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Nonnegative result reservation')
    used = tree_bytes(ROOT)+tree_bytes(EX)
    total = tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    require(used+additional <= CAP and total+additional <= 36 << 30
            and free-additional >= 20 << 30, 'New1280MiB/global36GiB/free20GiB budget reached')
    return dict(new_bytes=used, global_bytes=total, free_bytes=free,
                new_limit=CAP, global_limit=36 << 30, disk_reserve=20 << 30)


def config():
    from .prefetch_p75_bench import ROOT as parent
    from .wildchat_oneahead_collect import load_evaluation
    from .wildchat_oneahead_collect import _source_hashes as capture_sources
    from .wildchat_oneahead_evaluate import _sources as evaluation_sources
    from .prefetch_first_complete import _merge
    import sys
    rows, inputs = load_evaluation(sys.modules[__name__])
    old = read_json(parent/'config.json')
    require(sha_file(parent/'final_complete.json') ==
        'd33c9ff70c76161496b955b2c4fd41f833d57594fcea40003ae66223fb04a424',
        'The completed previous campaign is read-only')
    coarse_sources=read_json(ROOT.parent/'deepseek_wildchat_coarse_v1/run_config.json')['sources']
    extra={str(BASE/'moe_am'/name): sha_file(BASE/'moe_am'/name) for name in REUSED}
    capture={str(BASE/'moe_am'/name): wanted for name,wanted in capture_sources().items()}
    evaluation={str(BASE/'moe_am'/name): wanted for name,wanted in evaluation_sources().items()}
    retained = _merge(old['sources'], old['retained'], coarse_sources, extra, capture, evaluation)
    require(all(sha_file(p) == expected for p,expected in retained.items()),
            'A reused source changed; do not alter the frozen implementation')
    selection_path = ROOT.parent/'deepseek_fifo_capacity_v1/selection.json'
    selection = read_json(selection_path)
    require(selection.get('passed') is True and selection.get('chosen_capacity') == 64
            and selection.get('test_labels_used_for_choice') is False, 'Use the previous selectedFIFO64')
    bank = ROOT.parent/'deepseek_wildchat_coarse_v1/bank_1024'
    sources = {str(BASE/p): sha_file(BASE/p) for p in FILES}
    cfg = dict(revision=REVISION, model_path=str(MODEL.resolve()), sources=sources,
        retained=retained, inputs=inputs, request_ids=[r['id'] for r in rows],
        categories=list(CATEGORIES), requests=80, requests_per_category=10,
        coarse_manifest=str(bank/'manifest.json'), coarse_manifest_sha256=sha_file(bank/'manifest.json'),
        coarse_records=1024, coarse_origin_requests=800, fine_capacity=64,
        fifo_selection_path=str(selection_path), fifo_selection_sha256=sha_file(selection_path),
        methods=['coarse_only','coarse_fifo64'], targets=list(range(2,27)), lead=1, top_k=6,
        seed=17, max_new_tokens=65, max_real_decode=64, threads=1,
        history_value_dtype='BF16', key_dtype='FP32', route='CPU gamma-only FP32 Gate; native true model unchanged',
        fine_policy='FIFO64 starts empty at stream start, completed true Tokens u>=1 only; persists across requests',
        scope='Fresh native80 capture, CPU accuracy and whole-stream replay3 rounds; no real prefetch system timing',
        source_dataset_revision='264a684493dd7740541fa23a5310580a86b6f609',
        capture_layout=dict(slots=560, resident_depth=3, other_layer_slots=16,
            GPU_sample_target=24000000000, allocator_limit=22000000000),
        new_limit=CAP, global_limit=36 << 30, disk_reserve=20 << 30,
        temporary_packet_limit=32 << 20, performance_is_offline_replay=True)
    cfg['identity'] = digest(cfg)
    path = ROOT/'config.json'
    if path.exists():
        require(read_json(path) == cfg, 'New experiment source/configuration changed after freeze')
    else:
        budget(2 << 20); atomic_json(path,cfg)
        for name in FILES:
            dest = EX/'source'/cfg['identity']/name
            dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(BASE/name,dest)
    return cfg


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before = shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space = ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP
            yield guard
    finally:
        shared.ROOT,shared.EXECUTION,shared.space = before


def accepted_phase(phase,cfg):
    from .speculating_experts import usable
    path=ROOT/'phases'/(phase+'.json'); receipt=read_json(ROOT/'receipts'/(phase+'.json'))
    value=read_json(path); attempt=Path(receipt['attempt'])
    require(value.get('passed') is True and receipt.get('passed') is True
        and value['identity'] == receipt['identity'] == cfg['identity']
        and receipt['output_sha256'] == sha_file(path) and usable(attempt,phase=='collect')
        and receipt['terminal_sha256'] == sha_file(attempt/'terminal.json')
        and receipt['release_sha256'] == sha_file(attempt/'release.json'), 'Actual phase completion/release required')
    return value


def worker(phase,lease):
    import sys
    import torch
    torch.set_num_threads(1)
    check_lease(lease); cfg=config(); experiment=sys.modules[__name__]
    if phase == 'audit':
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),
                'CPU contracts must pass without CUDA before collection')
        from .wildchat_oneahead_replay import prepare_history
        history,setup=prepare_history(MODEL,lease,arm='coarse_only')
        value=dict(passed=True,tests=tests.testsRun,cuda_initialized=False,setup=setup)
        del history
    elif phase == 'collect':
        from .wildchat_oneahead_collect import collect
        value=collect(lease,experiment)
    elif phase == 'evaluate':
        from .wildchat_oneahead_evaluate import evaluate
        value=evaluate(lease,experiment)
    elif phase == 'report':
        from .wildchat_oneahead_report import report
        value=report(experiment)
    else:
        raise ValueError('Unknown worker phase')
    require(value['passed'] and config() == cfg, 'Identity changed during phase')
    budget(1 << 20)
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES,'Unknown phase'); cfg=config()
    for prior in PHASES[:PHASES.index(phase)]: accepted_phase(prior,cfg)
    if (ROOT/'receipts'/(phase+'.json')).exists():
        accepted_phase(phase,cfg); return
    gpu=phase=='collect'; output=ROOT/'phases'/(phase+'.json')
    atomic_json(ROOT/'status.json',dict(stage='waiting_admission',phase=phase,at=now()))
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
            if not gpu: argv.append('CUDA_VISIBLE_DEVICES=')
            argv += ['python3','-m','moe_am.wildchat_oneahead_bench',phase,'--worker','--lease-path',str(monitor.path)]
            before=set((EX/'guard/attempts').glob('wildchat-oneahead-'+phase+'_*'))
            try:
                if gpu:
                    with exit_control(guard,EX/(phase+'_exit.json'),lambda: check_lease(monitor.path) or True):
                        attempt=guard.run_gpu_container(monitor,argv,label='wildchat-oneahead-'+phase)
                else:
                    attempt=run_cpu_container(monitor,argv,label='wildchat-oneahead-'+phase)
            except (BusinessBusy,RuntimeError):
                made=set((EX/'guard/attempts').glob('wildchat-oneahead-'+phase+'_*'))-before
                valid=[p for p in made if output.exists() and usable(p,gpu)]
                if len(valid)!=1: raise
                attempt=valid[0]
    value=read_json(output)
    require(value.get('passed') and value['identity']==cfg['identity'] and usable(attempt,gpu),
            'Normal scientific exit and actual resource release required')
    atomic_json(ROOT/'receipts'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],attempt=str(attempt),
        gpu=gpu,output_sha256=sha_file(output),terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json')))
    atomic_json(ROOT/'status.json',dict(stage='phase_complete',phase=phase,at=now()))


def status():
    value=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else dict(stage='source_and_inputs_in_preparation')
    value['evaluation_committed']=len(list((ROOT/'collection/evaluation/requests').glob('*/complete.json')))
    value['smoke_committed']=len(list((ROOT/'collection/smoke/requests').glob('*/complete.json')))
    value['phases']=[p for p in PHASES if (ROOT/'receipts'/(p+'.json')).exists()]
    return value


def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=(*PHASES,'run','status'))
    p.add_argument('--worker',action='store_true'); p.add_argument('--lease-path'); args=p.parse_args()
    if args.worker:
        worker(args.command,args.lease_path)
    elif args.command=='status':
        print(json.dumps(status(),ensure_ascii=False))
    elif args.command=='run':
        for phase in PHASES: launch(phase)
        atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],
            science_complete=True,automatic_resume=False,at=now()))
        atomic_json(ROOT/'status.json',dict(stage='complete',at=now()))
    else:
        launch(args.command)


if __name__=='__main__':
    main()
