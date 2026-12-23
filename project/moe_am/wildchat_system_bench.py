"""Real WildChat decode with matched LRU/coarse/FIFO64 system settings."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import random
import shutil
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_oneahead_bench as prior

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_wildchat_system_v1')
EX=Path('/opt/moe/data/execution/deepseek_wildchat_system_v1')
MODEL=prior.MODEL
CATEGORIES=prior.CATEGORIES
CAP=384 << 20
PHASES=('audit','prepare','smoke','timing','diagnose','report')
FILES=tuple('moe_am/wildchat_system_'+name+'.py' for name in ('bench','live','profile','report'))+tuple(
    'tests/test_wildchat_system_'+name+'.py' for name in ('bench','live','profile','report'))
TESTS=tuple(name[:-3].replace('/','.') for name in FILES if name.startswith('tests/'))
REUSED=('fifo_capacity_live.py','fifo_capacity_core.py','fifo_capacity_gpu.py',
    'shared_during_copy.py','shared_copy_overlap.py','prefetch_residual_gpu.py',
    'prefetch_residual_native.py','prefetch_residual_native.cpp',
    'history_live_clock.py','cpu_background_actor.py','cpu_incremental_live.py',
    'cpu_incremental_actor.py','cpu_incremental_live_audit.py','cpu_background_model.py',
    'cpu_background_runtime.py','layer_ahead_13g.py','prefetch_p75_cache.py',
    'wildchat_oneahead_metadata.py','wildchat_oneahead_replay.py',
    'cache_ablation_gpu.py','local_single_no_clone.py','noextra_precision.py')


def require(ok,message):
    if not ok:raise ValueError(message)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Nonnegative result reservation required')
    used=tree_bytes(ROOT)+tree_bytes(EX)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
            'New384MiB/global36GiB/free20GiB budget reached')
    return dict(new_bytes=used,global_bytes=total,free_bytes=free,new_limit=CAP,
                global_limit=36<<30,disk_reserve=20<<30)


def input_rows():
    path=prior.ROOT/'inputs/evaluation.jsonl'
    with path.open(encoding='utf-8') as stream:rows=[json.loads(line) for line in stream if line.strip()]
    require(len(rows)==80 and len({r['id'] for r in rows})==80,'Reuse all80 fixed held-out inputs')
    return rows


def alternating_rows(rows):
    """Ten cycles, exactly one input per category, no generation-based choice."""
    require(len(rows)==80 and len({row['id'] for row in rows})==80,'All80 unique inputs required')
    pools={};generator=random.Random(17)
    for category in CATEGORIES:
        pool=sorted((row for row in rows if row['category']==category),key=lambda row:row['id'])
        require(len(pool)==10,'Each category must retain its ten original inputs')
        generator.shuffle(pool);pools[category]=pool
    return [pools[category][cycle] for cycle in range(10) for category in CATEGORIES]


def selections(rows):
    stream=alternating_rows(rows)
    generator=random.Random(17)
    diagnostic=[generator.choice(sorted((row for row in rows if row['category']==category),
                                       key=lambda row:row['id']))['id'] for category in CATEGORIES]
    return [r['id'] for r in stream],[r['id'] for r in stream[:2]],diagnostic


def timing_schedule(ids):
    """Method blocks also preserve the eight-category physical run sequence."""
    require(len(ids)==80 and len(set(ids))==80,'One fixed80-request stream required')
    base=['demand','coarse','fifo'];random.Random(17).shuffle(base)
    result=[]
    for rnd in range(3):
        for cycle in range(10):
            shift=(rnd+cycle)%3;arms=base[shift:]+base[:shift]
            for arm in arms:
                for offset in range(8):
                    position=cycle*8+offset
                    result.append(dict(round=rnd,stream_position=position,request_id=ids[position],arm=arm))
    return result


def config():
    from .prefetch_first_complete import _merge
    require(sha_file(prior.ROOT/'final_complete.json')==
        '4892b607d014e24372659970dc965d08bf8414881636670bdeb920c8a181f5f0',
        'The completed WildChat accuracy/replay study remains read-only')
    old=read_json(prior.ROOT/'config.json');source=input_rows();ids,smokes,diagnostic=selections(source)
    require(sha_file(prior.ROOT/'inputs/evaluation.jsonl')==old['inputs']['sha256'], 'Frozen input strings/IDs changed')
    retained=_merge(old['sources'],old['retained'],
        {str(BASE/'moe_am'/name):sha_file(BASE/'moe_am'/name) for name in REUSED})
    require(all(sha_file(path)==wanted for path,wanted in retained.items()),'A reused source changed')
    sources={str(BASE/name):sha_file(BASE/name) for name in FILES}
    value=dict(sources=sources,retained=retained,revision=prior.REVISION,model_path=str(MODEL),
        parent_identity=old['identity'],parent_final_sha256=sha_file(prior.ROOT/'final_complete.json'),
        inputs_path=str(prior.ROOT/'inputs/evaluation.jsonl'),inputs_sha256=old['inputs']['sha256'],
        collection_path=str(prior.ROOT/'collection/complete.json'),
        collection_sha256=sha_file(prior.ROOT/'collection/complete.json'),
        CPU_accuracy_path=str(prior.ROOT/'evaluation/complete.json'),
        CPU_accuracy_sha256=sha_file(prior.ROOT/'evaluation/complete.json'),
        request_ids=ids,smoke_ids=smokes,diagnostic_ids=diagnostic,
        category_order=list(CATEGORIES),category_cycles=10,
        ordering='Within each category sorted IDs shuffled with seed17; ten cycles of eight categories. Methods rotate by eight-request block and round.',
        timing_schedule=timing_schedule(ids),
        prior_accuracy_is_not_new_order_reference=True,
        categories=list(CATEGORIES),methods=['demand','coarse','fifo'],rounds=3,
        formal_requests=720,diagnostic_requests=24,seed=17,threads=1,
        lead=1,top_k=6,targets=list(range(2,27)),coarse_records=1024,fifo_capacity=64,
        route='CPU joint exact retrieval, paired BF16 values, two BF16 additions, gamma-only native CPU FP32 Gate',
        fifo_policy='Empty at each80-request stream start; completed trueTokens u>=1 only; FIFO64 across requests',
        native='Fixed BF16 checkpoint and original Gate/experts/greedy outputs; no prediction writes to model truth',
        layout=dict(slots=560,resident_depth=3,nonresident_layer_slots=16),
        GPU_sample_target=24000000000,allocator_limit=22000000000,
        common_optimization='Demand copies submitted before sharedMLP; native expert/H2D path and persistent per-layer cache in all arms',
        prediction_optimization='Background CPU predictor, incremental true a/m D2H and real-z reconstruction; exact coarse/FIFO mathematics unchanged',
        scope='All80x3rounds matched real requests, plus independent8x3arm per-block diagnostic; no new full activation archives',
        timing='Formal whole request/decode without additional per-block probes; common native-ID checks retained. Diagnostic CUDA model-stream envelopes and CPU dispatch separately; CPU-ready predictions and physical H2D timings separately, overlapping components not summed.',
        max_new_tokens=65,max_decode=64,new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value)
    path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen system configuration/source changed')
    else:
        budget(2<<20);atomic_json(path,value)
        for name in FILES:
            dest=EX/'source'/value['identity']/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,dest)
    by_id={row['id']:row for row in source}
    sequence=dict(identity=value['identity'],seed=17,category_order=list(CATEGORIES),
        cycles=10,request_order=[dict(position=i,cycle=i//8+1,
            category=by_id[rid]['category'],request_id=rid) for i,rid in enumerate(ids)],
        method_rotation='After each eight-category block, rotate the method order by block and round',
        prediction_reference='New CPU prepare on this order; the old FIFO reference is not reused')
    order_path=ROOT/'inputs/request_order.json'
    if order_path.exists():require(read_json(order_path)==sequence,'Published alternating input order changed')
    else:atomic_json(order_path,sequence)
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP
            yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def accepted(phase,cfg):
    from .speculating_experts import usable
    receipt=read_json(ROOT/'receipts'/(phase+'.json'))
    path=ROOT/'phases'/(phase+'.json');value=read_json(path);attempt=Path(receipt['attempt'])
    require(value['passed'] and receipt['passed'] and value['identity']==receipt['identity']==cfg['identity']
        and receipt['output_sha256']==sha_file(path) and usable(attempt,phase in ('smoke','timing','diagnose'))
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json'),'Actual normal exit/release required')
    return value


def worker(phase,lease):
    import sys
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    experiment=sys.modules[__name__]
    if phase=='audit':
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),
                'CPU contracts must pass without CUDA before the real model')
        value=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='prepare':
        from .wildchat_system_live import prepare
        value=prepare(lease,experiment)
        require(not torch.cuda.is_initialized(),'Reference preparation must remain CPU-only')
    elif phase in ('smoke','timing','diagnose'):
        from .wildchat_system_live import run
        value=run(phase,lease,experiment)
    elif phase=='report':
        from .wildchat_system_report import report
        value=report(experiment)
    else:raise ValueError('Unknown system phase')
    require(value['passed'] and config()==cfg,'System source/configuration changed during phase')
    budget(1<<20)
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES,'Unknown system phase');cfg=config()
    for before in PHASES[:PHASES.index(phase)]:accepted(before,cfg)
    if (ROOT/'receipts'/(phase+'.json')).exists():accepted(phase,cfg);return
    gpu=phase in ('smoke','timing','diagnose');output=ROOT/'phases'/(phase+'.json')
    atomic_json(ROOT/'status.json',dict(stage='waiting_admission',phase=phase,at=now()))
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
            if not gpu:argv.append('CUDA_VISIBLE_DEVICES=')
            argv+=['python3','-m','moe_am.wildchat_system_bench',phase,'--worker','--lease-path',str(monitor.path)]
            before=set((EX/'guard/attempts').glob('wildchat-system-'+phase+'_*'))
            try:
                if gpu:
                    with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                        attempt=guard.run_gpu_container(monitor,argv,label='wildchat-system-'+phase)
                else:attempt=run_cpu_container(monitor,argv,label='wildchat-system-'+phase)
            except (BusinessBusy,RuntimeError):
                created=set((EX/'guard/attempts').glob('wildchat-system-'+phase+'_*'))-before
                valid=[path for path in created if output.exists() and usable(path,gpu)]
                if len(valid)!=1:raise
                attempt=valid[0]
    value=read_json(output)
    require(value['passed'] and value['identity']==cfg['identity'] and usable(attempt,gpu),
            'Scientific exit/release not confirmed')
    atomic_json(ROOT/'receipts'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],gpu=gpu,
        attempt=str(attempt),output_sha256=sha_file(output),terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json')))
    atomic_json(ROOT/'status.json',dict(stage='phase_complete',phase=phase,at=now()))


def status():
    value=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else dict(stage='source_in_progress')
    value['phases']=[p for p in PHASES if (ROOT/'receipts'/(p+'.json')).exists()]
    value['submitted_trials']={p:len(list((ROOT/p).glob('round*/*/*/complete.json'))) for p in ('smoke','timing','diagnose')}
    return value


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:worker(args.command,args.lease_path)
    elif args.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],
            science_complete=True,automatic_resume=False,at=now()))
        atomic_json(ROOT/'status.json',dict(stage='complete',at=now()))
    elif args.command=='status':print(json.dumps(status(),ensure_ascii=False))
    else:launch(args.command)


if __name__=='__main__':main()
