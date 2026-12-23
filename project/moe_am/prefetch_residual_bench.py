"""One-change residual fusion test against the same best native-H2D LRU."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_residual_fused_system_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_residual_fused_system_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
CPU=ROOT.parent/'deepseek_prefetch_residual_fused_v1'
CPU_EX=EX.parent/CPU.name
PARENT=ROOT.parent/'deepseek_prefetch_multihop_v1'
QUALITY=ROOT.parent/'deepseek_prefetch_multihop_quality_v1'
CONFIRMATION=CPU_EX/'future_confirmation_requests.json'
CONFIRMATION_SHA256='08461ad80d26ae5dee5a0e32d288a67b979d00874990ff28af88bf64d0312455'
ARMS=('demand','current','native')
ARM_META={'demand':dict(lead=0,k=0),'current':dict(lead=1,k=4),'native':dict(lead=1,k=4)}
PHASES=('audit','smoke','timing','report')
FILES=('moe_am/prefetch_residual_bench.py','moe_am/prefetch_residual_gpu.py',
       'moe_am/prefetch_residual_report.py','tests/test_prefetch_residual_bench.py',
       'tests/test_prefetch_residual_gpu.py','tests/test_prefetch_residual_report.py')
TESTS=('tests.test_prefetch_residual_bench','tests.test_prefetch_residual_gpu',
       'tests.test_prefetch_residual_report')
JOINT=(QUALITY,PARENT,CPU,ROOT)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if type(additional) is not int or additional<0:
        raise ValueError('Expected a nonnegative artifact reservation')
    counts={p.name:tree_bytes(p)+tree_bytes(EX.parent/p.name) for p in JOINT}
    joint=sum(counts.values())
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if joint+additional>128<<20 or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('Joint128MiB, total36GiB or free20GiB protection reached')
    return dict(new_bytes=counts[ROOT.name],joint_bytes=joint,joint_roots=counts,
                global_bytes=total,free_bytes=free)


def parent_sources():
    """Reuse sealed CPU/parent science; never rebuild or replay it here."""
    from .prefetch_multihop_bench import _frozen_parent
    parent=read_json(PARENT/'config.json')
    _frozen_parent(PARENT,parent['identity'])
    cpu=read_json(CPU/'cpu/config.json');payload=dict(cpu);identity=payload.pop('identity')
    if digest(payload)!=identity:
        raise ValueError('CPU source identity changed')
    paths=('complete.json','final_complete.json','cpu/complete.json','cpu/release_receipt.json',
           'cpu/tests.json','cpu/equivalence_summary.json','cpu/profile_complete.json')
    proof={name:read_json(CPU/name) for name in paths}
    if (any(not p['passed'] for p in proof.values())
            or any(proof[p]['identity']!=identity for p in
                   ('complete.json','final_complete.json','cpu/complete.json','cpu/release_receipt.json'))
            or proof['cpu/complete.json']['baseline_checks']!=80000
            or proof['cpu/complete.json']['native_checks']!=80000
            or proof['cpu/complete.json']['cuda_initialized'] is not False
            or proof['cpu/tests.json']['tests']!=13 or proof['cpu/tests.json']['skipped']!=0
            or proof['cpu/tests.json']['cuda_initialized'] is not False
            or proof['cpu/release_receipt.json']['output_sha256']!=sha_file(CPU/'cpu/complete.json')
            or proof['complete.json']['receipt_sha256']!=sha_file(CPU/'cpu/release_receipt.json')):
        raise ValueError('CPU equivalence/normal-release evidence is incomplete')
    from .speculating_experts import usable
    if not usable(Path(proof['cpu/release_receipt.json']['attempt']),False):
        raise ValueError('Actual CPU worker exit/release is unverified')
    if len(parent['sources'])!=8 or len(cpu['sources'])!=6:
        raise ValueError('Wrong frozen parent/CPU source inventory')
    retained={}
    for source in (parent['sources'],parent['retained'],cpu['sources']):
        for path,expected in source.items():
            if (path in retained and retained[path]!=expected) or sha_file(path)!=expected:
                raise ValueError('Retained source changed: '+path)
            retained[path]=expected
    build=CPU_EX/'native/build.json';b=read_json(build)
    if not b['passed'] or b['cuda_initialized'] is not False or proof['cpu/tests.json']['build_sha256']!=sha_file(build):
        raise ValueError('Compiled CPU-only helper receipt changed')
    evidence={str(CPU/p):sha_file(CPU/p) for p in paths}
    evidence[str(CPU/'cpu/config.json')]=sha_file(CPU/'cpu/config.json')
    evidence[str(PARENT/'final_complete.json')]=sha_file(PARENT/'final_complete.json')
    evidence[str(build)]=sha_file(build)
    return retained,dict(cpu_identity=identity,reused_evidence=evidence,
        previous_complete_sha256=sha_file(PARENT/'final_complete.json'),cpu_build_sha256=sha_file(build))


def data_evidence():
    if sha_file(CONFIRMATION)!=CONFIRMATION_SHA256:
        raise ValueError('Predetermined fresh request manifest changed')
    fresh=read_json(CONFIRMATION)
    path=Path(fresh['source_manifest_path'])
    if sha_file(path)!=fresh['source_manifest_sha256']:
        raise ValueError('Original fifty-request manifest changed')
    source={r['id']:r for r in read_json(path)['traces']}
    ids=[r['id'] for r in fresh['requests']]
    if (len(source)!=50 or len(ids)!=len(set(ids)) or len(ids)!=5 or ids!=fresh['request_ids']
            or fresh['seed']!=23 or fresh['planned_rounds']!=3
            or fresh['planned_methods']!=['native_LRU','current_oneahead_Top4','fused_real_residual_oneahead_Top4']
            or set(ids)&set(fresh['excluded_ids']) or not set(ids)<=set(source)):
        raise ValueError('Fresh5 identity, seed or paired design differs')
    groups=[]
    for item in fresh['requests']:
        original=source[item['id']]
        if any(item[k]!=original[k] for k in ('document_group','trace_path','trace_sha256','metadata_path','metadata_sha256')):
            raise ValueError('Fresh request differs from original source')
        meta=read_json(item['metadata_path'])
        if sha_file(item['metadata_path'])!=item['metadata_sha256'] or meta['input_ids']!=item['input_ids']:
            raise ValueError('Fresh request token IDs changed')
        groups.append(item['document_group'])
    excluded={source[r]['document_group'] for r in fresh['excluded_ids']}
    if len(set(groups))!=5 or set(groups)&excluded:
        raise ValueError('Fresh request document groups overlap')
    return dict(confirmation_path=str(CONFIRMATION),confirmation_sha256=CONFIRMATION_SHA256,
        confirmation_request_ids=ids,source_manifest_path=str(path),
        source_manifest_sha256=fresh['source_manifest_sha256'])


def config():
    retained,evidence=parent_sources()
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},retained=retained,
        **evidence,**data_evidence(),revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,
        arms=ARMS,arm_meta=ARM_META,resident=dict(layer=1,experts=64,slots=310,payload_bytes=5363466240),
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        smoke=dict(requests=2,rounds=1,max_new_tokens=9,trials=6),
        timing=dict(requests=5,rounds=3,trials=45,scope='Fresh5 same conditional50-history; three-arm rotation'),
        warmup_tokens=8,prediction='Unchanged CPU oneahead joint retrieval gamma-only, targets2..26 once, full50, ranked Top4 prefetch prefix',
        only_change='native arm only replaces true CPU RealResidual.accept two BF16 add_out calls with one GIL-free C++ call; same output workspace and native order',
        execution='All arms best nativeH2D+idempotentfinish, thin O1 310-slot resident1 cache, demand-before-shared, same resources within worker',
        consumer='CPU-ready Top6; serial model generation never modified; background prefetch/demand priority unchanged',
        reused_cpu_scope='13 CPU tests and 80000 real source states per variant reused; primitive quiet profile is not a model decode timing',
        artifact_limit=128<<20,budget_joint_roots=[p.name for p in JOINT],global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value)
    path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen residual system experiment changed')
    else:
        budget();atomic_json(path,value)
        for name in FILES:
            destination=EX/'source'/value['identity']/name
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,destination)
    return value


def prediction_reference(arm,rid):
    if arm not in ARMS:raise ValueError('Unknown prediction reference arm')
    if arm=='demand':return {}
    from .twoahead_resident import prediction_reference as previous
    return previous('one',rid)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    previous=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=128<<20
            yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=previous


def save(path,value):
    from .fate_paper_run import save as write
    write(path,value)


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='audit':
        from .prefetch_residual_native import load
        from .prefetch_direct_inputs import load as inputs_load
        from .prefetch_native_h2d import load as h2d_load
        from .oneahead_top3_policy import load as matcher_load
        load();inputs_load();h2d_load();matcher_load()
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
            raise RuntimeError('New CPU contracts failed')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False,reused_cpu_identity=cfg['cpu_identity'])
    elif phase=='report':
        from .prefetch_residual_report import report
        value=report()
    elif phase in ('smoke','timing'):
        from .prefetch_residual_gpu import run
        value=run(phase,lease)
    else:raise ValueError('Unknown worker phase')
    if config()!=cfg:raise ValueError('Source changed during stage')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase in ('smoke','timing')
    out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if not proof['passed'] or proof['identity']!=cfg['identity'] or proof['output_sha256']!=sha_file(out):
            raise ValueError('Stage receipt changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_residual_bench',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                previous=set((EX/'guard/attempts').glob('residualsystem-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='residualsystem-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='residualsystem-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('residualsystem-'+phase+'_*'))-previous
                    accepted=[p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:return worker(args.command,args.lease_path)
    if args.command=='status' or (args.command=='run' and (ROOT/'complete.json').exists()):
        path=ROOT/'complete.json' if (ROOT/'complete.json').exists() else ROOT/'progress.json'
        print(json.dumps(read_json(path) if path.exists() else dict(stage='not_started',
            stages_committed=[p for p in PHASES if (ROOT/'receipts'/(p+'.json')).exists()],
            note='Committed files only; process inspection determines liveness')));return
    for phase in (PHASES if args.command=='run' else PHASES[:PHASES.index(args.command)+1]):launch(phase)
    if args.command=='run':
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],automatic_resume=False,
            system_experiment_complete=True,scope='Actual45 same-worker requests; final independent audit required for goal decision',
            resources=budget(),at=now()))


if __name__=='__main__':main()
