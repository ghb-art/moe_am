"""Existing-trace CPU experiment for first-MoE embedding matching formulas.

The original fifty GSM8K requests select a formula. The already captured,
disjoint new fifty requests confirm it against the same-CPU baseline. No
language-model generation, GPU computation, or new trace collection occurs.
"""
import argparse
from contextlib import contextmanager
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import unittest

from .common import atomic_json, now, read_json, sha_file, digest, BusinessBusy

ROOT = Path('/opt/moe/data/results/deepseek_layer1_token_formula_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_layer1_token_formula_v1')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
TESTS = ('tests.test_layer1_formula_data','tests.test_layer1_formula_core',
         'tests.test_layer1_formula_report')
FILES = ('layer1_token_formula.py','layer1_formula_data.py',
         'layer1_formula_core.py','layer1_formula_report.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    used = tree_bytes(Path('/opt/moe/data/results'))+tree_bytes(Path('/opt/moe/data/execution'))
    if used+additional>32<<30:
        raise RuntimeError('Existing32GiB total allowance reached')
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>64<<20:
        raise RuntimeError('New first-layer formula artifacts exceed64MiB')
    if shutil.disk_usage('/opt/moe/data').free<(20<<30)+additional:
        raise RuntimeError('Existing20GiB disk reserve reached')


def sources():
    paths = [Path(__file__).with_name(n) for n in FILES]
    paths += [Path('/opt/moe/project')/(n.replace('.','/')+'.py') for n in TESTS]
    paths += [Path(__file__).with_name(n) for n in ('history_bitwidth_codec.py',
        'history_bitwidth_kernel.cpp','history_bitwidth_native.py','local_single_cpu_core.py')]
    return {str(p):sha_file(p) for p in paths}


def freeze(binding, formulas):
    record = {'sources':sources(),'binding':binding,'formulas':formulas,
        'model_revision':'604d5664dddd88a0433dbae533b7fe9472482de0',
        'target_layer':1,'known_queries':['current_decode_embedding','real_a0'],
        'unknown_values':['dense_m0','attention_a1'],'route':'CPU gamma-only FP32Gate',
        'value_bits':8,'key_bits':32,'seed':17,'cpu_threads':1,
        'history_requests':50,'exploration_requests':50,'confirmation_requests':50,
        'history_rule':'offline excludes self/group, u>=1; online complete tokens1<=u<t',
        'selection':'exploration/main Recall, exact, fixed formula order; lock before confirmation',
        'main_excludes_decode0':True,'bootstrap_requests':2000,
        'generation_or_GPU':False,'total_result_limit_bytes':32<<30,
        'new_artifact_limit_bytes':64<<20,'disk_reserve_bytes':20<<30}
    identity = digest(record)
    path = ROOT/'run_config.json'
    if path.exists():
        if read_json(path)['identity']!=identity:
            raise ValueError('Frozen first-layer protocol or source identity changed')
    else:
        atomic_json(path,{'identity':identity,**record,'at':now()})
        folder = EXECUTION/'source';folder.mkdir(parents=True,exist_ok=True)
        for src in record['sources']:
            p = Path(src);part = folder/p.parent.name;part.mkdir(exist_ok=True)
            shutil.copyfile(p,part/p.name)
    return identity


def metrics(rows, rid, cohort, formulas):
    output = []
    for formula in formulas:
        for scope in ('main','cold'):
            part = [r for r in rows if r['formula']==formula
                    and (r['decode_step']==0)==(scope=='cold')]
            output.append({'request_id':rid,'cohort':cohort,'formula':formula,
                'scope':scope,'events':len(part),
                'recall_at6':statistics.mean(x['recall_at6'] for x in part) if part else None,
                'exact_set_rate':statistics.mean(x['exact_set'] for x in part) if part else None,
                'fallback_rate':statistics.mean(x['fallback'] for x in part) if part else None})
    return output


def write_csv(path, rows):
    path = Path(path)
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def old_gpu_references():
    """Read only the L1 rows of the old GPU/BF16-value joint experiment."""
    source = Path('/opt/moe/data/results/deepseek_local_split_v1/accuracy/requests')
    result = {}
    for seal in sorted(source.glob('*/complete.json')):
        proof = read_json(seal)
        path = seal.parent/'joint.events.jsonl.gz'
        if not proof.get('passed') or sha_file(path)!=proof['outputs'][path.name]:
            raise ValueError('Old first-layer GPU reference changed')
        with gzip.open(path,'rt') as stream:
            for line in stream:
                row = json.loads(line)
                if row['target_layer']==1:
                    result[row['request_id'],row['decode_step']] = row
    if len(result)!=3200:
        raise ValueError('Incomplete old L1 comparison record')
    return result


def evaluate_request(history, record, cohort, formulas, identity, refs, guard):
    import torch
    folder = ROOT/cohort/hashlib.sha256(record['id'].encode()).hexdigest()[:24]
    seal = folder/'complete.json'
    if seal.exists():
        proof = read_json(seal)
        if proof['identity']!=identity or proof['formulas']!=list(formulas):
            raise ValueError('Existing formula request receipt changed')
        for name,expected in proof['outputs'].items():
            if sha_file(folder/name)!=expected:
                raise ValueError('Existing formula request output changed')
        return read_json(folder/'metrics.json')
    rows = []
    predictor = history.for_request({'id':record['id'],'document_group':record['document_group']})
    with torch.inference_mode():
        for step in range(record['n_decode']):
            guard()
            try:
                values = predictor.predict(step,record['z0'][step],record['a0'][step],
                    record['e'][step],int(record['input_token_ids'][step]),formulas=formulas)
            except Exception as error:
                raise RuntimeError(f'Formula event failed: {cohort}/{record["id"]}/decode{step}') from error
            # Only after predictions return does the evaluator read target truth.
            truth = record['truth'][step].tolist()
            for formula in formulas:
                value = values[formula]
                if formula=='gate_e_b050' and value.get('native_baseline_equal') is not True:
                    raise ValueError('CPU baseline failed native matcher/routing equivalence')
                ids = list(value['ids'])
                if len(ids)!=6 or len(set(ids))!=6 or any(not 0<=i<64 for i in ids):
                    raise ValueError('Invalid predicted Top6')
                hits = len(set(ids)&set(truth))
                state = value['state'].reshape(-1).view(torch.uint16).numpy().tobytes()
                row = {'request_id':record['id'],'cohort':cohort,'decode_step':step,
                    'input_token_id':int(record['input_token_ids'][step]),'target_layer':1,
                    'formula':formula,'ids':ids,'truth_ids':truth,'hits':hits,
                    'recall_at6':hits/6,'exact_set':hits==6,
                    'candidate':value['candidate'],'score':value.get('score'),
                    'attention_score':value.get('attention_score'),
                    'embedding_score':value.get('embedding_score'),
                    'exact_token_pool_used':value.get('exact_token_pool_used'),
                    'fallback':value['fallback_reason'] is not None,
                    'fallback_reason':value['fallback_reason'],
                    'state_sha256':hashlib.sha256(state).hexdigest(),
                    'valid_candidates':value.get('valid_candidates'),
                    'native_cpu_baseline_equal':value.get('native_baseline_equal'),
                    'old_GPU_BF16_reference_set_equal':None}
                if formula==formulas[0] and (record['id'],step) in refs:
                    old = refs[record['id'],step]
                    row['old_GPU_BF16_reference_set_equal'] = set(ids)==set(old['predicted_ids'])
                rows.append(row)
            predictor.commit(step,record['e'][step],record['a0'][step],
                record['m0'][step],record['a1'][step],int(record['input_token_ids'][step]))
    predictor.end_request()
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'events.jsonl.gz'
    with gzip.open(path,'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    summary = metrics(rows,record['id'],cohort,formulas)
    atomic_json(folder/'metrics.json',summary)
    atomic_json(seal,{'passed':True,'identity':identity,'request_id':record['id'],
        'cohort':cohort,'formulas':list(formulas),'events':len(rows),
        'outputs':{n:sha_file(folder/n) for n in ('events.jsonl.gz','metrics.json')}})
    return summary


def worker(lease=None):
    import torch
    from .common import check_lease
    from .layer1_formula_data import load_cohorts
    from .layer1_formula_core import History, FORMULAS, FORMULA_SPECS, BASELINE
    from .layer1_formula_report import freeze_selection,write_report
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .history_bitwidth_native import load
    from .cpu_native_core import numpy_blas_provider
    torch.set_num_threads(1)
    guard = lambda:check_lease(lease)
    tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not tests.wasSuccessful() or tests.skipped:
        raise ValueError('First-layer formula contracts failed')
    atomic_json(ROOT/'cpu_tests.json',{'passed':True,'tests':tests.testsRun,'at':now(),'sources':sources()})
    cohort = load_cohorts(guard=guard)
    formula_config = {'order':FORMULAS,'specs':FORMULA_SPECS}
    identity = freeze(cohort['binding'],formula_config)
    atomic_json(ROOT/'input_audit.json',cohort['binding'])
    gate = CpuGammaGate(CpuGateBank.from_checkpoint(MODEL,layers=(1,)))
    # Predictor receives only legitimate historical branches, never evaluation labels.
    safe = [{k:r[k] for k in ('id','document_group','e','a0','m0','a1','input_token_ids','n_decode')}
            for r in cohort['history']]
    history = History(safe,gate,load(),numpy_blas_provider())
    order = tuple(FORMULAS)
    if order[0]!=BASELINE:
        raise ValueError('Fixed selection order must start with the baseline')
    references = old_gpu_references()
    allmetrics = []
    for phase in ('exploration','confirmation'):
        if phase=='exploration':
            active = order
        else:
            selection = read_json(ROOT/'selected.json')
            active = tuple(dict.fromkeys((BASELINE,selection['selected_formula'])))
        for index,record in enumerate(cohort[phase]):
            guard();budget(2<<20)
            allmetrics += evaluate_request(history,record,phase,active,identity,references,guard)
            atomic_json(ROOT/'status.json',{'phase':phase,'at':now(),'completed_requests':index+1,
                'total_requests':len(cohort[phase]),'identity':identity,'formulas':list(active)})
            print(json.dumps({'phase':phase,'requests':index+1,'of':len(cohort[phase])}),flush=True)
        part = [r for r in allmetrics if r['cohort']==phase]
        path = ROOT/(phase+'_metrics.csv');write_csv(path,part)
        if phase=='exploration':
            # Evaluator-owned confirmation truth is never used for this lock.
            freeze_selection(ROOT,part,order,path,formula_config)
    write_csv(ROOT/'per_request_metrics.csv',allmetrics)
    write_report(ROOT,allmetrics,order,{'identity':identity,'input_binding':cohort['binding'],
        'formula_specs':FORMULA_SPECS,
        'value_bits':8,'key_bits':32,'device':'CPU','model_revision':read_json(ROOT/'run_config.json')['model_revision'],
        'historical_GPU_L1_joint_Recall_reference':.8947619047619048,
        'historical_GPU_L1_reference_is_not_same_CPU_INT8_baseline':True,
        'new_generation_or_GPU':False,'history_requests':50})
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU formula replay initializedCUDA')
    atomic_json(ROOT/'complete.json',{'passed':True,'at':now(),'identity':identity,
        'selected_sha256':sha_file(ROOT/'selected.json'),'all_metrics_sha256':sha_file(ROOT/'per_request_metrics.csv'),
        'new_trace_collection':False,'CUDA_initialized':False})
    atomic_json(ROOT/'status.json',{'phase':'complete','at':now(),'identity':identity,'automatic_resume':False})


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old = base.ROOT,base.EXECUTION,base.space
    base.ROOT,base.EXECUTION,base.space = ROOT,EXECUTION,budget
    try:
        with base.guarded() as guard:
            yield guard
    finally:
        base.ROOT,base.EXECUTION,base.space = old


def run():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    budget(8<<20)
    before = sources()
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv = ['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                'OPENBLAS_NUM_THREADS=1','python3','-m','moe_am.layer1_token_formula','run',
                '--worker','--lease-path',str(monitor.path)]
            while True:
                try:
                    attempt = run_cpu_container(monitor,argv,label='layer1-formula')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if before!=sources():
        raise ValueError('Formula code changed while the CPU worker ran')
    atomic_json(ROOT/'release.json',{'passed':True,'at':now(),'attempt':str(attempt),
        'complete_sha256':sha_file(ROOT/'complete.json')})
    print(ROOT,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=('run','status'))
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    if args.command=='status':
        print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists()
                         else {'phase':'not_started'},ensure_ascii=False))
    elif args.worker:
        worker(args.lease_path)
    else:
        run()
