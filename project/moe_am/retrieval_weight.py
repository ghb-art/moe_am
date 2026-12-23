"""Paired CPU replay: attention/MoE query scores50:50 versus70:30.

The proposal is fixed in advance. No weight fitting, model forward, GPU work,
new requests, or new history is introduced. Old and new50 cohorts are separate.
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

from .common import atomic_json,check_lease,digest,now,read_json,sha_file,BusinessBusy

ROOT=Path('/opt/moe/data/results/deepseek_retrieval_weight_70_30_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_retrieval_weight_70_30_v1')
TEMPORAL=Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
OLD=Path('/opt/moe/data/results/deepseek_history_bitwidth_v1/accuracy/v8_k32')
BASE=Path('/opt/moe/data/execution/deepseek_history_bitwidth_v1/base_keys')
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
METHODS=('a50_m50','a70_m30')
LAYERS=tuple(range(2,27))
TESTS=('tests.test_retrieval_weight_core','tests.test_retrieval_weight_report')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    used=tree_bytes(Path('/opt/moe/data/results'))+tree_bytes(Path('/opt/moe/data/execution'))
    if used+additional>32<<30:raise RuntimeError('Existing32GiB total allowance reached')
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>64<<20:raise RuntimeError('New70/30 artifacts exceed64MiB')
    if shutil.disk_usage('/opt/moe/data').free<(20<<30)+additional:raise RuntimeError('Existing20GiB disk reserve reached')


def sources():
    names=('retrieval_weight.py','retrieval_weight_core.py','retrieval_weight_report.py',
        'history_bitwidth_core.py','history_bitwidth_codec.py','history_bitwidth_kernel.cpp',
        'history_bitwidth_native.py','history_bitwidth_eval.py','local_single_cpu_core.py','cpu_incremental_actor.py')
    paths=[Path(__file__).with_name(n) for n in names]
    paths += [Path('/opt/moe/project')/(n.replace('.','/')+'.py') for n in TESTS]
    return {str(p):sha_file(p) for p in paths}


def freeze(binding):
    body={'sources':sources(),'binding':binding,'methods':{'a50_m50':[.5,.5],'a70_m30':[.7,.3]},
        'layers':list(LAYERS),'model_revision':'604d5664dddd88a0433dbae533b7fe9472482de0',
        'history_requests':50,'queries':{'old50':50,'new50':50},'value_bits':8,'key_bits':32,
        'score_space':'targetGate projection, expert-center and L2 unit, same original keys',
        'only_change':'FP32 score=.7f*sA+.3f*sM versus .5f*(sA+sM)',
        'unknown_values':'paired same-history-row m[l-1],a[l]',
        'history_policy':'offline excludes self/group, u>=1; own online complete1<=u<t',
        'route':'original CPU gamma-only, two native-order BF16 additions',
        'weights_fixed_before_evaluation':True,'weight_search':False,
        'seed':17,'bootstrap_replicates':2000,'main_excludes_decode0':True,
        'CPU_threads':1,'GPU':False,'new_collection':False}
    identity=digest(body);path=ROOT/'run_config.json'
    if path.exists():
        if read_json(path)['identity']!=identity:raise ValueError('Frozenweight-study source/input changed')
    else:
        atomic_json(path,{'identity':identity,**body,'at':now()})
        for p in body['sources']:
            p=Path(p);target=EXECUTION/'source'/p.parent.name/p.name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target)
    return identity


def csv_file(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def prior_request(rid,complete):
    folder=OLD/rid.replace(':','_');seal=folder/'complete.json'
    if sha_file(seal)!=complete['request_receipts'][rid]:raise ValueError('Original8/32 request receipt changed')
    proof=read_json(seal);path=folder/'events.jsonl.gz'
    if not proof.get('passed') or sha_file(path)!=proof['events_sha256']:raise ValueError('Original8/32events changed')
    with gzip.open(path,'rt') as stream:rows=[json.loads(line) for line in stream]
    result={(r['decode_step'],r['target_layer']):r for r in rows}
    if len(result)!=1600:raise ValueError('Original8/32 reference grid incomplete')
    return result


def evaluate_request(history,item,groups,cohort,identity,old_complete,guard):
    import torch
    from .history_bitwidth_eval import load_record
    from .cpu_incremental_actor import RealResidual
    folder=ROOT/cohort/hashlib.sha256(item['id'].encode()).hexdigest()[:24]
    seal=folder/'complete.json'
    if seal.exists():
        proof=read_json(seal)
        if not proof.get('passed') or proof['identity']!=identity:raise ValueError('Weightrequest identity differs')
        for n,w in proof['outputs'].items():
            if sha_file(folder/n)!=w:raise ValueError('Committedweightrequest output changed')
        return read_json(folder/'metrics.json')
    guard()
    for name,expected in ((item['trace_path'],item['trace_sha256']),(item['metadata_path'],item['metadata_sha256'])):
        if sha_file(name)!=expected:raise ValueError('Truequery trace/metadata SHA differs')
    record=load_record(item,groups);pred=history.for_request(record);residual=RealResidual()
    references=prior_request(item['id'],old_complete) if cohort=='old50' else None
    rows=[]
    with torch.inference_mode():
        for step in range(64):
            guard();pred.begin_token(step);residual.begin_token(step)
            for layer in LAYERS:
                m,a=record['ffn'][step,layer-2],record['a'][step,layer-1]
                z=residual.accept(layer,m,a,record['router_residual'][step,0] if layer==2 else None)
                if not torch.equal(z.view(torch.int16),record['router_residual'][step,layer-2].view(torch.int16)):
                    raise ValueError('RealBF16residual causal reconstruction differs')
                pred.reveal('m',layer-2,m);pred.reveal('a',layer-1,a)
                try:values=pred.predict_pair(layer,z)
                except Exception as error:raise RuntimeError(f'Weightquery failed {cohort}/{item["id"]}/t{step}/L{layer}') from error
                # Evaluation truth is only inspected after both methods return.
                truth=record['expert_ids'][step,layer-1].tolist()
                for method in METHODS:
                    value=values[method];ids=list(value['ids'])
                    if len(set(ids))!=6 or len(ids)!=6:raise ValueError('Invalid predictedTop6')
                    state=value['state'].reshape(-1).view(torch.uint16).numpy().tobytes()
                    state_sha=hashlib.sha256(state).hexdigest()
                    if method=='a50_m50':
                        if value.get('native_baseline_equal') is not True:raise ValueError('Native50:50baseline changed')
                        if references is not None:
                            ref=references[step,layer]
                            if (value['candidate']!=ref['candidate'] or value['fallback_reason']!=ref['fallback_reason']
                                    or state_sha!=ref['state_sha256'] or ids!=ref['ids']):
                                raise ValueError(f'Sealed80k8/32baseline differs {item["id"]}/{step}/{layer}')
                    hits=len(set(ids)&set(truth))
                    rows.append({'request_id':item['id'],'cohort':cohort,'decode_step':step,'target_layer':layer,
                        'method':method,'ids':ids,'truth_ids':truth,'hits':hits,'recall_at6':hits/6,
                        'exact_set':hits==6,'candidate':value['candidate'],'fallback_reason':value['fallback_reason'],
                        'state_sha256':state_sha,'score':value.get('score'),
                        'attention_score':value.get('attention_score'),'moe_score':value.get('moe_score'),
                        'valid_candidates':value['valid_candidates'],'raw_candidates':value['raw_candidates'],
                        'native_baseline_equal':value.get('native_baseline_equal')})
            pred.reveal('m',25,record['ffn'][step,25]);pred.reveal('a',26,record['a'][step,26])
            pred.commit_token();residual.finish_token()
    pred.end_request()
    layer_rows=[];request_rows=[]
    for method in METHODS:
        for scope in ('main','cold'):
            for layer in LAYERS:
                part=[r for r in rows if r['method']==method and r['target_layer']==layer and
                      (r['decode_step']==0)==(scope=='cold')]
                layer_rows.append({'request_id':item['id'],'cohort':cohort,'method':method,'scope':scope,
                    'target_layer':layer,'events':len(part),'recall_at6':statistics.mean(r['recall_at6'] for r in part),
                    'exact_set_rate':statistics.mean(r['exact_set'] for r in part),
                    'fallback_rate':statistics.mean(r['fallback_reason'] is not None for r in part)})
            part=[r for r in layer_rows if r['method']==method and r['scope']==scope]
            request_rows.append({'request_id':item['id'],'cohort':cohort,'method':method,'scope':scope,
                'events':sum(r['events'] for r in part),
                **{name:statistics.mean(r[name] for r in part) for name in ('recall_at6','exact_set_rate','fallback_rate')}})
    folder.mkdir(parents=True,exist_ok=True)
    with gzip.open(folder/'events.jsonl.gz','wt') as stream:
        for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    result={'request_rows':request_rows,'layer_rows':layer_rows}
    atomic_json(folder/'metrics.json',result)
    atomic_json(seal,{'passed':True,'identity':identity,'request_id':item['id'],'cohort':cohort,
        'events':len(rows),'native_baseline_checked':1600,'sealed_old_baseline_checked':references is not None,
        'outputs':{n:sha_file(folder/n) for n in ('events.jsonl.gz','metrics.json')}})
    return result


def worker(lease):
    import torch,numpy as np
    from .history_bitwidth_eval import source_context
    from .history_bitwidth_core import load_base
    from .history_bitwidth_codec import ValueBank,KeyBank
    from .retrieval_weight_core import History
    from .retrieval_weight_report import write_report
    torch.set_num_threads(1);guard=lambda:check_lease(lease)
    tested=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not tested.wasSuccessful() or tested.skipped:raise ValueError('Weightcore/report contracts failed')
    atomic_json(ROOT/'cpu_tests.json',{'passed':True,'tests':tested.testsRun,'sources':sources(),'at':now()})
    original,metadata,gate,module,provider,prior_binding=source_context()
    verified=load_base(BASE)
    if verified!=metadata:raise ValueError('CurrentCPUmetadata differs from originalkeyreceipt')
    manifest_path=TEMPORAL/'trace_manifest.json';seal=read_json(TEMPORAL/'collect_complete.json')
    if not seal.get('passed') or sha_file(manifest_path)!=seal['manifest_sha256']:raise ValueError('Existing100trace manifest changed')
    combined=read_json(manifest_path);items=combined['traces']
    if combined.get('model_revision')!='604d5664dddd88a0433dbae533b7fe9472482de0' or len(items)!=100:
        raise ValueError('PinnedDeepSeek100nativequeriesrequired')
    oldids={r['id'] for r in original['traces']};newids={r['id'] for r in items if r['origin']=='new50'}
    if len(oldids)!=50 or len(newids)!=50 or oldids&newids:raise ValueError('Old/new query identity overlap')
    oldgroups={r['document_group'] for r in items if r['id'] in oldids}
    if oldgroups&{r['document_group'] for r in items if r['id'] in newids}:raise ValueError('Old/new same-source group overlap')
    old_complete=read_json(OLD/'complete.json')
    if not old_complete.get('passed'):raise ValueError('Sealed8/32 reference missing')
    binding={'prior_binding':prior_binding,'base_complete_sha256':sha_file(BASE/'complete.json'),
        'old_v8_k32_complete_sha256':sha_file(OLD/'complete.json'),
        'temporal_manifest_sha256':sha_file(manifest_path),'temporal_collect_sha256':sha_file(TEMPORAL/'collect_complete.json'),
        'runtime':{'torch':str(torch.__version__),'numpy':str(np.__version__),'threads':torch.get_num_threads()}}
    identity=freeze(binding)
    for item in original['traces']:
        guard()
        if sha_file(item['trace_path'])!=item['trace_sha256']:raise ValueError('Originalhistorysourcechanged')
    values=ValueBank(original,8,guard);keys=KeyBank(BASE,32)
    history=History(values,keys,gate,module,metadata,provider)
    groups={r['id']:r['document_group'] for r in items}
    request_rows=[];layer_rows=[]
    for cohort,idset in (('old50',oldids),('new50',newids)):
        queries=sorted((r for r in items if r['id'] in idset),key=lambda r:r['id'])
        for index,item in enumerate(queries):
            guard();budget(2<<20)
            metrics=evaluate_request(history,item,groups,cohort,identity,old_complete,guard)
            request_rows+=metrics['request_rows'];layer_rows+=metrics['layer_rows']
            atomic_json(ROOT/'status.json',{'phase':cohort,'at':now(),'completed_requests':index+1,
                'total_requests':50,'identity':identity})
            print(json.dumps({'phase':cohort,'requests':index+1,'of':50}),flush=True)
    csv_file(ROOT/'per_request_metrics.csv',request_rows);csv_file(ROOT/'per_layer_request_metrics.csv',layer_rows)
    report=write_report(ROOT,request_rows,layer_rows,{'identity':identity,'binding':binding,
        'method':'singleaheadjointgammaonly','value_bits':8,'key_bits':32,
        'old50_native_reference_events':80000,'native_baseline_events':160000,
        'query_history_source':'old50 only; each query request has causal own online prefix',
        'new_collection':False,'GPU':False,'weight_search':False})
    if torch.cuda.is_initialized():raise RuntimeError('CPUweightedreplayinitializedCUDA')
    atomic_json(ROOT/'complete.json',{'passed':True,'identity':identity,'at':now(),
        'events_per_method':160000,'methods':METHODS,'queries':100,'report_outputs':report.get('outputs',{}),
        'request_metrics_sha256':sha_file(ROOT/'per_request_metrics.csv'),
        'layer_metrics_sha256':sha_file(ROOT/'per_layer_request_metrics.csv'),'GPU':False})
    atomic_json(ROOT/'status.json',{'phase':'complete','at':now(),'identity':identity,'automatic_resume':False})


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old=base.ROOT,base.EXECUTION,base.space;base.ROOT,base.EXECUTION,base.space=ROOT,EXECUTION,budget
    try:
        with base.guarded() as guard:yield guard
    finally:base.ROOT,base.EXECUTION,base.space=old


def run():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    budget(8<<20);before=sources()
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                'python3','-m','moe_am.retrieval_weight','run','--worker','--lease-path',str(monitor.path)]
            while True:
                try:
                    attempt=run_cpu_container(monitor,argv,label='retrieval-weight')
                    break
                except BusinessBusy:monitor.rearm()
    if before!=sources():raise ValueError('Weightcomparison source changed duringworker')
    atomic_json(ROOT/'release.json',{'passed':True,'at':now(),'attempt':str(attempt),
        'complete_sha256':sha_file(ROOT/'complete.json')})
    print(ROOT,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.command=='status':print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}))
    elif a.worker:worker(a.lease_path)
    else:run()
