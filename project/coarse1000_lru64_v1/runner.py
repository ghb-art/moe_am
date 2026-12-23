"""Equal-capacity FIFO64/LRU64 comparison using the saved 80-request replay."""
from __future__ import annotations
import argparse,csv,gc,gzip,hashlib,io,json,os
from pathlib import Path
import random,shutil,statistics,tempfile,time,unittest
from unittest.mock import patch
from moe_am.common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_coarse1000_lru64_v1')
EX=Path('/opt/moe/data/execution/deepseek_coarse1000_lru64_v1')
PRIOR=Path('/opt/moe/data/results/deepseek_coarse1000_lru256_v1')
RUN_LIMIT=32<<20


def need(ok,why):
    if not ok:raise RuntimeError(why)


def budget(extra=0):
    from moe_am.gamma_gc_budget_guard_v1 import tree_bytes
    from moe_am import coarse_1000_layer1 as old
    shared=old._snapshot_shared_bytes();own=tree_bytes(ROOT)+tree_bytes(EX)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)-shared
    free=shutil.disk_usage('/opt/moe/data').free
    need(own+extra<=RUN_LIMIT,'New result budget exceeded')
    need(total+extra<=36<<30 and free-extra>=20<<30,'Global budget/disk reserve exceeded')
    return dict(own_bytes=own,global_bytes=total,free_bytes=free)


def save(path,value):
    budget(len(json.dumps(value).encode())+8192);atomic_json(path,value)


def status(phase,**detail):
    save(ROOT/'status.json',dict(phase=phase,updated_at=now(),**detail));print(phase,detail,flush=True)


def configuration():
    from coarse1000_sampled_v1 import selection_provider
    from coarse1000_lru256_v1.runner import request_rows
    sources=list(sorted(Path(__file__).parent.glob('*.py')))+[
        Path('/opt/moe/project/coarse1000_lru256_v1/policy.py'),
        Path('/opt/moe/project/coarse1000_lru256_v1/runner.py'),
        Path('/opt/moe/project/moe_am/coarse1000_layer1_eval.py'),
        Path('/opt/moe/project/moe_am/fine_sim_lru_state.py'),
        Path('/opt/moe/project/moe_am/fine_replacement_policy.py')]
    old=read_json(PRIOR/'complete.json')
    need(old.get('passed') is True and old['cpu_sha256']==sha_file(PRIOR/'cpu_complete.json'),
         'Preceding completed replay differs')
    selection_provider.verify_selection_receipt(selection_provider.read_config())
    body=dict(schema='sampled-coarse1000-fifo64-lru64-v1',seed=17,
        arms={'fifo64':64,'lru64':64},layers=list(range(1,27)),requests=80,
        order=[r['id'] for r in request_rows()],coarse_records=1000,
        selection_sha256=sha_file(selection_provider.RESULT/'selection.json'),
        prior_complete_sha256=sha_file(PRIOR/'complete.json'),
        prior_a0_sha256=sha_file(PRIOR/'a0_complete.json'),
        prior_summary_sha256=sha_file(PRIOR/'quality/by_request_layer.csv.gz'),
        sources={str(p.resolve()):sha_file(p) for p in sources},
        precision='native BF16 values; FP32 keys; original CPU gamma-only Gate',
        benchmark_requests=5,benchmark_rounds=3,warmup_decode=8,bootstrap=2000,
        coarse_is_readonly=True,requires_gpu=False)
    cfg=dict(body,identity=digest(body));path=ROOT/'config.json'
    if path.exists():need(read_json(path)==cfg,'Frozen configuration changed')
    else:
        budget(131072)
        for source in sources:
            target=EX/'source'/cfg['identity']/source.relative_to('/opt/moe/project')
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        save(path,cfg)
    return cfg


def write_csv(path,rows):
    out=io.StringIO();writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    raw=out.getvalue().encode();budget(len(raw)+8192);path.parent.mkdir(parents=True,exist_ok=True)
    if path.name.endswith('.gz'):
        with gzip.open(path,'wb') as f:f.write(raw)
    else:path.write_bytes(raw)


def inputs(row,embedding,guard):
    from coarse1000_lru256_v1.runner import read_a0,expected_a0
    from moe_am.coarse1000_layer1_eval_worker import read_validation_trace,validation_supplement
    trace,_=read_validation_trace(row,guard=guard)
    a0=read_a0(row,expected_a0()[row['id']]);need(a0 is not None,'Previously saved a0 is missing')
    supp=validation_supplement(row,trace,embedding,attention_a0=a0,proof=dict(
        request_id=row['id'],source_trace_sha256=row['trace_sha256'],
        model_revision='604d5664dddd88a0433dbae533b7fe9472482de0',native_checks_passed=True))
    return trace,supp


def worker(lease):
    import numpy as np
    import torch
    from . import policy
    from coarse1000_lru256_v1.runner import request_rows,memory
    from coarse1000_sampled_v1 import downstream,selection_provider,validation_owner
    from moe_am import coarse_1000_layer1 as study,coarse1000_layer1_eval as core
    from moe_am.coarse1000_layer1_eval_worker import CATEGORIES
    from moe_am.coarse_replay import context
    torch.set_num_threads(1);need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized(),
                                 'Expected a CPU-only worker')
    cfg=configuration();guard=lambda:check_lease(lease);guard();start=time.perf_counter()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(
        'coarse1000_lru64_v1.test_policy'))
    need(tests.testsRun>=4 and not tests.failures and not tests.errors and not tests.skipped,'Contracts failed/skipped')
    save(ROOT/'contracts.json',dict(passed=True,tests=tests.testsRun,cuda_initialized=False))
    rows=request_rows();value_cfg=validation_owner.values_owner()
    with gzip.open(PRIOR/'quality/by_request_layer.csv.gz','rt') as f:
        previous={(r['request_id'],r['scope'],int(r['target_layer'])):r for r in csv.DictReader(f) if r['arm']=='fifo64'}
    with downstream.load_banks(selection_provider,value_cfg['identity'],guard=guard,budget=budget,
        verify_owner=lambda:validation_owner.values_owner()['identity']==value_cfg['identity']) as assets:
        banks,build,validation,embed_audit,embedding=assets
        arrays,coords,meta=banks['candidate'];banks.pop('baseline',None)
        gate,module,provider=context(str(study.MODEL));setup=time.perf_counter()-start
        states={a:policy.make_state(arrays,coords,a) for a in policy.ARMS}
        predictors={a:core.Predictor26(states[a],gate,module,provider) for a in policy.ARMS}
        layer=[];span={a:[] for a in policy.ARMS};mem={}
        for index,row in enumerate(rows):
            guard();budget(2<<20);trace,supp=inputs(row,embedding,guard);record={}
            for arm in policy.ARMS:
                class Audited:
                    def __init__(self,base):self.base=base;self.hashes=[]
                    def predict(self,*args,**kwargs):
                        value=self.base.predict(*args,**kwargs)
                        self.hashes.append(hashlib.sha256(value['state'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
                        return value
                audit=Audited(predictors[arm]);result=policy.accuracy_request(states[arm],audit,row,trace,supp,guard=guard)
                for e,h in zip(result['events'],audit.hashes,strict=True):e['state_sha256']=h
                for v in result['by_layer']:
                    layer.append(dict(arm=arm,**v))
                    if arm=='fifo64':
                        old=previous[row['id'],v['scope'],v['target_layer']]
                        need(v['n_events']==int(old['n_events']) and all(
                            (v[k] is None and not old[k]) or (v[k] is not None and abs(v[k]-float(old[k]))<1e-14)
                            for k in ('recall_at_6','exact_match','fallback_rate')),'FIFO64 prior result mismatch')
                span[arm].extend(result['by_span']);record[arm]=result;mem[arm]=states[arm].memory_bytes()
            path=ROOT/'quality/requests'/(hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz')
            path.parent.mkdir(parents=True,exist_ok=True)
            with gzip.open(path,'wt') as f:json.dump(record,f,separators=(',',':'))
            print('accuracy',index+1,'/80',row['id'],flush=True);del trace,supp,result,record
        write_csv(ROOT/'quality/by_request_layer.csv.gz',layer)
        write_csv(ROOT/'quality/by_request.csv.gz',[dict(arm=a,**r) for a in policy.ARMS for r in span[a]])
        summary=[]
        for a in policy.ARMS:
            for scope in ('main','first_decode'):
                for s in ('layer1','layers2_26','layers1_26'):
                    part=[r for r in span[a] if r['scope']==scope and r['layer_span']==s and r['n_events']]
                    summary.append(dict(arm=a,scope=scope,layer_span=s,requests=len(part),n_events=sum(r['n_events'] for r in part),
                        **{k:statistics.mean(statistics.mean(r[k] for r in part if r['category']==c) for c in CATEGORIES)
                           for k in ('recall_at_6','exact_match','fallback_rate')}))
        write_csv(ROOT/'quality/summary.csv',summary)
        write_csv(ROOT/'quality/paired.csv',core.paired_bootstrap(span['fifo64'],span['lru64'],CATEGORIES,draws=2000,seed=17))
        save(ROOT/'quality/complete.json',dict(passed=True,identity=cfg['identity'],requests=80,states=mem,
            bank=meta,fifo64_reproduced=True,setup_seconds=setup,memory=memory()))
        del states,predictors;gc.collect()
        # Verify quiet execution independently, excluding all audits from timing.
        for arm in policy.ARMS:
            state=policy.make_state(arrays,coords,arm);predictor=core.Predictor26(state,gate,module,provider)
            for row in rows:
                guard();trace,supp=inputs(row,embedding,guard)
                quiet=policy.quiet_replay(state,predictor,row,trace,supp,collect_timing=False,capture_events=True,capture_states=True)
                path=ROOT/'quality/requests'/(hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz')
                with gzip.open(path,'rt') as f:ref=json.load(f)[arm]['events']
                need(len(ref)==len(quiet['events']) and all(a['ids']==b['predicted_experts']
                    and a['candidate']==b['candidate'] and a['fallback_reason']==b['fallback_reason']
                    and hashlib.sha256(a['state'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()==b['state_sha256']
                    for a,b in zip(quiet['events'],ref)),'Quiet candidate/BF16 state/ID mismatch')
                del trace,supp,quiet,ref
            del state,predictor;gc.collect()
        save(ROOT/'quiet_equivalence.json',dict(passed=True,requests=80,events_per_arm=sum(r['n_decode']*26 for r in rows),
            candidates_states_ids_equal=True))
        chosen=read_json(PRIOR/'timing/requests.json')['request_ids']
        save(ROOT/'timing/requests.json',dict(request_ids=chosen,rounds=3,warmup_decode=8,seed=17))
        trials=[];events=[]
        for round_no in range(3):
            for arm in (policy.ARMS if round_no%2==0 else tuple(reversed(policy.ARMS))):
                state=policy.make_state(arrays,coords,arm);predictor=core.Predictor26(state,gate,module,provider)
                row=rows[0];trace,supp=inputs(row,embedding,guard)
                short=lambda d:{k:(v[:8] if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==row['n_decode'] else v) for k,v in d.items()}
                policy.quiet_replay(state,predictor,dict(row,n_decode=min(8,row['n_decode'])),short(trace),short(supp),collect_timing=False)
                del state,predictor,trace,supp;gc.collect()
                state=policy.make_state(arrays,coords,arm);predictor=core.Predictor26(state,gate,module,provider)
                for row in rows:
                    guard();trace,supp=inputs(row,embedding,guard);measured=row['id'] in chosen
                    result=policy.quiet_replay(state,predictor,row,trace,supp,collect_timing=measured)
                    if measured:
                        p=[r[2] for r in result['prediction_ns']];t=[r[1] for r in result['token_ns']]
                        trials.append(dict(arm=arm,round=round_no,request_id=row['id'],decode_steps=len(t),
                            prediction_mean_us=float(np.mean(p))/1000,prediction_p50_us=float(np.percentile(p,50))/1000,
                            prediction_p95_us=float(np.percentile(p,95))/1000,token_mean_ms=float(np.mean(t))/1e6,
                            commit_mean_ms=float(np.mean([r[2] for r in result['token_ns']]))/1e6,
                            request_replay_ms=result['request_wall_ns']/1e6))
                        events.extend(dict(arm=arm,round=round_no,request_id=row['id'],decode_step=s,target_layer=l,prediction_us=ns/1000)
                                      for s,l,ns in result['prediction_ns'])
                        print('timing',arm,round_no,row['id'],flush=True)
                    del trace,supp,result
                del state,predictor;gc.collect()
        write_csv(ROOT/'timing/trials.csv',trials);write_csv(ROOT/'timing/events.csv.gz',events)
        save(ROOT/'timing/complete.json',dict(passed=True,trials=len(trials),requests=chosen,rounds=3,memory=memory()))
    need(not torch.cuda.is_initialized(),'CPU study initialized CUDA')
    save(ROOT/'worker_complete.json',dict(passed=True,identity=cfg['identity'],cuda_initialized=False,
        elapsed_seconds=time.perf_counter()-start,memory=memory()))


def run():
    import fcntl
    from coarse1000_sampled_v1 import runtime
    from .report import render
    EX.mkdir(parents=True,exist_ok=True)
    with (EX/'controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cfg=configuration()
        if (ROOT/'complete.json').exists():print('already completed');return
        status('cpu_accuracy_and_timing')
        with patch.object(runtime,'ROOT',ROOT),patch.object(runtime,'EXECUTION',EX),patch.object(runtime,'budget',budget):
            attempt=runtime.run_cpu(lambda lease:['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-B','-m','coarse1000_lru64_v1',
                'worker','--lease',lease],label='fifo64-lru64')
        need(read_json(ROOT/'worker_complete.json')['identity']==cfg['identity'],'Worker identity mismatch')
        save(ROOT/'owner.json',dict(attempt=str(attempt),finished_at=now()))
        status('report');budget(131072);render(ROOT)
        save(ROOT/'complete.json',dict(passed=True,identity=cfg['identity'],finished_at=now(),
            report_sha256=sha_file(ROOT/'report/RESULTS.zh.md'),worker_sha256=sha_file(ROOT/'worker_complete.json'),budget=budget()))
        status('completed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('run','worker','status'));p.add_argument('--lease')
    a=p.parse_args()
    if a.action=='run':run()
    elif a.action=='worker':need(a.lease,'Lease required');worker(a.lease)
    else:print((ROOT/'status.json').read_text() if (ROOT/'status.json').exists() else 'not started')
