"""Same 80 WildChat requests: sampled coarse1000 + FIFO64 versus LRU256.

Only missing native a0 is replayed.  Prediction math and trace readers remain
the original frozen implementations.  Guarded phases run sequentially.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import tempfile
import time
from unittest.mock import patch

from moe_am.common import atomic_json, check_lease, digest, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_lru256_v1')
EX = Path('/opt/moe/data/execution/deepseek_coarse1000_lru256_v1')
PREVIOUS = Path('/opt/moe/data/results/deepseek_coarse1000_sampled_v1')
PREVIOUS_UNIT = 'moe-am-sampled-coarse-20261117-v1.service'
RUN_LIMIT = 64 << 20


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def budget(additional=0):
    """Slow directory accounting is phase/request-level, never per read block."""
    from moe_am.gamma_gc_budget_guard_v1 import tree_bytes
    from moe_am import coarse_1000_layer1 as old
    shared = old._snapshot_shared_bytes()
    own = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent) - shared
    free = shutil.disk_usage('/opt/moe/data').free
    require(own + additional <= RUN_LIMIT, 'New experiment reached 64 MiB limit')
    require(total + additional <= 36 << 30, 'Global results reached 36 GiB')
    require(free - additional >= 20 << 30, '20 GiB disk reserve reached')
    return dict(own_bytes=own, global_bytes=total, free_bytes=free)


def save_json(path, value):
    budget(len(json.dumps(value).encode()) + 8192)
    atomic_json(path, value)


def status(phase, **kwargs):
    save_json(ROOT/'status.json', dict(phase=phase, updated_at=now(), **kwargs))
    print(phase, kwargs, flush=True)


def config():
    from moe_am import coarse1000_layer1_worker as old
    from coarse1000_sampled_v1 import selection_provider as selected
    selected.verify_selection_receipt(selected.read_config())
    files = sorted(Path(__file__).parent.glob('*.py'))
    pinned = [Path('/opt/moe/project/moe_am')/name for name in
        ('coarse1000_layer1_eval.py', 'fine_replacement_policy.py',
         'fine_sim_lru_state.py', 'coarse1000_layer1_supplement.py')]
    body = dict(schema='sampled-coarse1000-lru256-v1', seed=17,
        targets=list(range(1,27)), arms={'fifo64':64, 'lru256':256},
        revision=old.REVISION, requests=80, layers_equal=True, categories_equal=True,
        bootstrap_draws=2000, timing_requests=5, timing_rounds=3,
        timing_scope='CPU replay, not model decode or expert prefetch',
        selection_path=str(selected.RESULT/'selection.json'),
        selection_sha256=sha_file(selected.RESULT/'selection.json'),
        sampled_config_sha256=sha_file(PREVIOUS/'config.json'),
        validation_path=str(old.VALIDATION), validation_sha256=sha_file(old.VALIDATION),
        previous_cpu_sha256=sha_file(PREVIOUS/'validation/full/cpu_complete.json'),
        previous_gpu_sha256=sha_file(PREVIOUS/'validation/full/gpu_complete.json'),
        source_sha256={str(p.resolve()):sha_file(p) for p in files+pinned})
    path=ROOT/'config.json'
    value=dict(body, identity=digest(body))
    if path.exists():
        require(read_json(path)==value, 'Configuration/source changed')
    else:
        for source in files:
            target=EX/'source'/value['identity']/source.name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        save_json(path,value)
    return value


def request_rows():
    from moe_am import coarse1000_layer1_worker as old
    from coarse1000_validation_v2.producer import ordered_rows
    rows=ordered_rows(read_json(old.VALIDATION),mode='full')
    require(len(rows)==80 and len({x['id'] for x in rows})==80,'Expected original 80 requests')
    return rows


def stem(row):
    return hashlib.sha256(row['id'].encode()).hexdigest()[:24]


def expected_a0():
    proof=read_json(PREVIOUS/'validation/full/gpu_complete.json')
    return {r['request_id']:r['transient_a0_sha256'] for r in proof['completed']}


def read_a0(row, expected):
    import torch
    from safetensors.torch import load_file
    path=ROOT/'a0'/(stem(row)+'.safetensors'); receipt=path.with_suffix('.json')
    if not receipt.exists():
        return None
    proof=read_json(receipt)
    require(proof['request_id']==row['id'] and proof['source_trace_sha256']==row['trace_sha256']
            and proof['a0_sha256']==expected and sha_file(path)==proof['file_sha256'],
            'a0 source/receipt changed')
    value=load_file(str(path))['attention_a0']
    require(value.dtype==torch.bfloat16 and tuple(value.shape)==(row['n_decode'],2048), 'Invalid a0')
    require(hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()==expected,
            'a0 differs from preceding 80-request native replay')
    return value


def store_a0(row,value,expected,origin):
    import torch
    from safetensors.torch import save_file
    require(value.dtype==torch.bfloat16 and tuple(value.shape)==(row['n_decode'],2048),'Bad a0')
    actual=hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    require(actual==expected,'Native a0 SHA differs from previous run')
    path=ROOT/'a0'/(stem(row)+'.safetensors');path.parent.mkdir(parents=True,exist_ok=True)
    budget(value.numel()*2+16384)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.a0-');os.close(fd)
    try:
        save_file({'attention_a0':value.contiguous()},tmp)
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    save_json(path.with_suffix('.json'),dict(request_id=row['id'],source_trace_sha256=row['trace_sha256'],
        a0_sha256=actual,file_sha256=sha_file(path),origin=origin,revision=config()['revision']))


def capture_a0(lease):
    """Reuse two complete smoke sidecars; native-replay only the missing 78."""
    import torch
    from safetensors.torch import load_file
    from coarse1000_sampled_v1 import downstream
    from moe_am import coarse1000_layer1_worker as old
    from moe_am.coarse1000_layer1_supplement import replay_request
    cfg=config(); rows=request_rows(); expected=expected_a0(); missing=[];reused=0
    smoke=Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1/supplement/smoke_a0_audit')
    for row in rows:
        check_lease(lease)
        if read_a0(row,expected[row['id']]) is not None:
            continue
        path=smoke/(stem(row)+'.safetensors')
        if path.exists():
            data=load_file(str(path));value=data.get('attention_a0')
            require(value is not None,'Smoke a0 absent')
            store_a0(row,value,expected[row['id']],str(path));reused+=1
        else:
            missing.append(row)
    native=None
    if missing:
        def action(model,gate,memory):
            for i,row in enumerate(missing):
                check_lease(lease);memory();budget(512<<10)
                trace,metadata=old.source_request(row,'validation',lambda:check_lease(lease))
                out=replay_request(model,trace,metadata,gate,source_schema='wildchat_validation',lease=lease)
                store_a0(row,out['attention_a0'],expected[row['id']],'native saved-token replay')
                print('a0 ready',i+1,'/',len(missing),row['id'],flush=True)
                del out,trace,metadata
            return dict(requests_replayed=len(missing))
        with patch.object(downstream,'ROOT',ROOT):
            native=downstream.native_worker(lease,action,budget=budget)
    require(all(read_a0(r,expected[r['id']]) is not None for r in rows),'Incomplete a0 set')
    save_json(ROOT/'a0_complete.json',dict(passed=True,identity=cfg['identity'],requests=80,
        reused_smoke=reused,native=native,all_match_previous_native_sha=True))


def memory():
    out={}
    for name in ('status','smaps_rollup'):
        try:
            for line in Path('/proc/self',name).read_text().splitlines():
                key=line.split(':',1)[0]
                if key in ('VmRSS','VmHWM','Rss','Pss'):
                    out[name+'_'+key+'_bytes']=int(line.split()[1])*1024
        except OSError:
            pass
    return out


def write_csv(path,rows):
    text=io.StringIO();writer=csv.DictWriter(text,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    raw=text.getvalue().encode();budget(len(raw)+8192);path.parent.mkdir(parents=True,exist_ok=True)
    if path.name.endswith('.gz'):
        with gzip.open(path,'wb') as f:f.write(raw)
    else:
        path.write_bytes(raw)


def prior_layers():
    with gzip.open(PREVIOUS/'validation/full/by_request_layer.csv.gz','rt') as f:
        return {(x['request_id'],x['scope'],int(x['target_layer'])):x for x in csv.DictReader(f)
                if x['arm']=='candidate_fifo64'}


def evaluate_cpu(lease):
    import numpy as np
    import torch
    from coarse1000_sampled_v1 import downstream,selection_provider,validation_owner
    from moe_am import coarse_1000_layer1 as study,coarse1000_layer1_eval as core
    from moe_am.coarse1000_layer1_eval_worker import read_validation_trace,validation_supplement,CATEGORIES
    from moe_am.coarse_replay import context
    from .policy import ARMS,make_state,accuracy_request,quiet_replay
    torch.set_num_threads(1);require(not torch.cuda.is_initialized(),'CPU worker initialized CUDA')
    cfg=config();guard=lambda:check_lease(lease);guard();budget(2<<20)
    rows=request_rows();expected=expected_a0();previous=prior_layers();start=time.perf_counter()
    values_config=validation_owner.values_owner()
    all_layer=[];spans={a:[] for a in ARMS};fine_memory={};states={};predictors={}
    with downstream.load_banks(selection_provider,values_config['identity'],guard=guard,budget=budget,
            verify_owner=lambda:validation_owner.values_owner()['identity']==values_config['identity']) as assets:
        banks,build,validation,embedding_audit,embedding=assets
        arrays,coordinates,bank_meta=banks['candidate'];banks.pop('baseline',None)
        gate,module,provider=context(str(study.MODEL));setup_seconds=time.perf_counter()-start
        for arm in ARMS:
            states[arm]=make_state(arrays,coordinates,arm)
            predictors[arm]=core.Predictor26(states[arm],gate,module,provider)
        for index,row in enumerate(rows):
            guard();budget(2<<20);trace,_=read_validation_trace(row,guard=guard)
            a0=read_a0(row,expected[row['id']]);supp=validation_supplement(row,trace,embedding,attention_a0=a0,
                proof=dict(request_id=row['id'],source_trace_sha256=row['trace_sha256'],
                    model_revision=cfg['revision'],native_checks_passed=True))
            record={}
            for arm in ARMS:
                class AuditPredictor:
                    def __init__(self,base):self.base=base;self.state_hashes=[]
                    def predict(self,*args,**kwargs):
                        value=self.base.predict(*args,**kwargs)
                        self.state_hashes.append(hashlib.sha256(value['state'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
                        return value
                audit=AuditPredictor(predictors[arm])
                result=accuracy_request(states[arm],audit,row,trace,supp,guard=guard)
                require(len(audit.state_hashes)==len(result['events']),'State audit count differs')
                for event,state_hash in zip(result['events'],audit.state_hashes):event['state_sha256']=state_hash
                for v in result['by_layer']:
                    all_layer.append(dict(arm=arm,**v))
                    if arm=='fifo64':
                        p=previous[row['id'],v['scope'],v['target_layer']]
                        require(v['n_events']==int(p['n_events']) and all(
                            (v[k] is None and not p[k]) or (v[k] is not None and abs(v[k]-float(p[k]))<1e-14)
                            for k in ('recall_at_6','exact_match','fallback_rate')),
                            'FIFO64 failed to reproduce preceding request/layer results')
                spans[arm].extend(result['by_span']);record[arm]=result
                fine_memory[arm]=states[arm].memory_bytes()
            target=ROOT/'quality/requests'/(stem(row)+'.json.gz');target.parent.mkdir(parents=True,exist_ok=True)
            raw=json.dumps(record,separators=(',',':')).encode();budget(min(len(raw),2<<20))
            with gzip.open(target,'wb') as f:f.write(raw)
            print('accuracy',index+1,'/80',row['id'],flush=True)
            del trace,supp,a0,record,result
        write_csv(ROOT/'quality/by_request_layer.csv.gz',all_layer)
        write_csv(ROOT/'quality/by_request.csv.gz',[dict(arm=a,**v) for a in ARMS for v in spans[a]])
        paired=core.paired_bootstrap(spans['fifo64'],spans['lru256'],CATEGORIES,draws=2000,seed=17)
        write_csv(ROOT/'quality/paired.csv',paired)
        summary=[]
        for arm in ARMS:
            for scope in ('main','first_decode'):
                for span in ('layer1','layers2_26','layers1_26'):
                    group=[r for r in spans[arm] if r['scope']==scope and r['layer_span']==span and r['n_events']]
                    summary.append(dict(arm=arm,scope=scope,layer_span=span,requests=len(group),
                        n_events=sum(r['n_events'] for r in group),**{k:statistics.mean(
                            statistics.mean(r[k] for r in group if r['category']==c) for c in CATEGORIES)
                            for k in ('recall_at_6','exact_match','fallback_rate')}))
        write_csv(ROOT/'quality/summary.csv',summary)
        save_json(ROOT/'quality/complete.json',dict(passed=True,identity=cfg['identity'],
            fifo64_reproduced=True,requests=80,setup_seconds=setup_seconds,
            bank=bank_meta,states=fine_memory,memory=memory(),elapsed_seconds=time.perf_counter()-start))
        # Independent, untimed check of the quiet path on all 80 requests.
        # Formal timing below never constructs per-event diagnostic records.
        for arm in ARMS:
            state=make_state(arrays,coordinates,arm);predictor=core.Predictor26(state,gate,module,provider)
            for row in rows:
                guard();trace,_=read_validation_trace(row,guard=guard)
                supp=validation_supplement(row,trace,embedding,attention_a0=read_a0(row,expected[row['id']]),
                    proof=dict(request_id=row['id'],source_trace_sha256=row['trace_sha256'],
                               model_revision=cfg['revision'],native_checks_passed=True))
                result=quiet_replay(state,predictor,row,trace,supp,collect_timing=False,
                                    capture_events=True,capture_states=True)
                with gzip.open(ROOT/'quality/requests'/(stem(row)+'.json.gz'),'rt') as f:
                    reference=json.load(f)[arm]['events']
                require(len(result['events'])==len(reference) and all(
                    a['ids']==b['predicted_experts'] and a['candidate']==b['candidate']
                    and a['fallback_reason']==b['fallback_reason'] and
                    hashlib.sha256(a['state'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()==b['state_sha256']
                    for a,b in zip(result['events'],reference)),
                    'Quiet path changed candidate/IDs/fallback/BF16 state')
                del trace,supp,result,reference
            del state,predictor;gc.collect()
        save_json(ROOT/'quiet_equivalence.json',dict(passed=True,requests=80,arms=list(ARMS),
            candidate_ids_fallback_equal=True,events_per_arm=sum(r['n_decode']*26 for r in rows)))
        # Timing replays the complete preceding stream to restore the exact
        # request prefix, then benchmarks fixed 5 requests. Each arm is isolated.
        chosen=random.Random(17).sample(sorted(r['id'] for r in rows),5)
        save_json(ROOT/'timing/requests.json',dict(seed=17,request_ids=chosen,rounds=3,warmup_tokens=8))
        del states,predictors;gc.collect();trials=[];timing_events=[]
        for round_no in range(3):
            arm_order=ARMS if round_no%2==0 else tuple(reversed(ARMS))
            for arm in arm_order:
                state=make_state(arrays,coordinates,arm);predictor=core.Predictor26(state,gate,module,provider)
                first=rows[0];trace,_=read_validation_trace(first,guard=guard)
                supp=validation_supplement(first,trace,embedding,attention_a0=read_a0(first,expected[first['id']]),
                    proof=dict(request_id=first['id'],source_trace_sha256=first['trace_sha256'],
                               model_revision=cfg['revision'],native_checks_passed=True))
                short=lambda data:{k:(v[:8] if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==first['n_decode'] else v)
                                   for k,v in data.items()}
                quiet_replay(state,predictor,dict(first,n_decode=min(8,first['n_decode'])),short(trace),short(supp),collect_timing=False)
                del state,predictor,trace,supp;gc.collect()
                state=make_state(arrays,coordinates,arm);predictor=core.Predictor26(state,gate,module,provider)
                for row in rows:
                    guard();trace,_=read_validation_trace(row,guard=guard)
                    supp=validation_supplement(row,trace,embedding,attention_a0=read_a0(row,expected[row['id']]),
                        proof=dict(request_id=row['id'],source_trace_sha256=row['trace_sha256'],
                                   model_revision=cfg['revision'],native_checks_passed=True))
                    measured=row['id'] in chosen
                    result=quiet_replay(state,predictor,row,trace,supp,collect_timing=measured,
                                        capture_events=False)
                    if measured:
                        ns=[v[2] for v in result['prediction_ns']]
                        tokens=[v[1] for v in result['token_ns']]
                        trials.append(dict(arm=arm,round=round_no,request_id=row['id'],decode_steps=len(tokens),
                            prediction_mean_us=float(np.mean(ns))/1000,prediction_p50_us=float(np.percentile(ns,50))/1000,
                            prediction_p95_us=float(np.percentile(ns,95))/1000,
                            token_mean_ms=float(np.mean(tokens))/1e6,
                            commit_mean_ms=float(np.mean([v[2] for v in result['token_ns']]))/1e6,
                            request_replay_ms=result['request_wall_ns']/1e6))
                        timing_events.extend(dict(arm=arm,round=round_no,request_id=row['id'],decode_step=i//26,
                            target_layer=i%26+1,prediction_us=t/1000) for i,t in enumerate(ns))
                        print('timing',arm,round_no,row['id'],flush=True)
                    del trace,supp,result
                del state,predictor;gc.collect()
        write_csv(ROOT/'timing/trials.csv',trials);write_csv(ROOT/'timing/events.csv.gz',timing_events)
        save_json(ROOT/'timing/complete.json',dict(passed=True,identity=cfg['identity'],trials=len(trials),
            selected_requests=chosen,rounds=3,quiet_candidates_ids_equal=True,memory=memory(),
            cpu_cuda_initialized=torch.cuda.is_initialized()))
    require(not torch.cuda.is_initialized(),'CPU benchmark unexpectedly initialized CUDA')
    save_json(ROOT/'cpu_complete.json',dict(passed=True,identity=cfg['identity'],requests=80,
        cpu_cuda_initialized=False,elapsed_seconds=time.perf_counter()-start))


def guarded_phase(action,gpu):
    from coarse1000_sampled_v1 import runtime
    with patch.object(runtime,'ROOT',ROOT),patch.object(runtime,'EXECUTION',EX),patch.object(runtime,'budget',budget):
        call=runtime.run_gpu if gpu else runtime.run_cpu
        return call(lambda lease:['env','OMP_NUM_THREADS='+('4' if gpu else '1'),
            'MKL_NUM_THREADS='+('4' if gpu else '1'),'OPENBLAS_NUM_THREADS='+('4' if gpu else '1'),
            *([] if gpu else ['CUDA_VISIBLE_DEVICES=']), 'python3','-B','-m','coarse1000_lru256_v1',
            action,'--lease',lease],label='lru256-'+action)


def contracts(lease):
    import unittest
    import torch
    torch.set_num_threads(1)
    test=unittest.defaultTestLoader.loadTestsFromName('coarse1000_lru256_v1.test_policy')
    result=unittest.TextTestRunner(verbosity=2).run(test)
    require(result.testsRun>=7 and not result.errors and not result.failures and not result.skipped,
            'Policy contracts failed or skipped')
    require(not torch.cuda.is_initialized(),'CPU contracts initialized CUDA')
    check_lease(lease)
    save_json(ROOT/'contracts.json',dict(passed=True,identity=config()['identity'],tests=result.testsRun,
                                       cuda_initialized=False))


def report():
    with (ROOT/'quality/summary.csv').open() as f:rows=list(csv.DictReader(f))
    with (ROOT/'quality/paired.csv').open() as f:paired=list(csv.DictReader(f))
    with (ROOT/'timing/trials.csv').open() as f:trials=list(csv.DictReader(f))
    q=read_json(ROOT/'quality/complete.json')
    text=['# 1000条抽样粗库：FIFO64与LRU256\n',
        '固定同一80条WildChat请求、八类交替顺序、物理第1–26层；主集排除首decode。',
        '两组共用相同粗库、查询、gamma-only数值路径；仅细库容量和替换策略改变。',
        'LRU在细库记录被某层检索选中时刷新；只提交完成的真实Token，跨请求保留。',
        '本轮同时改变容量和策略，结果不能单独归因于LRU。80题为已使用过的开发验证集。\n',
        '|方案|Recall@6|完整命中|预测均值 μs|每Token回放 ms|细库数值 MB|',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ('fifo64','lru256'):
        v=next(r for r in rows if r['arm']==arm and r['scope']=='main' and r['layer_span']=='layers1_26')
        byreq={}
        for t in trials:
            if t['arm']==arm:byreq.setdefault(t['request_id'],[]).append(t)
        avg=lambda key:statistics.mean(statistics.mean(float(t[key]) for t in ts) for ts in byreq.values())
        text.append(f"|{arm}|{float(v['recall_at_6'])*100:.4f}%|{float(v['exact_match'])*100:.4f}%|"
            f"{avg('prediction_mean_us'):.3f}|{avg('token_mean_ms'):.3f}|{q['states'][arm]['fine_preallocated_payload_bytes']/1e6:.3f}|")
    text+=['\nLRU256−FIFO64，请求级类别分层bootstrap 2000次，seed17：']
    for r in paired:
        if r['scope']=='main' and r['layer_span']=='layers1_26':
            text.append(f"- {r['metric']}：{float(r['difference'])*100:+.4f}个百分点，95%区间"
                f"[{float(r['ci95_low'])*100:+.4f}, {float(r['ci95_high'])*100:+.4f}]。")
    text+=['\n时间为CPU预测器离线回放，包含真实分支维护和在线提交；不是实际decode、专家搬运或吞吐。',
        'FIFO64逐请求逐层复现上一轮结果；计时路径单独核对候选、回退和CPU专家ID。',
        '首层a0按已保存Token补算并匹配上轮原生SHA；本轮不重新生成测试题或轨迹。',
        '\n复现：`python3 -m coarse1000_lru256_v1 run`；只读状态：`python3 -m coarse1000_lru256_v1 status`。']
    budget(65536);(ROOT/'report').mkdir(parents=True,exist_ok=True)
    path=ROOT/'report/RESULTS.zh.md';path.write_text('\n\n'.join(text)+'\n')
    save_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],report_sha256=sha_file(path),
        cpu_sha256=sha_file(ROOT/'cpu_complete.json'),finished_at=now(),budget=budget()))


def run():
    import fcntl
    EX.mkdir(parents=True,exist_ok=True)
    with (EX/'controller.lock').open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);cfg=config()
        if (ROOT/'complete.json').exists():
            done=read_json(ROOT/'complete.json')
            require(done.get('passed') is True and done.get('identity')==cfg['identity']
                    and done['report_sha256']==sha_file(ROOT/'report/RESULTS.zh.md')
                    and done['cpu_sha256']==sha_file(ROOT/'cpu_complete.json'), 'Invalid completed receipt')
            print('already completed',flush=True);return
        if not (ROOT/'contracts_owner.json').exists():
            status('cpu_contracts');attempt=guarded_phase('worker-contracts',False)
            save_json(ROOT/'contracts_owner.json',dict(attempt=str(attempt),completed_at=now()))
        # Do not disturb the preceding healthy controller or its CPU report.
        while subprocess.check_output(['systemctl','show',PREVIOUS_UNIT,'-p','ActiveState','--value'],text=True).strip() in ('active','activating'):
            status('waiting_previous_controller');time.sleep(15)
        if not (ROOT/'a0_owner.json').exists():
            status('native_a0_supplement');attempt=guarded_phase('worker-a0',True)
            save_json(ROOT/'a0_owner.json',dict(attempt=str(attempt),completed_at=now()))
        if not (ROOT/'cpu_owner.json').exists():
            status('accuracy_and_cpu_timing');attempt=guarded_phase('worker-cpu',False)
            save_json(ROOT/'cpu_owner.json',dict(attempt=str(attempt),completed_at=now()))
        status('report');report();status('completed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('run','status','worker-a0','worker-cpu','worker-contracts'));p.add_argument('--lease')
    args=p.parse_args()
    if args.action=='status':print((ROOT/'status.json').read_text() if (ROOT/'status.json').exists() else 'not started')
    elif args.action=='run':run()
    else:
        require(args.lease,'Resource lease is required');check_lease(args.lease)
        {'worker-a0':capture_a0,'worker-cpu':evaluate_cpu,'worker-contracts':contracts}[args.action](args.lease)
