"""Three causal expert-cache candidates against per-layer LRU on real routes.

CPU-only logical counterfactual: fixed 256 expert slots, cold per request,
native decode IDs only, no prefill, no prefetch, no CUDA or model execution.
Each completed request is atomically committed.  No work starts on import.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import shutil
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from .common import atomic_json, check_lease, digest, now, read_json, sha_file

PROJECT = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_expert_cache_trace_v1')
EX = Path('/opt/moe/data/execution/deepseek_expert_cache_trace_v1')
SOURCE_MANIFEST = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1/request_manifest.json')
MODEL = PROJECT/'models/DeepSeek-V2-Lite-604d5664'
CAP = 80 << 20
TOTAL_CAP = 36 << 30
DISK_RESERVE = 20 << 30
SEED = 17
DRAW_COUNT = 2000
POLICIES = ('lru', 'recent', 'online_transition', 'trained_transition')
CATEGORIES = ('chat', 'code', 'knowledge', 'math', 'planning', 'summary', 'translation', 'writing')
SOURCES = ('moe_am/trajectory_cache_controller.py', 'moe_am/trajectory_expert_cache_sim.py',
           'moe_am/expert_trace_data.py', 'tests/test_trajectory_cache_controller.py',
           'tests/test_trajectory_expert_cache_sim.py', 'tests/test_expert_trace_data.py',
           'moe_am/common.py', 'moe_am/cpu_fast_pipeline.py', 'moe_am/cpu_incremental_cpu_guard.py',
           'moe_am/c4_guarded_docker_v1.py', 'moe_am/gamma_gc_budget_guard_v1.py')
STAGES = ('smoke', 'extract', 'explore', 'audit', 'lock', 'confirm', 'report')


def require(value, message):
    if not value:
        raise ValueError(message)


def sources():
    return {name: sha_file(PROJECT/name) for name in SOURCES}


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Invalid budget reservation')
    own=tree_bytes(ROOT)+tree_bytes(EX)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage(ROOT if ROOT.exists() else ROOT.parent).free
    if own+additional>CAP or total+additional>TOTAL_CAP or free-additional<DISK_RESERVE:
        raise RuntimeError('Trajectory-cache result or disk reserve exceeded')
    return {'new_bytes':own,'global_bytes':total,'free_bytes':free}


def init():
    """Freeze source and model/trace identity, without loading a model or GPU."""
    from . import expert_trace_data as data
    budget(4 << 20)
    require(sha_file(SOURCE_MANIFEST)==data.MANIFEST_SHA256, 'Sealed trace manifest changed')
    ROOT.mkdir(parents=True,exist_ok=True); EX.mkdir(parents=True,exist_ok=True)
    identity={'schema':'trajectory-cache-campaign-v1', 'seed':SEED, 'source_manifest':str(SOURCE_MANIFEST),
              'source_manifest_sha256':data.MANIFEST_SHA256, 'model_revision':data.REVISION,
              'sources':sources(), 'categories':list(CATEGORIES), 'training_per_category':36,
              'exploration_per_category':9, 'confirmation_per_category':5,
              'policies':list(POLICIES), 'slot_counts':{str(i):10 if i<=22 else 9 for i in range(1,27)},
              'recent_window':8, 'bootstrap_request_draws':DRAW_COUNT, 'cold_each_request':True,
              'native_batch_protection':True, 'prefill':False, 'prefetch':False, 'cuda':False,
              'result_limit_bytes':CAP, 'global_limit_bytes':TOTAL_CAP, 'disk_reserve_bytes':DISK_RESERVE}
    identity['identity']=digest(identity)
    path=EX/'plan.json'
    if path.exists():
        require(read_json(path)==identity,'Existing campaign plan is immutable')
    else:
        atomic_json(path,identity)
    return identity


def verify_plan():
    value=read_json(EX/'plan.json'); raw={k:v for k,v in value.items() if k!='identity'}
    require(digest(raw)==value['identity'] and value['sources']==sources()
            and sha_file(SOURCE_MANIFEST)==value['source_manifest_sha256'],
            'Campaign identity, source code, or manifest changed')
    return value


def read_routes(path, expected_count=400):
    from . import expert_trace_data as data
    rows=[]
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            item=json.loads(line)
            require(item['model_revision']==data.REVISION and item['physical_layers']==list(range(1,27))
                    and item['decode_steps']==list(range(item['n_decode']))
                    and len(item['expert_ids'])==item['n_decode'], 'Invalid route record')
            steps=[]
            for token in item['expert_ids']:
                require(len(token)==26,'Missing physical MoE layer')
                steps.append({i+1:ids for i,ids in enumerate(token)})
            rows.append({'request_id':item['id'],'document_group':item['document_group'],
                         'category':item['category'],'analysis_split':item['analysis_split'],
                         'n_decode':item['n_decode'],'steps':steps})
    require(len(rows)==expected_count and Counter(x['category'] for x in rows)=={k:50 for k in CATEGORIES},
            '400 records with eight balanced categories are required')
    for key in ('request_id','document_group'):
        require(len({r[key] for r in rows})==len(rows),'Duplicated identity: '+key)
    return rows


def partition(rows, *, seed=SEED, train_per=36, explore_per=9, confirm_per=5):
    """Split prior-used and newly collected requests without group leakage."""
    rng=random.Random(seed);parts={'train':[],'explore':[],'confirm':[]}
    for category in CATEGORIES:
        old=sorted((r for r in rows if r['category']==category and
                    r['analysis_split']=='explore_previously_used360'),key=lambda x:x['request_id'])
        fresh=sorted((r for r in rows if r['category']==category and
                      r['analysis_split']=='confirm_fresh40'),key=lambda x:x['request_id'])
        require(len(old)==train_per+explore_per and len(fresh)==confirm_per,'Split category coverage differs')
        rng.shuffle(old);rng.shuffle(fresh)
        parts['train']+=old[:train_per];parts['explore']+=old[train_per:];parts['confirm']+=fresh
    # Every phase cycles through all eight categories; per-category request
    # order and the common cycle are seeded, without class-blocked execution.
    for key in parts:
        grouped={c:[r for r in parts[key] if r['category']==c] for c in CATEGORIES}
        for value in grouped.values():rng.shuffle(value)
        cycle=list(CATEGORIES);rng.shuffle(cycle)
        sizes={len(value) for value in grouped.values()}
        require(len(sizes)==1,'Unbalanced split cannot be interleaved')
        parts[key]=[grouped[c][i] for i in range(next(iter(sizes))) for c in cycle]
    for field in ('request_id','document_group'):
        sets=[{x[field] for x in parts[k]} for k in ('train','explore','confirm')]
        require(all(not sets[i]&sets[j] for i in range(3) for j in range(i)), 'Split identity leakage')
    return parts


def identity_rows(rows):
    return [{'request_id':r['request_id'],'document_group':r['document_group'],
             'category':r['category'],'n_decode':r['n_decode']} for r in rows]


def _csv(path,rows):
    rows=list(rows);require(bool(rows),'No rows to publish')
    path.parent.mkdir(parents=True,exist_ok=True)
    import io
    memory=io.StringIO(newline='')
    fields=sorted(rows[0]);require(all(set(row)==set(fields) for row in rows),'CSV field sets differ')
    writer=csv.DictWriter(memory,fieldnames=fields,extrasaction='raise')
    writer.writeheader();writer.writerows(rows)
    contents=memory.getvalue().encode('utf-8')
    if path.exists():
        require(path.read_bytes()==contents,'Existing completed table differs')
        return
    # Tables are derived after all per-request receipts; interrupted files have
    # their own temporary name and are never mistaken for completed output.
    import os,tempfile
    fd,name=tempfile.mkstemp(prefix='.partial-',dir=path.parent);tmp=Path(name)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(contents);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def _request_file(phase,row):
    import hashlib
    name=hashlib.sha256(row['request_id'].encode()).hexdigest()[:24]
    return ROOT/phase/'requests'/(name+'.json')


def _mean(xs):
    xs=[float(x) for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def _category_equal(rows,field):
    grouped=defaultdict(list)
    for row in rows:
        if row.get(field) is not None:grouped[row['category']].append(row[field])
    require(set(grouped)==set(CATEGORIES),'No valid request in at least one category')
    return statistics.mean(statistics.mean(grouped[c]) for c in CATEGORIES)


def paired(left,right,field,*,ratio=False,seed=SEED,draws=DRAW_COUNT):
    """Bootstrap whole matched requests within their predefined categories."""
    left={r['request_id']:r for r in left if r.get(field) is not None}
    right={r['request_id']:r for r in right if r.get(field) is not None}
    require(set(left)==set(right) and bool(left),'Missing paired requests')
    groups=defaultdict(list)
    for rid in sorted(left):
        a,b=left[rid],right[rid]
        require(a['category']==b['category'],'Pair category changed')
        groups[a['category']].append((float(a[field]),float(b[field])))
    require(set(groups)==set(CATEGORIES),'Incomplete category coverage')
    def calc(g):
        a=statistics.mean(statistics.mean(x for x,y in g[c]) for c in CATEGORIES)
        b=statistics.mean(statistics.mean(y for x,y in g[c]) for c in CATEGORIES)
        if ratio:
            require(a>0,'Zero baseline in ratio');return b/a-1
        return b-a
    observed=calc(groups);rng=random.Random(seed);samples=[]
    for _ in range(draws):
        sampled={c:[groups[c][rng.randrange(len(groups[c]))] for _ in groups[c]] for c in CATEGORIES}
        samples.append(calc(sampled))
    samples.sort()
    def quantile(q):
        x=(len(samples)-1)*q;i=int(x);j=min(i+1,len(samples)-1)
        return samples[i]+(samples[j]-samples[i])*(x-i)
    return {'difference':observed,'ci95':[quantile(.025),quantile(.975)],'draws':draws,
            'paired_requests':len(left),'sampling':'whole requests stratified by category',
            'unit':'relative change' if ratio else 'candidate minus LRU'}


def aggregate(records):
    req=[row for rec in records for row in rec['request_rows']]
    layers=[row for rec in records for row in rec['layer_rows']]
    metrics=('hit_rate','all_six_ready_rate','hits','misses','evictions',
             'victim_management_us_per_decode_token','history_update_us_per_decode_token')
    summary=[]; comparisons={}
    for scope in ('main','first_decode','all'):
        for policy in POLICIES:
            chosen=[r for r in req if r['policy']==policy and r['scope']==scope and r['hit_rate'] is not None]
            summary.append({'scope':scope,'policy':policy,'requests':len(chosen),
                            **{name:_category_equal(chosen,name) for name in metrics}})
        base=[r for r in req if r['policy']=='lru' and r['scope']==scope and r['hit_rate'] is not None]
        for policy in POLICIES[1:]:
            current=[r for r in req if r['policy']==policy and r['scope']==scope and r['hit_rate'] is not None]
            comparisons[scope+':'+policy]={m:paired(base,current,m) for m in metrics}
    layer_summary=[]
    for scope in ('main','first_decode','all'):
        for policy in POLICIES:
            for layer in range(1,27):
                chosen=[r for r in layers if r['policy']==policy and r['scope']==scope
                        and r['layer']==layer and r['hit_rate'] is not None]
                layer_summary.append({'scope':scope,'policy':policy,'layer':layer,
                    'requests':len(chosen),'capacity':10 if layer<=22 else 9,
                    **{name:_category_equal(chosen,name) for name in
                       ('hit_rate','all_six_ready_rate','hits','misses','evictions')}})
    return req,layers,summary,layer_summary,comparisons


def _training_identity(prior):
    import hashlib
    h=hashlib.sha256()
    for layer in prior.layers:
        h.update(prior.table.counts[layer].tobytes());h.update(prior.table.denominators[layer].tobytes())
    return {'requests':prior.requests,'tokens':prior.tokens,'transition_pairs':prior.pairs,
            'unique_groups':len(prior.document_groups),'table_bytes':prior.table.storage_bytes,
            'table_sha256':h.hexdigest()}


def _load_partition(lease):
    from . import trajectory_expert_cache_sim as sim
    check_lease(lease);plan=verify_plan();route=ROOT/'native_routes.jsonl.gz'
    extract=read_json(EX/'extract.json');require(extract['passed'] and sha_file(route)==extract['route_sha256'],
                                                 'Extracted route receipt missing or changed')
    rows=read_routes(route);parts=partition(rows); prior=sim.fit_training_prior(parts['train'])
    require((len(parts['train']),len(parts['explore']),len(parts['confirm']))==(288,72,40),
            'Unexpected frozen split size')
    split={k:identity_rows(v) for k,v in parts.items()}
    split.update(seed=SEED,training=_training_identity(prior),route_sha256=sha_file(route),
                 route_manifest_sha256=plan['source_manifest_sha256'])
    path=ROOT/'split.json'
    if path.exists():require(read_json(path)==split,'Split or training identity changed')
    else:atomic_json(path,split)
    return parts,prior,split


def replay_phase(phase,lease):
    from . import trajectory_expert_cache_sim as sim
    require(phase in ('explore','confirm'),'Invalid evaluation phase')
    parts,prior,split=_load_partition(lease)
    if phase=='confirm':
        lock=read_json(ROOT/'policy_lock.json')
        require(lock['passed'] and lock['split_sha256']==sha_file(ROOT/'split.json')
                and lock['explore_sha256']==sha_file(ROOT/'explore/complete.json'),
                'Exploration lock missing or differs')
    folder=ROOT/phase;folder.mkdir(parents=True,exist_ok=True);(folder/'requests').mkdir(exist_ok=True)
    records=[]; split_sha=sha_file(ROOT/'split.json')
    for position,row in enumerate(parts[phase]):
        check_lease(lease);budget(1<<20);path=_request_file(phase,row)
        if path.exists():
            rec=read_json(path)
            require(rec['passed'] and rec['split_sha256']==split_sha and rec['input_sha256']==digest(row)
                    and rec['position']==position and rec['record_sha256']==digest(
                       {k:v for k,v in rec.items() if k!='record_sha256'}),'Request receipt differs')
        else:
            order=list(POLICIES); offset=position%len(order);order=order[offset:]+order[:offset]
            request_rows=[];layer_rows=[];walls={}
            for name in order:
                started=time.perf_counter_ns()
                out=sim.replay([row],prior=prior,policies=(name,),recent_window=8)
                walls[name]=time.perf_counter_ns()-started
                for result in out['request_rows']:
                    layer_visits=result['tokens'];denominator=layer_visits//result['physical_layers']
                    require(layer_visits==denominator*result['physical_layers'],'Unequal layer visit count')
                    result['victim_management_us_per_decode_token']=(result['victim_management_ns']/denominator/1000
                                                                      if denominator else None)
                    result['history_update_us_per_decode_token']=(result['history_update_ns']/denominator/1000
                                                                   if denominator else None)
                request_rows.extend(out['request_rows']);layer_rows.extend(out['layer_rows'])
            rec={'passed':True,'phase':phase,'position':position,'request_id':row['request_id'],
                 'input_sha256':digest(row),'split_sha256':split_sha,'policy_order':order,
                 'sim_wall_ns':walls,'request_rows':request_rows,'layer_rows':layer_rows}
            rec['record_sha256']=digest(rec)
            check_lease(lease);atomic_json(path,rec)
        records.append(rec)
        if (position+1)%10==0:
            print(json.dumps({'phase':phase,'requests':position+1,'total':len(parts[phase])}),flush=True)
    requests,layers,summary,layer_summary,comparisons=aggregate(records)
    for name,rows in (('by_request.csv',requests),('by_layer.csv',layers),('summary.csv',summary),
                      ('by_layer_summary.csv',layer_summary)):
        target=folder/name
        _csv(target,rows)
    target=folder/'paired.json'
    if target.exists():require(read_json(target)==comparisons,'Existing paired output differs')
    else:atomic_json(target,comparisons)
    result={'passed':True,'phase':phase,'requests':len(records),'route_sha256':sha_file(ROOT/'native_routes.jsonl.gz'),
            'split_sha256':split_sha,'training':_training_identity(prior),'data_split':phase,
            'output_sha256':{name:sha_file(folder/name) for name in ('by_request.csv','by_layer.csv','summary.csv',
                                                                        'by_layer_summary.csv','paired.json')},
            'request_sha256':{_request_file(phase,row).name:sha_file(_request_file(phase,row)) for row in parts[phase]},
            'performance_limit':'Python simulation measurements are not CUDA latency or end-to-end inference',
            'evaluated_all_candidates':True,'at':now()}
    if not (folder/'complete.json').exists():atomic_json(folder/'complete.json',result)
    return read_json(folder/'complete.json')


def lock_policy():
    p=ROOT/'policy_lock.json';complete=read_json(ROOT/'explore/complete.json')
    require(complete['passed'] and complete['split_sha256']==sha_file(ROOT/'split.json'),'Explore not sealed')
    for name,sha in complete['output_sha256'].items():
        require(sha_file(ROOT/'explore'/name)==sha,'Exploration output changed before locking')
    pairs=read_json(ROOT/'explore/paired.json');choices=[]
    for name in POLICIES[1:]:
        delta=pairs['main:'+name]['hit_rate']['difference']
        if delta>0:choices.append((delta,name))
    selected=sorted(choices,key=lambda x:(-x[0],x[1]))[0][1] if choices else 'lru'
    result={'passed':True,'selected':selected,'split_sha256':sha_file(ROOT/'split.json'),
            'explore_sha256':sha_file(ROOT/'explore/complete.json'),
            'rule':'greatest positive mean paired hit-rate improvement on exploration, else LRU; ties by policy name',
            'confirmation_used':False}
    if p.exists():require(read_json(p)==result,'Policy lock changed')
    else:atomic_json(p,result)
    return result


def audit_decisions(lease):
    """Retain bounded, non-timed examples of causal victim decisions."""
    from . import trajectory_expert_cache_sim as sim
    parts,prior,_=_load_partition(lease)
    examples=[];counts=Counter()
    for category in CATEGORIES:
        chosen=next((r for r in parts['explore'] if r['category']==category and r['n_decode']>0),None)
        require(chosen is not None,'Audit category has no valid request')
        def sink(event):
            key=(category,event['policy'])
            if counts[key]<2:
                examples.append({'category':category,**event});counts[key]+=1
        check_lease(lease)
        sim.replay([chosen],prior=prior,policies=POLICIES,recent_window=8,audit_sink=sink)
    result={'passed':True,'samples':examples,'sample_counts':{c+':'+p:counts[(c,p)]
            for c in CATEGORIES for p in POLICIES}, 'selection':'first two evictions per policy/category',
            'sampling_limit':'descriptive examples only; not a representative sample or timing measurement',
            'split_sha256':sha_file(ROOT/'split.json'),'at':now()}
    path=ROOT/'audit_samples.json'
    if not path.exists():atomic_json(path,result)
    else:require({k:v for k,v in read_json(path).items() if k!='at'}==
                 {k:v for k,v in result.items() if k!='at'},'Existing audit samples differ')
    return result


def report():
    lock=read_json(ROOT/'policy_lock.json');explore=read_json(ROOT/'explore/complete.json');confirm=read_json(ROOT/'confirm/complete.json')
    require(explore['passed'] and confirm['passed'] and lock['passed']
            and lock['explore_sha256']==sha_file(ROOT/'explore/complete.json')
            and lock['split_sha256']==sha_file(ROOT/'split.json')==confirm['split_sha256'], 'Incomplete phase identity')
    for phase,complete in (('explore',explore),('confirm',confirm)):
        for name,sha in complete['output_sha256'].items():
            require(sha_file(ROOT/phase/name)==sha,'Result table changed')
        for name,sha in complete['request_sha256'].items():
            require(sha_file(ROOT/phase/'requests'/name)==sha,'Request receipt changed')
    result={'passed':True,'selected':lock['selected'],'explore_requests':explore['requests'],
            'confirm_requests':confirm['requests'],'training':explore['training'],
            'explore':read_json(ROOT/'explore/paired.json'),
            'confirm':read_json(ROOT/'confirm/paired.json'),
            'audit_samples_sha256':sha_file(ROOT/'audit_samples.json'),
            'selected_only_is_confirmation':True,'other_candidates_confirmation_descriptive':True,
            'limitations':['real decode routes only; no prefill or GPU runs','cache reset for each request',
               'logical hits and modeled loads are not CUDA transfers or actual GPU-ready timing',
               'Python replay timing is not real inference latency',
               'confirmation samples were independent of policy selection but only five per category',
               'previously used 360 requests are not independent data'], 'at':now()}
    path=ROOT/'report.json'
    if not path.exists():atomic_json(path,result)
    tables={}
    for phase in ('explore','confirm'):
        with (ROOT/phase/'summary.csv').open(encoding='utf-8',newline='') as f:
            tables[phase]=[row for row in csv.DictReader(f) if row['scope']=='main']
    selected=lock['selected'];interval=result['confirm'].get('main:'+selected,{}).get('hit_rate')
    lines=[]
    for phase in ('explore','confirm'):
        lines.append('\n'+('探索72条' if phase=='explore' else '确认40条')+'（每类等权；不含decode首步）：')
        lines.append('策略,有效请求,逻辑驻留命中率,请求平均缺失,请求平均淘汰,选victim微秒/Token,历史更新微秒/Token')
        for row in tables[phase]:
            lines.append(','.join((row['policy'],row['requests'],f"{100*float(row['hit_rate']):.4f}%",
                f"{float(row['misses']):.3f}",f"{float(row['evictions']):.3f}",
                f"{float(row['victim_management_us_per_decode_token']):.3f}",
                f"{float(row['history_update_us_per_decode_token']):.3f}")))
    text=('真实decode轨迹专家缓存对照\n'
          '256槽按物理层分配；每请求空缓存；不模拟prefill、预取或实际GPU传输。\n'
          '先以288条建立转移统计，再用72条探索三个候选并锁定策略，最后以40条确认。\n'
          '每题同一真实Top6、整批保护；当前Gate已公布Top6可作为下一Token复用查询，'
          '转移统计只使用此前完整Token及独立训练文档。\n'
          '预测器或训练模型未改变；Python管理耗时不可当成真实decode开销。\n'
          '所称专家就绪仅为理想逻辑缓存中在本次需求前驻留，并非实测GPU状态。\n'
          +'\n'.join(lines)+'\n\n探索阶段锁定：'+selected+'\n'
          +('确认阶段相对LRU命中率差（百分点）：'+str([100*interval['difference'],
             100*interval['ci95'][0],100*interval['ci95'][1]])+'\n' if interval else
             '探索阶段没有候选命中率提升；锁定LRU。\n')
          +'区间为按完整请求、按类别分层的2000次配对bootstrap；样本分布和模型不变。\n'
          +'详细配对置信区间和各层各请求结果见 explore/ 与 confirm/。\n')
    note=ROOT/'README.zh.txt'
    if not note.exists():note.write_text(text,encoding='utf-8')
    return read_json(path)


def worker(stage,lease):
    check_lease(lease);budget(2<<20);verify_plan()
    if stage=='smoke':
        from . import expert_trace_data as data
        rows=data.load_manifest(guard=lambda:check_lease(lease))
        chosen=[]
        for kind in sorted(data.FORMATS):
            candidates=sorted((r for r in rows if r['trace_format']==kind),key=lambda r:r['id'])
            require(bool(candidates),'Missing native trace format: '+kind);chosen.append(candidates[0])
        empty=next((r for r in rows if r['n_decode']==0),None)
        if empty is not None and all(empty['id']!=r['id'] for r in chosen):chosen.append(empty)
        checks=[]
        for row in chosen:
            item=data.extract_record(row,guard=lambda:check_lease(lease))
            checks.append({k:item[k] for k in ('id','category','document_group','trace_format','n_decode',
                                                'trace_sha256','metadata_sha256','model_revision')})
        result={'passed':True,'stage':'smoke','formats':sorted(data.FORMATS),'source_checks':checks,
                'empty_decode_checked':any(x['n_decode']==0 for x in checks),
                'source_manifest_sha256':data.MANIFEST_SHA256,'at':now()}
        path=ROOT/'smoke.json'
        if path.exists():
            require({k:v for k,v in read_json(path).items() if k!='at'}==
                    {k:v for k,v in result.items() if k!='at'},'Existing smoke result differs')
        else:atomic_json(path,result)
    elif stage=='extract':
        from . import expert_trace_data as data
        rows=data.load_manifest(guard=lambda:check_lease(lease))
        route=ROOT/'native_routes.jsonl.gz';proof=ROOT/'extract_complete.json'
        if route.exists():
            if proof.exists():
                result=read_json(proof)
                require(result['passed'] and result['route_sha256']==sha_file(route)
                        and result['manifest_sha256']==data.MANIFEST_SHA256,'Route extraction proof differs')
            else:
                # Interrupted after publication but before proof: revalidate
                # every source and compare the published records, never erase.
                with gzip.open(route,'rt',encoding='utf-8') as f:
                    existing=[json.loads(line) for line in f]
                require(len(existing)==len(rows),'Orphan route file has wrong request count')
                for source,observed in zip(rows,existing):
                    check_lease(lease)
                    require(data.extract_record(source,guard=lambda:check_lease(lease))==observed,
                            'Orphan route record differs from verified source')
                result={'passed':True,'requests':len(rows),'manifest_sha256':data.MANIFEST_SHA256,
                        'recovered_by_full_source_comparison':True}
        else:
            result=data.write_routes(rows,route,guard=lambda:check_lease(lease))
        result.update(route_sha256=sha_file(route),stage=stage)
        if not proof.exists():atomic_json(proof,result)
    elif stage in ('explore','confirm'):result=replay_phase(stage,lease)
    elif stage=='audit':result=audit_decisions(lease)
    elif stage=='lock':result=lock_policy()
    elif stage=='report':result=report()
    else:raise ValueError('Unknown worker stage')
    verify_plan();check_lease(lease);budget();return result


def _artifact(stage):
    return {'smoke':ROOT/'smoke.json','explore':ROOT/'explore/complete.json','audit':ROOT/'audit_samples.json',
            'lock':ROOT/'policy_lock.json',
            'confirm':ROOT/'confirm/complete.json','report':ROOT/'report.json'}.get(stage)


def launch(stage):
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    plan=verify_plan();budget(4<<20)
    seal=EX/(stage+'.json')
    if seal.exists():
        receipt=read_json(seal)
        require(receipt['passed'] and receipt['identity']==plan['identity'],'Completed stage receipt changed')
        if stage=='extract':require(receipt['route_sha256']==sha_file(ROOT/'native_routes.jsonl.gz'),'Route file changed')
        elif stage!='contracts':require(receipt['artifact_sha256']==sha_file(_artifact(stage)),'Stage artifact changed')
        return receipt
    if stage!='contracts':
        test=read_json(EX/'contracts.json');require(test['passed'] and test['identity']==plan['identity'], 'Contract tests required')
        require(stage in STAGES,'Unknown stage')
        for previous in STAGES[:STAGES.index(stage)]:
            receipt=read_json(EX/(previous+'.json'));require(receipt['passed'] and receipt['identity']==plan['identity'],
                                                              'Missing predecessor: '+previous)
    before=sources();old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with installed(evidence_path=EX/(stage+'_ownership.json')),shared.guarded() as guard:
            guard.RUN_LIMIT=CAP
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EX,poll=1) as monitor:
                configure(monitor,ROOT,MODEL)
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                     'OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
                if stage=='contracts':
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "s=unittest.TestLoader().loadTestsFromNames(['test_expert_trace_data',"
                          "'test_trajectory_expert_cache_sim','test_trajectory_cache_controller']);"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(s).wasSuccessful())")
                    argv=env+['python3','-c',code]
                else:
                    argv=env+['python3','-m','moe_am.trajectory_cache_controller','worker',
                              '--stage',stage,'--lease',str(monitor.path)]
                attempt=run_cpu_container(monitor,argv,label='trajectory-cache-'+stage)
        require(usable(attempt,False) and sources()==before,'Worker or resource release failed')
        receipt={'passed':True,'identity':plan['identity'],'stage':stage,'attempt':str(attempt),
                 'worker_sha256':sha_file(attempt/'worker.log'),'release_sha256':sha_file(attempt/'release.json'),
                 'budget':budget(),'at':now()}
        if stage=='extract':receipt['route_sha256']=sha_file(ROOT/'native_routes.jsonl.gz')
        elif stage!='contracts':receipt['artifact_sha256']=sha_file(_artifact(stage))
        atomic_json(seal,receipt);return receipt
    finally:
        shared.ROOT,shared.EXECUTION,shared.space=old


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('init','contracts','run','status','worker'))
    parser.add_argument('--stage');parser.add_argument('--lease')
    args=parser.parse_args()
    if args.command=='init':result=init()
    elif args.command=='contracts':result=launch('contracts')
    elif args.command=='worker':
        require(bool(args.stage and args.lease),'Worker requires a stage and lease')
        result=worker(args.stage,args.lease)
    elif args.command=='status':
        result={'plan':(EX/'plan.json').exists(),'receipts':[p.name for p in EX.glob('*.json')
                 if not p.name.endswith('_ownership.json')], 'budget':budget()}
    else:
        if args.stage:result=launch(args.stage)
        else:
            for stage in STAGES:launch(stage)
            result={'passed':True,'stages':list(STAGES)}
    print(json.dumps(result,ensure_ascii=False,default=str),flush=True)


if __name__=='__main__':main()
