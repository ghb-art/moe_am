"""Teacher-forced native-trajectory routing quality, separate from speculation."""
import gzip,json,statistics,time
from .common import atomic_json,read_json,sha_file,check_lease
from .speculating_core import quasi,predict_logits,hybrid_layer


def run(ctx,root):
    import torch
    from safetensors import safe_open
    from .five_core_evaluation import load_request_record
    from .cpu_klook_accuracy import reference as local_reference
    started=time.perf_counter();dest=root/'accuracy';dest.mkdir(parents=True,exist_ok=True)
    summary=[];events=0
    for record in ctx.records:
        check_lease(ctx.lease_path);rid=record['id'];p=dest/(rid.replace(':','_')+'.json.gz')
        if p.exists():continue
        record=load_request_record(record)
        # load_request_record deliberately loads only the truth fields needed
        # by the older evaluator; retrieve the audited raw z/logits explicitly.
        item=ctx.all_items[rid]
        with safe_open(item['trace_path'],framework='pt',device='cpu') as f:
            z=f.get_tensor('router_residual');truth=f.get_tensor('expert_ids')
        local=local_reference('l1k6',rid);rows=[]
        with torch.inference_mode():
            for t in range(len(z)):
                for source in range(1,26):
                    l=source+1;r=z[t,source-1].to(ctx.model_stream.device).reshape(1,1,-1)
                    s=ctx.modules[source][3](r)
                    _,w,i=ctx.modules[source][2].gate(s)
                    q=quasi(r,ctx.defaults[source-1],i,w,ctx.modules[l][3])
                    # All Gate shapes match one actual decode event, avoiding
                    # a batch-vs-single projection calibration confound.
                    base=ctx.modules[l][2].gate(s)[2].reshape(-1).cpu().tolist()
                    router=ctx.modules[l][2].gate(q)[2].reshape(-1).cpu().tolist()
                    ll=torch.tensor([l],device=q.device)
                    with torch.autocast('cuda',dtype=torch.bfloat16):pred=ctx.estimator(q.float(),ll)
                    est=predict_logits(pred)[1].reshape(-1).cpu().tolist()
                    wanted=set(truth[t,l-1].tolist())
                    current=local[t,l]['predicted_experts']
                    for method,ids in [('source_norm',base),('router_default',router),('estimator',est),
                                       ('hybrid',est if hybrid_layer(l) else router),('our_local_reused',current)]:
                        hit=len(set(ids)&wanted)
                        rows.append(dict(id=rid,step=t,layer=l,method=method,scope='main' if t else 'cold',
                            ids=ids,truth=sorted(wanted),recall=hit/6,exact=int(hit==6)))
            for method in ('source_norm','router_default','estimator','hybrid','our_local_reused'):
                for scope in ('main','cold'):
                    part=[r for r in rows if r['method']==method and r['scope']==scope]
                    summary.append(dict(id=rid,method=method,scope=scope,recall=statistics.mean(x['recall'] for x in part),
                        exact=statistics.mean(x['exact'] for x in part),events=len(part)))
        p.parent.mkdir(exist_ok=True)
        with gzip.open(p,'wt') as f:json.dump(rows,f,separators=(',',':'))
        events+=len(rows);print(json.dumps(dict(stage='accuracy',id=rid,requests_committed=len(list(dest.glob('*.json.gz'))))),flush=True)
    # Recompute summaries from committed files, including any resumed prefix.
    summary=[];layers=[]
    for p in sorted(dest.glob('*.json.gz')):
        with gzip.open(p,'rt') as f:rows=json.load(f)
        for method in sorted({r['method'] for r in rows}):
            for scope in ('main','cold'):
                part=[r for r in rows if r['method']==method and r['scope']==scope]
                summary.append(dict(id=rows[0]['id'],method=method,scope=scope,
                    recall=statistics.mean(r['recall'] for r in part),exact=statistics.mean(r['exact'] for r in part)))
                for l in range(2,27):
                    pp=[r for r in part if r['layer']==l]
                    layers.append(dict(id=rows[0]['id'],method=method,scope=scope,layer=l,
                        recall=statistics.mean(r['recall'] for r in pp),exact=statistics.mean(r['exact'] for r in pp)))
    from .local_int4_report import write
    write(dest/'by_request.csv',summary);write(dest/'by_request_layer.csv',layers)
    result=dict(passed=True,requests=len(list(dest.glob('*.json.gz'))),seconds=time.perf_counter()-started,
        scope='teacher-forced native BF16 trajectory; not task accuracy or speculative free-generation accuracy',
        local_predictions='reused frozen l1k6 CPU outputs with source SHA from original reference',
        summary=[dict(method=m,scope=s,**{k:statistics.mean(x[k] for x in summary if x['method']==m and x['scope']==s) for k in ('recall','exact')}) for m in sorted({r['method'] for r in summary}) for s in ('main','cold')])
    if result['requests']!=50:raise ValueError('Incomplete50-request accuracy')
    atomic_json(dest/'complete.json',result);return result
