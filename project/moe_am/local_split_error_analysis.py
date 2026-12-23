"""CPU-only post-hoc error audit of sealed joint/split prediction events.

No retrieval, generation, native routing, or previous scientific output is changed.
"""
from __future__ import annotations
import argparse
import collections
import contextlib
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_split_prediction import ROOT, EXECUTION, guard_namespace, verify

OUT = ROOT / 'component_error_audit_v1'
EPS = 1e-8


def _sha_rows(torch, x):
    return [hashlib.sha256(row.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for row in x]


def metrics(torch, prediction, truth):
    p, t = prediction.float(), truth.float()
    pn, tn = p.norm(dim=-1), t.norm(dim=-1)
    valid = torch.isfinite(p).all(-1) & torch.isfinite(t).all(-1) & (tn > 0) & (pn > 0)
    error = (p-t).norm(dim=-1)
    return {'relative_l2': error/(tn+EPS),
            'cosine': (p*t).sum(-1)/(pn*tn+EPS), 'valid': valid}


def _tests(torch):
    t=torch.tensor([[1.,2.],[2.,1.]])
    m=metrics(torch,t,t)
    assert torch.equal(m['relative_l2'],torch.zeros(2))
    assert torch.allclose(m['cosine'],torch.ones(2))
    assert not bool(metrics(torch,torch.zeros_like(t),t)['valid'].any())
    # Smaller separate errors can have a larger combined error.
    a=torch.tensor([[1.,0.]]); b=-a
    assert (a+b).norm()==0 and (.4*a-.4*b).norm()>0
    z=torch.tensor([[256.,1.]],dtype=torch.bfloat16)
    x=torch.tensor([[1.,.25]],dtype=torch.bfloat16)
    assert (z+x).dtype==torch.bfloat16
    return {'passed':True,'checks':5}


def _write_csv(path, rows):
    rows=list(rows)
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def worker(lease):
    import numpy as np
    import torch
    from safetensors import safe_open
    check_lease(lease); config=verify(); start=time.perf_counter()
    if torch.cuda.is_initialized():raise ValueError('CPU audit must not initialize CUDA')
    torch.set_num_threads(2); tests=_tests(torch)
    if (OUT/'complete.json').exists():raise FileExistsError('Completed audit is immutable')
    OUT.mkdir(parents=True,exist_ok=True)
    inputs={}; data={}; groups={}; audits=[]
    def bind(p,wanted=None):
        p=Path(p);s=sha_file(p)
        if wanted is not None and s!=wanted:raise ValueError('Source SHA mismatch: '+str(p))
        inputs[str(p)]=s;return p
    prepare=read_json(bind(ROOT/'prepare'/'complete.json'))
    accuracy=read_json(bind(ROOT/'accuracy'/'complete.json'))
    if not prepare['passed'] or not accuracy['passed']:raise ValueError('Unsealed source')
    audit_name=next(x for x in prepare['outputs'] if x.endswith('/data_audit.json'))
    sources=read_json(bind(ROOT/audit_name,prepare['outputs'][audit_name]))['requests']
    manifest=read_json(bind('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json'))
    groups={x['id']:x['document_group'] for x in manifest['traces']}
    for s in sources:
        check_lease(lease);rid=s['request_id'];p=bind(s['trace_file'],s['trace_sha256'])
        with safe_open(str(p),framework='pt',device='cpu') as f:
            data[rid]={k:f.get_tensor(k).clone() for k in ('a','ffn')}
        data[rid]['trace_file']=str(p)
        audits.append(s)
    if len(data)!=50:raise ValueError('Fifty distinct source requests required')
    model=Path(config['model_path']);index=read_json(bind(model/'model.safetensors.index.json'))['weight_map']
    model_config=read_json(bind(model/'config.json')); norm_eps=float(model_config['rms_norm_eps'])
    parameters={};tensor_shas={}
    for l in range(1,27):
        parameters[l]=[]
        for name in (f'model.layers.{l}.post_attention_layernorm.weight',f'model.layers.{l}.mlp.gate.weight'):
            with safe_open(str(model/index[name]),framework='pt',device='cpu') as f:x=f.get_tensor(name).clone()
            tensor_shas[name]=_sha_rows(torch,x.reshape(1,-1))[0];parameters[l].append(x.float())
    aggregates=collections.defaultdict(lambda:collections.defaultdict(list));counts=collections.Counter()
    coordinate_checks=state_checks=residual_checks=0;examples=[]
    event_path=OUT/'events.csv.gz';fields=None
    with gzip.open(event_path,'wt',newline='') as out,torch.inference_mode():
        writer=None
        for number,s in enumerate(audits):
            check_lease(lease);rid=s['request_id'];r=data[rid]
            with safe_open(str(s['trace_file']),framework='pt',device='cpu') as f:
                residual=f.get_tensor('router_residual');truth_ids=f.get_tensor('expert_ids')
            with safe_open(str(bind(s['embedding_sidecar'],s['sidecar_sha256'])),framework='pt',device='cpu') as f:
                embedding=f.get_tensor('embeddings')
            n=len(r['a']); modes={}
            for mode in ('joint','split'):
                rel=next(x for x in accuracy['outputs'] if x.endswith('/'+mode+'.events.jsonl.gz')
                         and read_json(ROOT/str(Path(x).parent)/'complete.json').get('request_id')==rid)
                p=bind(ROOT/rel,accuracy['outputs'][rel])
                with gzip.open(p,'rt') as f: rows=[json.loads(line) for line in f]
                mapping={(x['decode_step'],x['target_layer']):x for x in rows}
                if len(mapping)!=n*26:raise ValueError('Incomplete original event map')
                modes[mode]=mapping
            for l in range(1,27):
                check_lease(lease);gamma,weight=parameters[l]
                ta=r['a'][:,l];tm=r['ffn'][:,l-1]
                z=(embedding+r['a'][:,0]) if l==1 else residual[:,l-2]
                true_state=residual[:,l-1]
                if not torch.equal((z+tm)+ta,true_state):raise ValueError('True BF16 residual mismatch')
                residual_checks+=n
                denom=(true_state.float().square().mean(-1)+norm_eps).sqrt()
                def project(x):return (x.float()*gamma)@weight.T/denom[:,None]
                def centered(x):return x-x.mean(-1,keepdim=True)
                truth={'a':ta.float(),'m':tm.float(),'state':true_state.float()}
                truth_gate={k:project(v) for k,v in truth.items()}
                truth_center={k:centered(v) for k,v in truth_gate.items()}
                for mode,events in modes.items():
                    av=[];mv=[];es=[events[t,l] for t in range(n)]
                    for t,e in enumerate(es):
                        if e['global_fallback_reason']:raise ValueError('Unexpected fallback requires explicit replay')
                        for branch,name,dest in (('attention','a',av),('ffn','ffn',mv)):
                            point=e[branch]['candidate']
                            if e[branch]['fallback_reason'] or point is None:
                                dest.append(torch.zeros_like(ta[0]));continue
                            rr,tt=point['request_id'],point['decode_step']
                            if tt<1 or (rr==rid and tt>=t) or (rr!=rid and groups[rr]==groups[rid]):
                                raise ValueError('Historical coordinate violated isolation/causality')
                            dest.append(data[rr][name][tt,l if name=='a' else l-1]);coordinate_checks+=1
                        if set(e['truth_ids'])!=set(truth_ids[t,l-1].tolist()):raise ValueError('Native labels changed')
                    pa,pm=torch.stack(av),torch.stack(mv);state=(z+pm)+pa
                    shas=_sha_rows(torch,state)
                    if any(h!=e['predicted_state_sha256'] for h,e in zip(shas,es)):
                        raise ValueError('Predicted BF16 state SHA differs from actual event')
                    state_checks+=n
                    predictions={'a':pa,'m':pm,'state':state};gates={k:project(v) for k,v in predictions.items()}
                    errors={k:gates[k]-truth_gate[k] for k in ('a','m')}
                    ce={k:centered(v) for k,v in errors.items()}
                    cancellation=(ce['a']+ce['m']).square().sum(-1)/(ce['a'].square().sum(-1)+ce['m'].square().sum(-1)+EPS)
                    calculated={}
                    for component,p in predictions.items():
                        v=metrics(torch,p,truth[component]);g=metrics(torch,centered(gates[component]),truth_center[component])
                        raw=metrics(torch,gates[component],truth_gate[component])
                        calculated[component]={'vector_relative_l2':v['relative_l2'],'vector_cosine':v['cosine'],
                            'gate_centered_relative_l2':g['relative_l2'],'gate_centered_cosine':g['cosine'],
                            'gate_raw_relative_l2':raw['relative_l2'],
                            'gate_centered_rmse':(centered(gates[component])-truth_center[component]).square().mean(-1).sqrt(),
                            'valid':v['valid']&g['valid']&raw['valid']}
                    for t,e in enumerate(es):
                        scope=e['scope'];base={'request_id':rid,'decode_step':t,'target_layer':l,'scope':scope,'method':mode,
                            'attention_request':e['attention']['candidate']['request_id'],'attention_step':e['attention']['candidate']['decode_step'],
                            'ffn_request':e['ffn']['candidate']['request_id'],'ffn_step':e['ffn']['candidate']['decode_step'],
                            'recall_at_6':e['recall_at_6'],'exact_set':int(e['exact_set']),
                            'error_cancellation_ratio':float(cancellation[t])}
                        for component,v in calculated.items():
                            valid=bool(v['valid'][t]);counts[component+('_valid' if valid else '_invalid')]+=1
                            for key,values in v.items():
                                if key=='valid':continue
                                value=float(values[t]) if valid else None;base[component+'_'+key]=value
                                if valid:aggregates[rid,scope,l,mode][component+'_'+key].append(value)
                        for key in ('recall_at_6','exact_set','error_cancellation_ratio'):
                            aggregates[rid,scope,l,mode][key].append(float(base[key]))
                        if writer is None:writer=csv.DictWriter(out,fieldnames=list(base));writer.writeheader()
                        writer.writerow(base)
            print(json.dumps({'requests_complete':number+1,'of':50,'gpu':False}),flush=True)
            del residual,embedding,modes
    request_layer=[]
    for (rid,scope,l,mode),values in sorted(aggregates.items()):
        request_layer.append({'request_id':rid,'scope':scope,'target_layer':l,'method':mode,
                              **{k:sum(v)/len(v) for k,v in values.items()}})
    _write_csv(OUT/'by_request_layer.csv',request_layer)
    metrics_names=[k for k in request_layer[0] if k not in ('request_id','scope','target_layer','method')]
    table={(x['request_id'],x['scope'],x['target_layer'],x['method']):x for x in request_layer}
    ranges={'layer1':[1],'common_2_26':list(range(2,27)),'all_1_26':list(range(1,27)),
            'layer2':[2],'layer12':[12],'layer25':[25]}
    summary=[];comparisons=[];rng=np.random.default_rng(17)
    bootstrap=rng.integers(0,50,size=(2000,50));ids=sorted(data)
    for scope in ('main','cold_start'):
        for label,layers in ranges.items():
            for metric in metrics_names:
                vectors={mode:np.asarray([sum(table[rid,scope,l,mode][metric] for l in layers)/len(layers)
                                         for rid in ids]) for mode in ('joint','split')}
                for mode,values in vectors.items():
                    summary.append({'scope':scope,'layer_range':label,'metric':metric,'method':mode,'requests':50,'mean':float(values.mean())})
                delta=vectors['split']-vectors['joint'];ci=np.quantile(delta[bootstrap].mean(1),[.025,.975])
                comparisons.append({'scope':scope,'layer_range':label,'metric':metric,'split_minus_joint':float(delta.mean()),
                                    'ci95_low':float(ci[0]),'ci95_high':float(ci[1]),'bootstrap_requests':2000})
    _write_csv(OUT/'summary.csv',summary);_write_csv(OUT/'paired_differences.csv',comparisons)
    # Exact paired-event counts; this does not assume that a better component yields better routing.
    win=collections.defaultdict(collections.Counter);pending={}
    with gzip.open(event_path,'rt') as f:
        for row in csv.DictReader(f):
            key=(row['request_id'],row['decode_step'],row['target_layer'])
            if row['method']=='joint':pending[key]=row;continue
            j=pending.pop(key);layers=['all_1_26','layer'+row['target_layer']]
            if int(row['target_layer'])>=2:layers.append('common_2_26')
            for label in layers:
                b=win[row['scope'],label];b['events']+=1
                for c in ('a','m','state'):
                    for field in ('vector_relative_l2','gate_centered_relative_l2'):
                        name=c+'_'+field;x,y=float(row[name]),float(j[name])
                        b[name+('_split_better' if x<y else '_joint_better' if x>y else '_equal')]+=1
                ea=float(row['a_gate_centered_relative_l2'])<float(j['a_gate_centered_relative_l2'])
                em=float(row['m_gate_centered_relative_l2'])<float(j['m_gate_centered_relative_l2'])
                worse=float(row['state_gate_centered_relative_l2'])>float(j['state_gate_centered_relative_l2'])
                b['both_components_better_but_state_worse']+=int(ea and em and worse)
    if pending:raise ValueError('Unpaired event errors')
    win_rows=[{'scope':k[0],'layer_range':k[1],**dict(v)} for k,v in sorted(win.items())]
    # Different layers can have absent outcome keys: use a fixed union schema.
    fields=list(dict.fromkeys(k for row in win_rows for k in row))
    for row in win_rows:
        for field in fields:row.setdefault(field,0)
    _write_csv(OUT/'event_win_counts.csv',win_rows)
    audit={'passed':True,'gpu_used':False,'identity':config['identity'],'requests':50,'events_per_method':state_checks//2,
        'bf16_predicted_state_sha_checks':state_checks,'true_bf16_residual_checks':residual_checks,
        'historical_coordinate_checks':coordinate_checks,'invalid_counts':dict(counts),'tests':tests,
        'inputs':inputs,'parameter_tensor_sha256':tensor_shas,'epsilon':EPS,'norm_epsilon':norm_eps,
        'contribution_definition':'FP32 W @ (gamma * c) / sqrt(mean(true_h^2)+norm_eps); common true_h denominator for all estimates',
        'centered_definition':'subtract expert-wise mean; compare directions that distinguish experts',
        'no_new_routing':'Original GPU prediction IDs/native labels reused; CPU contribution audit never reroutes',
        'elapsed_seconds':time.perf_counter()-start,'finished_at':now(),'source_sha256':sha_file(__file__)}
    atomic_json(OUT/'audit.json',audit)
    outputs={p.name:sha_file(p) for p in OUT.iterdir() if p.is_file() and p.name!='complete.json'}
    atomic_json(OUT/'complete.json',{'passed':True,'identity':config['identity'],'outputs':outputs,'finished_at':now()})
    print(json.dumps({k:v for k,v in audit.items() if k not in ('inputs','parameter_tensor_sha256')},ensure_ascii=False),flush=True)


def launch():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    assert_host_io_cap();verify()
    if (OUT/'complete.json').exists():
        result=read_json(OUT/'complete.json')
        for name,s in result['outputs'].items():
            if sha_file(OUT/name)!=s:raise ValueError('Completed contribution audit changed')
        print(json.dumps(result));return
    with guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL);guard.run_budget(output=ROOT,execution=EXECUTION,additional=128<<20)
        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m','moe_am.local_split_error_analysis',
            'worker','--lease',str(monitor.path)],label='split-component-error')
        result=read_json(OUT/'complete.json');release=read_json(attempt/'release.json')
        if not result['passed'] or not release['released']:raise ValueError('CPU audit not released')
        atomic_json(EXECUTION/'component_error_audit.receipt.json',{'passed':True,'attempt':str(attempt),
            'attempt_sha256':sha_file(attempt/'complete.json'),'release_sha256':sha_file(attempt/'release.json'),
            'audit_complete_sha256':sha_file(OUT/'complete.json'),'source_sha256':sha_file(__file__),'time':now()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','worker'));p.add_argument('--lease');a=p.parse_args()
    if a.command=='run':launch()
    else:worker(a.lease)
