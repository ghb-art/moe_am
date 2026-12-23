"""Independent readback of actual requests, references, copies and paired time."""
from pathlib import Path
import collections,csv,gzip,json,random,statistics
from .common import atomic_json,read_json,sha_file,now
from .oneahead_top3 import ROOT,EX,ARMS,config,budget,prediction_reference


def write(name,rows):
    path=ROOT/'report'/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report():
    from .speculating_experts import usable
    from .oneahead_top3_gpu import validate_top3
    cfg=config();inputs={};checks=0;states=collections.defaultdict(set);refs={};trials=[];readiness=[]
    for phase in ('audit','smoke','timing','diagnose'):
        r=read_json(ROOT/'receipts'/(phase+'.json'));p=ROOT/'phases'/(phase+'.json')
        assert r['passed'] and r['identity']==cfg['identity'] and r['output_sha256']==sha_file(p)
        assert usable(Path(r['attempt']),phase!='audit'),'Unverified terminal exit/release'
        inputs[str(p)]=sha_file(p)
    for p,h in {**cfg['sources'],**cfg['retained']}.items():assert sha_file(p)==h
    for phase,count in (('smoke',6),('timing/requests',45),('diagnose/requests',15)):
        paths=sorted((ROOT/phase).glob('*.json.gz'));assert len(paths)==count
        for p in paths:
            inputs[str(p)]=sha_file(p)
            with gzip.open(p,'rt') as f:r=json.load(f)
            arm,rid=r['method'],r['id'];steps=r['decode_steps']
            assert steps==(8 if phase=='smoke' else 64) and r['expert_slots']==310
            assert all(x['completion_event_count']==2 for x in r['transfers'])
            assert not any(x['layer']==1 for x in r['transfers'])
            if arm!='demand':
                validate_top3(r,arm)
                if rid not in refs:refs[rid]=prediction_reference('top6',rid)
                assert len(r['prediction_events'])==25*steps
                for row in r['prediction_events']:
                    ref=refs[rid][row['step'],row['layer']]
                    assert row['candidate']==ref['candidate'] and row['fallback_reason']==ref['fallback_reason']
                    assert set(row['ids'])==set(ref['predicted_experts']);checks+=1
                for g in r['gate_events']:
                    started={int(e) for e,a in g['actions'].items() if a=='started'}
                    copies=[x for x in r['transfers'] if x['kind']=='prefetch' and x['phase']=='decode' and x['step']==g['step'] and x['layer']==g['target']]
                    assert len(copies)==len(started) and {x['expert'] for x in copies}==started
            else:assert not r['prediction_events'] and not any(x['kind']=='prefetch' for x in r['transfers'])
            if phase=='smoke':
                assert r['audit_checks']==(0 if arm=='demand' else 200)
                continue
            if phase.startswith('timing'):
                states[rid].add((tuple(r['generated_token_ids']),r['stop_reason'],r['native_expert_sha256']))
                copies=[x for x in r['transfers'] if x['phase']=='decode']
                trials.append(dict(id=rid,method=arm,round=r['round'],request_ms=r['request_ms'],
                    decode_ms_per_token=r['decode_ms']/steps,prefill_ms=r['prefill_ms'],tail_ms=r['tail_drain_ms'],
                    demand=sum(x['kind']=='demand' for x in copies),prefetch=sum(x['kind']=='prefetch' for x in copies),
                    copies=len(copies),gpu_peak_allocated=r['gpu_peak_allocated_bytes'],gpu_peak_reserved=r['gpu_peak_reserved_bytes']))
            elif arm!='demand':
                v=r['all_prefetch_readiness'];assert v['total']==sum(x['kind']=='prefetch' for x in r['transfers'])
                readiness.append(dict(id=rid,method=arm,ready=v['ready'],not_ready=v['not_ready'],copies=v['total'],
                    ready_fraction=v['ready']/v['total'] if v['total'] else None))
    assert len(states)==5 and all(len(x)==1 for x in states.values())
    by_request=[]
    for rid in sorted(states):
        for arm in ARMS:
            part=[r for r in trials if r['id']==rid and r['method']==arm];assert len(part)==3
            by_request.append(dict(id=rid,method=arm,**{k:statistics.mean(r[k] for r in part) for k in part[0] if k not in ('id','method','round')}))
    summary=[dict(method=arm,**{k:statistics.mean(r[k] for r in by_request if r['method']==arm) for k in by_request[0] if k not in ('id','method')}) for arm in ARMS]
    paired=[]
    for a,b in (('top3','demand'),('top3','top6'),('top6','demand')):
        for metric in ('request_ms','decode_ms_per_token','copies','demand','prefetch'):
            differences=[next(x[metric] for x in by_request if x['id']==rid and x['method']==a)-next(x[metric] for x in by_request if x['id']==rid and x['method']==b) for rid in sorted(states)]
            rng=random.Random(17);draws=sorted(statistics.mean(rng.choices(differences,k=5)) for _ in range(2000))
            paired.append(dict(candidate=a,reference=b,metric=metric,difference=statistics.mean(differences),low=draws[49],high=draws[1949]))
    write('timing_trials.csv',trials);write('timing_by_request.csv',by_request);write('timing_summary.csv',summary);write('paired.csv',paired);write('diagnostic_readiness.csv',readiness)
    ready_summary=[dict(method=a,**{k:statistics.mean(r[k] for r in readiness if r['method']==a) for k in ('ready','not_ready','copies','ready_fraction')}) for a in ARMS if a!='demand']
    write('diagnostic_summary.csv',ready_summary)
    text=['提前一层：LRU／Top6预取／Top3预取','','Top3按同一次预测的分数选前三，已驻留或在途则跳过，不用第4–6名补位。真实模型仍按原生Top6计算。',
        '310专家槽：物理1层64专家常驻，2–26层保持10/9槽LRU；13 GB为采样目标。全部组沿用先提交真实按需复制再计算共享分支。',
        '固定5题各3轮同轮计时，诊断5题每组1轮另跑。请求间逻辑冷缓存，prefill自然填充。',
        '', '方法 | 完整请求ms | decode ms/Token | 按需复制/请求 | 预取复制/请求 | 总复制/请求']
    text += [f"{r['method']} | {r['request_ms']:.3f} | {r['decode_ms_per_token']:.3f} | {r['demand']:.3f} | {r['prefetch']:.3f} | {r['copies']:.3f}" for r in summary]
    text+=['','请求等权配对bootstrap，2000次、seed17：']+[f"{r['candidate']}-{r['reference']} {r['metric']} {r['difference']:+.6f}, 95%CI[{r['low']:+.6f},{r['high']:+.6f}]" for r in paired]
    text+=['','独立诊断：全部实际启动的预取复制，需求调度前检查就绪，不按是否被真实Top6选中过滤。不能与正式计时复制数混用。']
    text+=[f"{r['method']}: ready {r['ready']:.1f}/request, not_ready {r['not_ready']:.1f}, 请求等权就绪率 {r['ready_fraction']:.2%}" for r in ready_summary]
    gain=next(r for r in paired if r['candidate']=='top3' and r['reference']=='demand' and r['metric']=='decode_ms_per_token')
    text+=['','结论：'+('Top3在本批请求中快于LRU。' if gain['high']<0 else '未证实Top3快于LRU，保留LRU默认。'),
        '未重跑50题准确率：检索、预测状态和完整Top6集合未改，实际事件均与旧CPU参考逐项核对；仅改变预取候选子集。',
        '预测分数相同的边界沿用安装版ATen TopK行为；不能将Top3覆盖率误称为Top6 Recall。']
    (ROOT/'report/RESULTS.txt').write_text('\n'.join(text)+'\n')
    (ROOT/'REPRODUCE.txt').write_text('cd /opt/moe/project\npython3 -m moe_am.oneahead_top3 run\npython3 -m moe_am.oneahead_top3 status\n')
    outputs={str(p):sha_file(p) for p in sorted((ROOT/'report').glob('*'))}
    result=dict(passed=True,checks=checks,summary=summary,paired=paired,diagnostic=ready_summary,
        inputs=inputs,outputs=outputs,resources=budget(),at=now())
    atomic_json(ROOT/'independent_verification.json',result)
    return dict(passed=True,checks=checks,summary=summary,verification_sha256=sha_file(ROOT/'independent_verification.json'))
