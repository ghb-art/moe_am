"""Read-only expert compute-tail diagnosis from sealed real copy submissions.

The single H2D stream and submission lock establish FIFO submission order.
These counts identify native ascending-ID work forced behind the last needed
copy. They are not DMA times, GPU-ready observations, or achievable speedups.
"""
from pathlib import Path
import argparse,collections,csv,gzip,hashlib,json,statistics,struct,time
from .common import atomic_json,read_json,sha_file,now

SOURCE=Path('/opt/moe/data/results/deepseek_prefetch_runtime_v1')
DEST=Path('/opt/moe/data/execution/deepseek_prefetch_cache_fast_v1/development/ready_first_tail')
ARMS=('demand_fast','prefetch_fast')


def check(ok,message):
    if not ok:raise ValueError(message)


def one_event(native, copies):
    """Count structural tail for one actual Token/layer; no-copy stays None."""
    check(len(native)==6 and len(set(native))==6,'Invalid native Top6')
    experts=set(native);ordered=sorted(experts);minimum=ordered[0]
    needed=[c for c in copies if c['expert'] in experts]
    wrong=[c for c in copies if c['expert'] not in experts]
    check(all(c['kind']=='prefetch' for c in wrong),'Demand copied an unselected expert')
    counts=collections.Counter(c['expert'] for c in needed)
    repeated=sorted(e for e,n in counts.items() if n>1)
    out=dict(native_ids=';'.join(map(str,ordered)),needed_physical_copies=len(needed),
        needed_unique_experts=len(counts),wrong_target_prefetch_copies=len(wrong),
        duplicated_copied_experts=';'.join(map(str,repeated)),duplicate_physical_copies=sum(n-1 for n in counts.values()),
        no_current_copy=not needed,last_submit_ns=None,last_copied_expert=None,last_copy_kind=None,
        last_submit_tie=False,experts_greater_than_last=None,tail_including_last=None,
        first_native_expert=minimum,first_native_has_current_copy=minimum in counts,
        higher_experts_copied_before_first_native='',higher_copies_before_first_native_count=0)
    if not needed:return out
    timestamp=max(c['submit_ns'] for c in needed)
    last=[c for c in needed if c['submit_ns']==timestamp]
    out['last_submit_ns']=timestamp
    if len(last)!=1:
        out['last_submit_tie']=True
        return out
    c=last[0];tail=sum(e>c['expert'] for e in experts)
    out.update(last_copied_expert=c['expert'],last_copy_kind=c['kind'],
        experts_greater_than_last=tail,tail_including_last=tail+1)
    if minimum in counts:
        first_last=max(c['submit_ns'] for c in needed if c['expert']==minimum)
        earlier=sorted({c['expert'] for c in needed if c['expert']>minimum and c['submit_ns']<first_last})
        out.update(higher_experts_copied_before_first_native=';'.join(map(str,earlier)),
            higher_copies_before_first_native_count=len(earlier))
    return out


def summarize(events):
    copied=[e for e in events if not e['no_current_copy'] and not e['last_submit_tie']]
    clean=[e for e in copied if not e['duplicate_physical_copies']]
    result=dict(native_events=len(events),no_current_copy_events=sum(e['no_current_copy'] for e in events),
        copied_events=len(copied),timestamp_ties=sum(e['last_submit_tie'] for e in events),
        duplicate_events=sum(e['duplicate_physical_copies']>0 for e in events),
        needed_physical_copies=sum(e['needed_physical_copies'] for e in events),
        wrong_target_prefetch_copies=sum(e['wrong_target_prefetch_copies'] for e in events),
        greater_experts_sum=sum(e['experts_greater_than_last'] for e in copied),
        inclusive_experts_sum=sum(e['tail_including_last'] for e in copied),
        first_native_copied_events=sum(e['first_native_has_current_copy'] for e in events),
        first_native_has_earlier_higher_copies_events=sum(e['higher_copies_before_first_native_count']>0 for e in events))
    result.update(conditional_mean_greater=statistics.mean(e['experts_greater_than_last'] for e in copied) if copied else None,
        conditional_mean_inclusive=statistics.mean(e['tail_including_last'] for e in copied) if copied else None,
        unique_copy_only_mean_greater=statistics.mean(e['experts_greater_than_last'] for e in clean) if clean else None)
    return result


def write(path,rows):
    check(bool(rows),'No output rows')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def analyze(rounds=(0,),source=SOURCE,destination=DEST):
    source,destination=Path(source),Path(destination)
    check((source/'final_complete.json').exists(),'Source campaign is not sealed')
    check(read_json(source/'final_complete.json')['passed'],'Source campaign seal failed')
    manifest=read_json(source/'independent_verification.json');check(manifest['passed'],'Source verification failed')
    paths=sorted(p for p in (source/'timing/requests').glob('*.json.gz')
                 if int(p.name.split('_',1)[0]) in rounds and any(p.name.endswith('_'+a+'.json.gz') for a in ARMS))
    check(len(paths)==5*len(rounds)*2,'Selected request/round blocks incomplete')
    compressed=sum(p.stat().st_size for p in paths)
    if len(rounds)==1:check(compressed<=20<<20,'Pilot compressed input exceeds20MiB')
    inputs={};rows=[];summaries=[];layer_summaries=[];groups={};started=time.monotonic()
    for path in paths:
        expected=manifest['inputs'].get(str(path));check(expected==sha_file(path),'Sealed raw SHA changed')
        inputs[str(path)]=expected
        with gzip.open(path,'rt') as f:r=json.load(f)
        check(r['decode_steps']==64 and r['method'] in ARMS,'Unexpected source scope')
        native=r['native_expert_ids'];flat=[e for token in native for layer in token for e in layer]
        check(hashlib.sha256(struct.pack('<'+str(len(flat))+'q',*flat)).hexdigest()==r['native_expert_sha256'],'Native payload SHA differs')
        copies=collections.defaultdict(list)
        for c in r['transfers']:
            if c['phase']=='decode':copies[c['step'],c['layer']].append(c)
        events=[]
        for t in range(64):
            for ell in range(1,27):
                event=dict(id=r['id'],method=r['method'],round=r['round'],step=t,layer=ell,
                    **one_event(native[t][ell-1],copies[t,ell]))
                events.append(event)
        rows.extend(events)
        summaries.append(dict(id=r['id'],method=r['method'],round=r['round'],**summarize(events)))
        for ell in range(1,27):
            layer_summaries.append(dict(id=r['id'],method=r['method'],round=r['round'],layer=ell,
                **summarize([e for e in events if e['layer']==ell])))
        groups[r['id'],r['round'],r['method']]={(e['step'],e['layer']):e for e in events}
    by_request=[]
    for rid in sorted({r['id'] for r in summaries}):
        for arm in ARMS:
            part=[r for r in summaries if r['id']==rid and r['method']==arm]
            check(len(part)==len(rounds),'Missing selected repeat')
            by_request.append(dict(id=rid,method=arm,**{k:statistics.mean(r[k] for r in part) if all(r[k] is not None for r in part) else None
                for k in part[0] if k not in ('id','method','round')}))
    overall=[dict(method=arm,**{k:statistics.mean(r[k] for r in by_request if r['method']==arm) if all(r[k] is not None for r in by_request if r['method']==arm) else None
            for k in by_request[0] if k not in ('id','method')}) for arm in ARMS]
    paired=[]
    for rid in sorted({r['id'] for r in summaries}):
        for repeat in rounds:
            lru,pref=(groups[rid,repeat,a] for a in ARMS)
            common=[k for k in lru if not lru[k]['no_current_copy'] and not pref[k]['no_current_copy']
                    and not lru[k]['last_submit_tie'] and not pref[k]['last_submit_tie']]
            paired.append(dict(id=rid,round=repeat,common_copied_events=len(common),
                lru_conditional_mean_greater=statistics.mean(lru[k]['experts_greater_than_last'] for k in common),
                prefetch_conditional_mean_greater=statistics.mean(pref[k]['experts_greater_than_last'] for k in common),
                prefetch_minus_lru_greater=statistics.mean(pref[k]['experts_greater_than_last']-lru[k]['experts_greater_than_last'] for k in common),
                prefetch_last_copy_lower_id=sum(pref[k]['last_copied_expert']<lru[k]['last_copied_expert'] for k in common),
                prefetch_last_copy_same_id=sum(pref[k]['last_copied_expert']==lru[k]['last_copied_expert'] for k in common),
                prefetch_last_copy_higher_id=sum(pref[k]['last_copied_expert']>lru[k]['last_copied_expert'] for k in common)))
    destination.mkdir(parents=True,exist_ok=True)
    for name,data in (('events.csv',rows),('request_round.csv',summaries),('request_equal.csv',by_request),
                      ('summary.csv',overall),('layer_request_round.csv',layer_summaries),('common_event_pairs.csv',paired)):
        write(destination/name,data)
    lines=['同一H2D FIFO中末笔所需专家复制与升序计算尾部','',
        f'来源{source}；rounds={list(rounds)}，每方法5题。仅旧封存轨迹的结构性CPU分析，不是新GPU实验。',
        '每个Token/物理层按真实原生Top6过滤当前Token/层的物理复制，排除错误目标预取；以submit_ns最后者为末笔所需复制。',
        '大于末笔复制专家ID的真实专家数，是原升序执行中被排在该复制完成之后的专家数；加1包含末笔专家本身。',
        '该数量既非GPU stall也非可实现的省时，不赋予毫秒。无当前复制的事件单列为None，绝不补0。',
        '同专家重复复制及同timestamp另记；条件均值另保留无重复子集。配对表只比较两方法都有当前所需复制的同Token/层事件。',
        '首原生专家需要本事件复制且有更高ID的所需复制更早提交，只表示FIFO中的潜在可提前计算工作，不能代替就绪探针。','']
    lines += [str(r) for r in overall]
    (destination/'README.txt').write_text('\n'.join(lines)+'\n')
    result=dict(passed=True,at=now(),rounds=list(rounds),requests=5,arms=list(ARMS),
        analysis_source_sha256=sha_file(__file__),source_seal_sha256=sha_file(source/'final_complete.json'),
        source_manifest_sha256=sha_file(source/'independent_verification.json'),inputs=inputs,
        compressed_input_bytes=compressed,events=len(rows),summary=overall,
        cpu_wall_seconds=time.monotonic()-started,interpretation='structural expert counts, no elapsed DMA/stall/speedup claim')
    result['outputs']={str(p):sha_file(p) for p in destination.iterdir() if p.is_file() and p.name!='manifest.json'}
    atomic_json(destination/'manifest.json',result)
    print(json.dumps({k:result[k] for k in ('passed','rounds','compressed_input_bytes','summary','cpu_wall_seconds')},ensure_ascii=False))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--rounds',default='0');parser.add_argument('--output',type=Path,default=DEST)
    args=parser.parse_args();rounds=tuple(int(x) for x in args.rounds.split(','))
    check(rounds and len(set(rounds))==len(rounds) and set(rounds)<={0,1,2,3},'Invalid selected rounds')
    analyze(rounds=rounds,destination=args.output)
