"""Summarise paired true-decode timings, keeping readiness probes in a separate table."""
import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .common import atomic_json, read_json, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_wildchat_cache_followup_v1')
ARMS=('demand','local')


def table(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(row,key):
    x=row.get(key)
    if x in ('',None,'NA','unmeasured'):
        return None
    v=float(x)
    if not math.isfinite(v) or v<0:
        raise ValueError(f'Invalid {key}: {x}')
    return v


def read_run(root,stage,policy,arm,repeat):
    path=root/'runs'/stage/policy/arm/f'r{repeat}'
    marker=read_json(path/'complete.json')
    if (marker['passed'] is not True or marker['policy']!=policy or marker['arm']!=arm
            or marker['stage']!=stage or marker['round']!=repeat):
        raise ValueError(f'Mismatched scientific receipt {path}')
    for filename,identity in marker['files'].items():
        if sha_file(path/filename)!=identity:
            raise ValueError(f'Changed scientific artifact: {path/filename}')
    with (path/'requests.csv').open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=80 or len({r['id'] for r in rows})!=80:
        raise ValueError(f'Expected the complete 80-request stream: {path}')
    return path,marker,rows


def mean_known(values):
    vals=[v for v in values if v is not None]
    return fmean(vals) if vals else None


def paired_bootstrap(differences, categories):
    by_cat=defaultdict(list)
    for d,c in zip(differences,categories,strict=True):
        if d is not None:
            by_cat[c].append(d)
    if len(by_cat)!=8:
        raise ValueError('Every category needs observations')
    rng=random.Random(17)
    pools=list(by_cat.values())
    values=sorted(fmean(fmean(rng.choices(pool,k=len(pool))) for pool in pools) for _ in range(2000))
    def quantile(q):
        pt=(len(values)-1)*q
        i=int(pt)
        return values[i]+(pt-i)*(values[min(i+1,len(values)-1)]-values[i])
    return fmean(map(fmean,pools)),quantile(.025),quantile(.975)


def metrics(row):
    n=int(row['decode_steps'])
    decode_ms=number(row,'decode_ms')
    if n < 0 or (n and decode_ms is None) or number(row,'request_ms') is None:
        raise ValueError('Missing independently measured decode or request time')
    out={k:number(row,k) for k in ('request_ms','prefill_ms','tail_drain_ms','decode_demand_copies',
                                   'decode_prefetch_copies','decode_transfer_bytes','decode_wait_ms')}
    out['decode_ms_per_token']=decode_ms/n if n else None
    return out


def run(root):
    screen=read_json(root/'screen'/'complete.json')
    config=read_json(root/'config.json')
    policies=screen['selected_policies']
    if policies[:2]!=['lru','recent16'] or len(set(policies))!=len(policies) or len(policies)>3:
        raise ValueError('Unexpected policy selection')
    cfg=(config['coarse'],config['fine'],config['attention_percent'])
    results=[];paired=[];groups={};diag=[];req_results=[];reference=None;predictions=None
    stage_hash={}
    for policy in policies:
        for arm in ARMS:
            acc=defaultdict(list); stream=[]
            for repeat in range(3):
                path,m,rows=read_run(root,'timing',policy,arm,repeat)
                stage_hash[str(path.relative_to(root))]=sha_file(path/'complete.json')
                stream.append(m['wall']['continuous_ms'])
                identities=[(r['id'],r['category'],r['decode_steps'],r['native_expert_sha256'],
                             r['generated_sha256'],r['stop_reason']) for r in rows]
                if any(not item[3] or not item[4] for item in identities):
                    raise ValueError('Missing native signature')
                if reference is None: reference=identities
                if identities!=reference:
                    raise ValueError(f'Native IDs, generation, stop or request sequence differs: {path}')
                if arm=='local':
                    seq=[r['prediction_sha256'] for r in rows]
                    if predictions is None: predictions=seq
                    if seq!=predictions or any(not x for x in seq):
                        raise ValueError(f'Prediction stream differs: {path}')
                for r in rows:
                    acc[r['id']].append(metrics(r))
            per_req={rid:{k:mean_known([obs[k] for obs in reps]) for k in reps[0]} for rid,reps in acc.items()}
            for rid,values in per_req.items():
                req_results.append(dict(policy=policy,arm=arm,id=rid,**values))
            g=(policy,arm);groups[g]=per_req
            names=list(next(iter(per_req.values())))
            avg={}
            for k in names:
                cats=defaultdict(list)
                for rid,cat,*_ in reference:
                    if per_req[rid][k] is not None: cats[cat].append(per_req[rid][k])
                avg[k]=fmean(fmean(v) for v in cats.values()) if cats else None
            results.append(dict(policy=policy,arm=arm,requests=80,rounds=3,**avg,
                                continuous_wall_ms=mean_known(stream)))
            path,_,dr=read_run(root,'diagnose',policy,arm,0)
            stage_hash[str(path.relative_to(root))]=sha_file(path/'complete.json')
            if [(r['id'],r['category'],r['decode_steps'],r['native_expert_sha256'],
                 r['generated_sha256'],r['stop_reason']) for r in dr]!=reference:
                raise ValueError(f'Diagnostic native timeline differs: {path}')
            with (path/'layers.csv').open() as f:
                lr=[r for r in csv.DictReader(f) if 2<=int(r['layer'])<=26]
            names={'gates':'checks','all6':'all6_ready','ready':'ready','inflight':'copy_pending',
                   'missing':'missing_or_reserved','unknown':'unknown'}
            counts={k:sum(int(r[source]) for r in lr) for k,source in names.items()}
            if counts['gates']!=25*sum(int(r['decode_steps']) for r in dr) or 6*counts['gates']!=sum(counts[k] for k in ('ready','inflight','missing','unknown')):
                raise ValueError(f'Diagnostic gate counts do not reconcile: {path}')
            diag.append(dict(policy=policy,arm=arm,**counts,wait_brackets=sum(int(r['wait_brackets']) for r in lr),
                             wait_bracket_ms_per_token=sum(float(r['wait_bracket_ms']) for r in lr)/(counts['gates']/25),
                             ready_rate=counts['ready']/(6*counts['gates']),
                             all6_rate=counts['all6']/counts['gates']))
    comparisons=[((p,a),('lru',a)) for p in policies[1:] for a in ARMS]
    comparisons.extend([((p,'local'),(p,'demand')) for p in policies])
    for variant,base in comparisons:
        for field in ('decode_ms_per_token','request_ms','decode_demand_copies','decode_prefetch_copies','decode_wait_ms'):
            diffs=[];cats=[]
            for rid,category,*_ in reference:
                x,y=groups[variant][rid][field],groups[base][rid][field]
                if x is not None and y is not None:
                    cats.append(category);diffs.append(x-y)
            mean,lo,hi=paired_bootstrap(diffs,cats) if diffs else (None,None,None)
            paired.append(dict(candidate='/'.join(variant),baseline='/'.join(base),metric=field,
                               n=len(diffs),difference=mean,lo95=lo,hi95=hi))
    folder=root/'report'
    folder.mkdir(exist_ok=True)
    for name,rows in [('system.csv',results),('by_request.csv',req_results),('paired.csv',paired),('readiness.csv',diag)]:
        table(folder/name,rows)
    ready={(r['policy'],r['arm']):r for r in diag}
    lines=['# WildChat 80 题专家权重缓存真机对照','',
           f'固定 {cfg[0]} 条粗库、{cfg[1]} 条 LRU 细库及 a:m={cfg[2]}:{100-cfg[2]}。每个方法使用同一顺序的 80 道题，三轮计时。','',
           '| 专家替换 | 加载 | 完整请求 ms | decode ms/Token | 每题 decode 按需复制 | 每题 decode 预取复制 | 真实六专家全部就绪 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in results:
        d=ready[r['policy'],r['arm']]
        lines.append(f"| {r['policy']} | {r['arm']} | {r['request_ms']:.2f} | {r['decode_ms_per_token']:.3f} | {r['decode_demand_copies']:.1f} | {r['decode_prefetch_copies']:.1f} | {d['all6_rate']:.2%} |")
    lines+=['','以下为 decode ms/Token 配对差，负值表示候选更快。']
    for r in paired:
        if r['metric']=='decode_ms_per_token':
            verdict='两千次配对重采样的区间跨越或接触零。' if r['lo95']<=0<=r['hi95'] else ('本批请求中候选更快。' if r['hi95']<0 else '本批请求中候选更慢。')
            lines+=['',f"{r['candidate']} 减 {r['baseline']} 为 {r['difference']:+.3f}，95% 区间 [{r['lo95']:+.3f}, {r['hi95']:+.3f}]。{verdict}"]
    lines+=['','先在请求内平均三轮，再在类别内按请求配对重采样，八类等权，seed 17。区间描述固定暖缓存流。就绪率来自独立诊断，覆盖物理第 2–26 层。等待字段依据实际探针边界填写，未测项留空。',
            '','[逐组结果](system.csv) · [配对区间](paired.csv) · [独立就绪诊断](readiness.csv)']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic_json(folder/'complete.json',dict(passed=True,config_sha256=sha_file(root/'config.json'),
        screen_sha256=sha_file(root/'screen/complete.json'),workers=stage_hash,
        files={n:sha_file(folder/n) for n in ('summary.md','system.csv','by_request.csv','paired.csv','readiness.csv')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    run(parser.parse_args().root)
