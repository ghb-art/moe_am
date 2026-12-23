"""Reproduce the paired width comparison from per-request measurements, using only Python stdlib."""
from argparse import ArgumentParser
from collections import Counter
import csv
from math import isclose
from pathlib import Path
from random import Random
from statistics import fmean, median

if __package__:
    from . import retrace_r6_diagnostics as diag
else:
    import retrace_r6_diagnostics as diag

read, check = diag.read, diag.check
WIDTHS = list(range(1,11))
DRAWS = 10000


def write_csv(path, table):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def block_interval(values):
    # Keep each contiguous eight-prompt cycle (one of each category) together.
    blocks = [[x for x in values[i:i+8] if x is not None] for i in range(0,160,8)]
    contributions = [(sum(b),len(b)) for b in blocks]
    random=Random(17)
    def draw():
        pairs=random.choices(contributions,k=20)
        return sum(s for s,n in pairs)/sum(n for s,n in pairs)
    estimates = sorted(draw() for i in range(DRAWS))
    return estimates[249],estimates[9749]


def process(root, output, timed_only=False):
    s, runs = diag.schedule(root)
    check(len(runs)>=20,'Waiting for two full passes')
    if not timed_only:
        seal=read(root/'complete.json')
        check(len(runs)==seal['fresh_processes']==30 and seal['passed'] and seal['requests']==4800,'No final receipt')
        from hashlib import sha256
        for name,sha in seal['files'].items():
            check(sha256((root/name).read_bytes()).hexdigest()==sha,name)
    diag.report(root,output)
    raw={(r['phase'],r['h']):list(diag.receipts(root,s,r)) for r in runs}
    with (output/'by_h.csv').open() as f:
        totals={(r['phase'],int(r['h'])):r for r in csv.DictReader(f)}
    summary=read(root/'summary.json')['arms']
    ref=raw['r1',1]
    ids=[r['id'] for r in ref]
    cats=[r['category'] for r in ref]
    steps=[r['decode_steps'] for r in ref]
    check(ids==s['ids'] and cats==cats[:8]*20 and len(set(cats))==8,'Unbalanced rounds')
    for m in runs:
        reset=m['reset']
        release=read(Path(m['guard_path'])/'release.json',m['release_sha256'])
        check(release['released'] and release['gpu_release']['verified']
              and not release['gpu_release']['remaining_owned_gpu'] and reset['synchronized']
              and reset['storage_zeroed'] and (reset['slots'],reset['online'],reset['offline'])==(428,64,384)
              and reset['verified_inputs']==160 and not any(reset['cleared'].values())
              and m['peak_bytes']<=13_000_000_000,'Invalid reset, memory or release')
        rows=raw[m['phase'],m['h']]
        check(steps==[r['decode_steps'] for r in rows] and cats==[r['category'] for r in rows],'Cohort changed')
        for a,b in zip(ref,rows,strict=True):
            check(all(a[k]==b[k] for k in ('generated_ids','stop_reason','native_sha256','prompt_routes_sha256',
                                            'model_input_sha256','source_input_sha256')),'Native generation changed')
    pairs, by_cat, table, by_block = [],[],[],[]
    perq={}
    for h in WIDTHS:
        perq[h]=[(a['decode_ms']+b['decode_ms'])/(2*n) if n else None
                 for a,b,n in zip(raw['r1',h],raw['r2',h],steps,strict=True)]
        for i,ms in enumerate(perq[h]):
            r=raw['r1',h][i]
            pairs.append(dict(h=h,request=i+1,category=cats[i],steps=steps[i],stop=r['stop_reason'],
                              ms_per_token=ms,r1=raw['r1',h][i]['decode_ms']/steps[i] if ms else None,
                              r2=raw['r2',h][i]['decode_ms']/steps[i] if ms else None,
                              recall_at_6_pct=r['recall'] if steps[i]>1 else None))
    for h in WIDTHS:
        a=summary[str(h)]
        x,y=[float(totals[p,h]['decode_ms_per_token']) for p in ('r1','r2')]
        mean=fmean(v for v in perq[h] if v is not None)
        check(isclose(mean,a['decode_ms_per_token']) and isclose((x+y)/2,mean),'Timing mismatch')
        diff=[v-u if v is not None else None for u,v in zip(perq[1],perq[h])]
        valid=[x for x in diff if x is not None]
        lo,hi=block_interval(diff)
        t=totals['formal',h]
        wait=float(totals['probe',h]['weight_wait_ms_per_token']) if not timed_only else None
        if wait is not None:
            check(isclose(wait,a['weight_wait_ms_per_token']),'Probe mismatch')
        table.append(dict(H=h,lookups_per_token=a['groups'],last_group=a['last_width'],
            round1_ms=x,round2_ms=y,decode_ms_per_token=mean,tokens_per_sec=1000/mean,
            recall_at_6_pct=a['recall'],exact_top6_pct=a['exact'],
            cpu_predictor_ms_per_token=a['predictor_core_ms_per_token'],
            demand_per_token=t['decode_demand_copies_per_token'],prefetch_per_token=t['decode_prefetch_copies_per_token'],
            wrong_prefetch_per_token=t['wrong_copies_per_token'],probe_weight_wait_ms_per_token=wait,
            r6_started=t['r6_started'],r6_rejected=t['r6_rejected'],r6_not_decided=t['r6_undecided'],
            mean_delta_vs_h1=fmean(valid),median_delta_vs_h1=median(valid),block_ci95_lo=lo,block_ci95_hi=hi,
            h1_faster=sum(d>0 for d in valid),paired_n=len(valid),full_request_ms=a['request_ms'],
            peak_GB=max(m['peak_bytes'] for m in runs if m['h']==h and m['phase']!='probe')/1e9))
        for cat in cats[:8]:
            idx=[i for i,x in enumerate(cats) if cat==x and steps[i]]
            by_cat.append(dict(H=h,category=cat,n=len(idx),ms_per_token=fmean(perq[h][i] for i in idx),
                               delta_vs_h1=fmean(diff[i] for i in idx),h1_faster=sum(diff[i]>0 for i in idx)))
        for i in range(0,160,40):
            v=[d for d in diff[i:i+40] if d is not None]
            by_block.append(dict(H=h,first=i+1,last=i+40,n=len(v),delta_vs_h1=fmean(v)))
    for title, rows in [('widths',table),('categories',by_cat),('paired',pairs),('blocks_vs_h1',by_block)]:
        write_csv(output/f'{title}.csv',rows)
    print('Verified',len(runs),'runs. Fastest by mean ms/token',min(table,key=lambda r:r['decode_ms_per_token'])['H'])
    print('H=2 minus H=1',table[1]['mean_delta_vs_h1'],table[1]['block_ci95_lo'],table[1]['block_ci95_hi'])


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--timed-only',action='store_true')
    args=parser.parse_args()
    process(args.root,args.output,args.timed_only)
