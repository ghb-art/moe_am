"""Independently check the D1 CSVs. Standard library only. No GPU, model or raw prompts."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import statistics

SOURCE = 'aac89ec54c656520b4c88a11fdd522dd4cecef2883e5c3321a1d808da38129a7'
INPUTS = {'deepseek':'a204773806be4c025f0a7f130a8dd44084b6202a76754e6353ad1f46cb3fb1ca',
          'qwen':'1b2ddbfec81529773905243999fc91c9c27a749127c85dd9dc04d24c8aad99b2'}
METHODS = ('promoe','finemoe','fate','dali','mixtral')
LIMIT = {'deepseek':13_000_000_000, 'qwen':24_000_000_000}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def match(r, field, expected):
    if expected is None:
        require(r[field]=='',field)
        return
    require(math.isclose(float(r[field]),expected,rel_tol=1e-10,abs_tol=1e-8),field)


def fingerprint(order):
    return sha256(json.dumps(order,separators=(',',':')).encode()).hexdigest()


def check_summary(rows, result):
    first, last, per_token = [], [], []
    steps, span, eos = 0, 0, 0
    for row in rows:
        for field in ('family','method','model','attempt','binding'):
            require(row[field]==result[field],field)
        tt, delta, total, count = [int(row[k]) for k in ('ttft_ns','token_span_ns','e2e_ns','decode_steps')]
        require(tt>0 and 0<=count<=64 and delta>=0 and (delta==0)==(count==0) and total==tt+delta,'clock')
        require(int(row['generated_tokens'])==count+1,'length')
        require(row['stop_reason']=='eos' or (count==64 and row['stop_reason'] in ('max_new_tokens','length')),'end')
        eos += row['stop_reason']=='eos'
        require(re.fullmatch('[0-9a-f]{64}',row['output_sha256']),'output hash')
        first.append(tt/1e6)
        last.append(total/1e6)
        if count:
            per_token.append(delta/count/1e6)
        steps+=count
        span+=delta
        match(row,'ttft_ms',first[-1])
        match(row,'e2e_ms',last[-1])
        match(row,'tpot_ms',per_token[-1] if count else None)
        require(float(row['drain_ms'])>=0,'negative drain')
        match(row,'request_ms',last[-1]+float(row['drain_ms']))
    match(result,'requests',len(rows))
    match(result,'generated_tokens',steps+len(rows))
    match(result,'decode_steps',steps)
    match(result,'valid_tpot',len(per_token))
    match(result,'eos_requests',eos)
    match(result,'weighted_tpot_ms',span/steps/1e6 if steps else None)
    match(result,'mean_generated_tokens',1+steps/len(rows))
    match(result,'e2e_total_s',math.fsum(last)/1000)
    match(result,'output_tokens_per_e2e_second',(len(rows)+steps)*1000/math.fsum(last))
    for k,vs in [('ttft',first),('tpot',per_token),('e2e',last)]:
        p95=statistics.quantiles(vs,n=100,method='inclusive')[94] if len(vs)>1 else next(iter(vs),None)
        for stat,x in [('mean',statistics.fmean(vs) if vs else None),
                       ('p50',statistics.median(vs) if vs else None), ('p95',p95)]:
            match(result,f'{k}_{stat}_ms',x)


def audit(folder, partial=False):
    def read(name):
        with (folder/(name+'.csv')).open(encoding='utf8',newline='') as stream:
            return list(csv.DictReader(stream))
    def key(row):
        return row['family'],row['method']
    req, groups, cats=read('per_request'),read('summary'),read('category')
    pairs={key(r) for r in groups}
    expected={(f,m) for f in INPUTS for m in METHODS}
    require(len(pairs)==len(groups)>0 and pairs<=expected and (partial or pairs==expected),'coverage')
    require(len({r['attempt'] for r in groups})==len(groups),'attempt reuse')
    require(len(req)==80*len(groups) and len(cats)==8*len(groups),'row count')
    by_pair=defaultdict(list)
    for r in req:
        by_pair[key(r)].append(r)
    for r in groups:
        pair=key(r)
        rows=by_pair[pair]
        require([int(x['index']) for x in rows]==list(range(80)),'request order')
        require(len({x['id'] for x in rows})==80,'question IDs')
        require(fingerprint([[x['id'],x['category'],x['source_input_sha256']] for x in rows])==SOURCE,'cohort')
        require(fingerprint([x['model_input_sha256'] for x in rows])==INPUTS[pair[0]],'model inputs')
        require(0<int(r['peak_sample_bytes'])<=int(r['budget_bytes'])==LIMIT[pair[0]],'memory')
        require(int(r['memory_samples'])>0,'sample count')
        check_summary(rows,r)
        subset=[x for x in cats if key(x)==pair]
        tags=Counter(x['category'] for x in rows)
        require(len(subset)==len(tags)==8 and set(tags.values())=={10} and {x['category'] for x in subset}==set(tags),'categories')
        for cat in subset:
            check_summary([x for x in rows if x['category']==cat['category']],cat)
    return {'complete':pairs==expected,'groups':len(groups),'requests':len(req),
            'categories_checked':len(cats),'tokens':sum(int(x['generated_tokens']) for x in req)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',default=Path(__file__).resolve().parent,type=Path)
    parser.add_argument('--partial',action='store_true')
    opts=parser.parse_args()
    print(json.dumps(audit(opts.folder,opts.partial)))
