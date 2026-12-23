"""Causal past-demand features versus next-token native expert demand.

This CPU-only retrospective association audit does not select or run a cache
policy. No future ID enters feature construction. The five previously viewed
requests are exploratory, not independent confirmation or a timing test.
"""
from collections import Counter,defaultdict
from pathlib import Path
import statistics

from .cache_replacement_launcher_v1 import input_manifest
from .common import atomic_json,check_lease,read_json,sha_file
from .pinned_hot_trace_audit import (MANIFEST,checked_sha,read_native_ids,select_training,
                                     verify_manifest_bindings)
from .prefill_cross_policy_diagnostic_v1 import check_prior
from .prefill_oracle_lower_bound_v2 import validate_guard_root,commit_partial
from .selected_layer_real_timing_config_v1 import validate_selection
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT

ROOT=Path('/opt/moe/data/results/cache_temporal_feature_diagnostic_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_temporal_feature_diagnostic_v1')
FEATURES=('frequency8','frequency16','recency','prior')


def per_document_frequency(traces):
    result={}
    for rid,steps in traces.items():
        if not steps:raise ValueError('Native trajectory empty')
        result[rid]=[{expert:sum(expert in step[layer] for step in steps)/len(steps)
                      for expert in range(64)} for layer in range(26)]
    return result


def training_prior(frequencies,groups,training_ids,excluded_group=None):
    allowed=[rid for rid in training_ids if groups[rid]!=excluded_group]
    if not allowed:raise ValueError('No out-of-group historical requests')
    return [{expert:sum(frequencies[rid][layer][expert] for rid in allowed)/len(allowed)
             for expert in range(64)} for layer in range(26)]


def frequency_bin(n):return str(n) if n<4 else '4+'


def age_bin(age):
    if age is None:return 'never'
    if age==1:return '1'
    if age<=3:return '2-3'
    if age<=8:return '4-8'
    if age<=16:return '9-16'
    return '17+'


def analyze_request(steps,prior):
    if len(steps)<2 or len(prior)!=26:raise ValueError('Need adjacent tokens and 26 prior layers')
    rows=[]
    for layer in range(26):
        past=[];last={};stats={phase:defaultdict(Counter) for phase in ('early','warm')}
        hits={phase:Counter() for phase in ('early','warm')}
        for t in range(1,len(steps)):
            previous=steps[t-1][layer]
            if len(previous)!=6 or len(set(previous))!=6 or any(type(e) is not int or not 0<=e<64 for e in previous):
                raise ValueError('Invalid prior native Top6')
            past.append(frozenset(previous))
            for expert in previous:last[expert]=t-1
            f8=Counter(e for ids in past[-8:] for e in ids);f16=Counter(e for ids in past[-16:] for e in ids)
            ages={e:t-last[e] if e in last else None for e in range(64)}
            ranked_prior=sorted(range(64),key=lambda e:(-prior[layer][e],e))
            prior_rank={e:i for i,e in enumerate(ranked_prior)}
            scored={'frequency8':sorted(range(64),key=lambda e:(-f8[e],e))[:6],
                    'frequency16':sorted(range(64),key=lambda e:(-f16[e],e))[:6],
                    'recency':sorted(range(64),key=lambda e:(ages[e] if ages[e] is not None else 10**9,e))[:6],
                    'prior':ranked_prior[:6]}
            # The real current Token is used only after all features/ranks are fixed.
            actual=steps[t][layer]
            if len(actual)!=6 or len(set(actual))!=6 or any(type(e) is not int or not 0<=e<64 for e in actual):
                raise ValueError('Invalid next native Top6')
            truth=set(actual);phase='warm' if t>=16 else 'early';hits[phase]['events']+=1
            for feature in FEATURES:hits[phase][feature+'_top6_overlap']+=len(truth&set(scored[feature]))
            for expert in range(64):
                bins={'frequency8':frequency_bin(f8[expert]),'frequency16':frequency_bin(f16[expert]),
                    'recency':age_bin(ages[expert]),'prior':('rank1-8' if prior_rank[expert]<8 else
                            'rank9-16' if prior_rank[expert]<16 else 'rank17-64')}
                for feature,label in bins.items():
                    c=stats[phase][(feature,label)];c['candidates']+=1;c['actual_demand']+=int(expert in truth)
        values={}
        for phase in ('early','warm'):
            bins=[{'feature':feature,'bin':label,'candidates':c['candidates'],'actual_demand':c['actual_demand']}
                  for (feature,label),c in sorted(stats[phase].items())]
            values[phase]={'events':hits[phase]['events'],
                'top6_overlap_sum':{feature:hits[phase][feature+'_top6_overlap'] for feature in FEATURES},'bins':bins}
        rows.append({'layer':layer+1,'phases':values})
    return rows


def summarize(rows):
    """Equal requests within each layer, no aggregation across tasks or layers."""
    out=[]
    for split in ('training_loo_group','heldout_exploratory'):
        for layer in range(1,27):
            subset=[r for r in rows if r['split']==split and r['layer']==layer]
            for phase in ('early','warm'):
                for feature in FEATURES:
                    available=[r['phases'][phase] for r in subset if r['phases'][phase]['events']]
                    if available:
                        out.append({'split':split,'layer':layer,'phase':phase,'feature':feature,
                            'kind':'top6_overlap','bin':None,'requests':len(available),
                            'mean_request_rate':statistics.mean(v['top6_overlap_sum'][feature]/(6*v['events']) for v in available)})
                    labels=sorted({b['bin'] for v in available for b in v['bins'] if b['feature']==feature})
                    for label in labels:
                        counts=[next((b for b in v['bins'] if b['feature']==feature and b['bin']==label),None) for v in available]
                        counts=[c for c in counts if c is not None and c['candidates']]
                        out.append({'split':split,'layer':layer,'phase':phase,'feature':feature,
                            'kind':'demand_probability','bin':label,'requests':len(counts),
                            'mean_request_rate':statistics.mean(c['actual_demand']/c['candidates'] for c in counts)})
    return out


def run(lease):
    from .history_v2_budget import v2_budget
    if not lease:raise ValueError('CPU guard lease required')
    check_lease(lease);validate_guard_root(ROOT);v2_budget(32<<20,limit_bytes=24<<30)
    selection=validate_selection();metadata,_,_,prior_receipt=check_prior();source=input_manifest()
    manifest=read_json(MANIFEST);manifest_sha=sha_file(MANIFEST);cfg_path=TIMING_ROOT/'run_config.json';cfg=read_json(cfg_path)
    if (sha_file(cfg_path)!=prior_receipt['timing_config_sha256'] or cfg.get('inputs',{}).get(str(MANIFEST))!=manifest_sha
            or set(metadata['request_ids'])!=set(manifest['timing_request_ids'])):
        raise ValueError('Fixed source identity differs')
    verify_manifest_bindings(manifest,cfg['inputs'])
    train,excluded=select_training(manifest['traces'],manifest['timing_request_ids'])
    if len(train)!=45 or len(excluded)!=5:raise ValueError('Expected 45 training and 5 excluded documents')
    ids=[r['id'] for r in train];groups={r['id']:r['document_group'] for r in manifest['traces']};traces={}
    for r in manifest['traces']:
        check_lease(lease);rid=r['id'];entry=source['requests'][rid]
        if (r['trace_path']!=entry['trace_path'] or r['trace_sha256']!=entry['trace_sha256_expected']
                or r['metadata_sha256']!=entry['trace_metadata_sha256']
                or checked_sha(r['trace_path'],lease)!=r['trace_sha256']):raise ValueError('Trace identity differs: '+rid)
        traces[rid]=read_native_ids(r['trace_path'],lease)
    frequencies=per_document_frequency({rid:traces[rid] for rid in ids});rows=[];folds={}
    for rid in [*ids,*manifest['timing_request_ids']]:
        check_lease(lease);is_train=rid in frequencies;excluded_group=groups[rid] if is_train else None
        valid=[x for x in ids if groups[x]!=excluded_group];folds[rid]={'prior_request_count':len(valid),
            'prior_excluded_group':excluded_group}
        if is_train and any(groups[x]==groups[rid] for x in valid):raise RuntimeError('Prior group leakage')
        prior=training_prior(frequencies,groups,ids,excluded_group)
        for row in analyze_request(traces[rid],prior):
            rows.append({'request_id':rid,'split':'training_loo_group' if is_train else 'heldout_exploratory',**row})
    if len(rows)!=50*26 or input_manifest()!=source or check_prior()[3]!=prior_receipt or sha_file(MANIFEST)!=manifest_sha:
        raise ValueError('Coverage or frozen input changed')
    v2_budget(16<<20,limit_bytes=24<<30);partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    for name,value in (('per_request_layer.json',rows),('layer_feature_summary.json',summarize(rows)),
                       ('folds.json',{'training_ids':ids,'excluded':excluded,'folds':folds})):
        atomic_json(partial/name,value)
    result={'passed':True,'training_requests':45,'exploratory_requests':5,'layers':26,'source':prior_receipt,
        'selection':selection,'manifest_sha256':manifest_sha,'features':list(FEATURES),
        'feature_definition':'past 8/16 completed tokens; distance since last same-layer native selection (not cache hit); equal-document native prior',
        'phase_definition':'early target positions 1..15, warm target positions >=16',
        'prior_scope':'training requests leave out their complete same-document group; five exploratory requests use only 45 training requests',
        'predeclared_candidate_rules':[
            'Within the existing probation region evict the unpinned resident with minimum prior-16-token demand count; ties use existing SLRU age. If no probation candidate, use existing protected-region fallback.',
            'Same candidate but break equal prior-16-token counts by lower fixed 45-document same-layer prior, then existing SLRU age.'],
        'limitations':['next Token Gate is ground-truth label only, never a causal input',
            'prospective candidates must protect predicted prefetch admissions at E0 and actual full Top6 only after the true Gate',
            'top6 overlap and marginal bin association do not establish cache evictions or performance versus SLRU',
            'five held-out requests were previously viewed repeatedly and are exploratory',
            'candidate rules are hypotheses only: no cache-policy replay is performed here',
            'no expert prefetch, GPU inference, cache footprint or runtime is measured'],
        'outputs_sha256':{name:sha_file(partial/name) for name in
            ('per_request_layer.json','layer_feature_summary.json','folds.json')}}
    atomic_json(partial/'summary.json',result);commit_partial(ROOT,partial);return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--lease-path',required=True)
    print('Completed feature audit:',run(p.parse_args().lease_path)['training_requests'],'training requests')
