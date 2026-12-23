"""Counterfactual distance replacement from other policies' prefill metadata.

Runs on saved traces only. The source policy's entire physical-slot inventory
and each key's actual touched counter are retained, then sorted into the
distance policy's layer buckets. No expert tensor or model forward is involved.
All copies/fences after the observed-ready prefill are idealized as immediate.
"""
from collections import Counter,defaultdict
from contextlib import ExitStack
import copy
from pathlib import Path
import statistics
from unittest.mock import patch

from . import cache_layer_distance_exploration_v1 as sim
from . import cache_order_diagnostic_v1 as order
from .cache_replacement_launcher_v1 import input_manifest
from .cache_trace_analysis import read_events,read_trace,sha
from .common import atomic_json,read_json,sha_file
from .prefill_cache_snapshot_replay_v1 import ROOT,load_capture
from .prefill_cache_snapshot_v1 import POLICIES,SIM_POLICY,validate_metadata

OUTPUT=ROOT/'prefill_cross_policy_diagnostic_v1'
EXECUTION=Path('/opt/moe/data/execution/prefill_cross_policy_diagnostic_v1')
PRIOR_EXECUTION=Path('/opt/moe/data/execution/prefill_cache_snapshot_v1')
PRIOR_REPLAY=ROOT/'prefill_initialized_replay'
VARIANTS=('distance_own_prefill','distance_lru_prefill','distance_segmented_prefill',
          'distance_cold','lru_own_prefill','segmented_own_prefill')


def transplant(donor, reference):
    """Create a distance policy metadata view without changing donor slots."""
    validate_metadata(donor);validate_metadata(reference)
    if reference['policy']!='distance_first1' or donor['policy'] not in POLICIES:
        raise ValueError('Expected donor and real distance reference')
    for field in ('request_id','prompt_length','kv_length','first_generated_token_id','source'):
        if donor.get(field)!=reference.get(field):raise ValueError('Donor identity differs: '+field)
    if any(not x['ready'] for value in (donor,reference) for x in value['events']):
        raise ValueError('Unready snapshots cannot be treated as ready')
    result=copy.deepcopy(donor);result['policy']='distance_first1'
    ordered=sorted((s for s in result['slots'] if s['key'] is not None),key=lambda s:(s['touched'],s['index']))
    buckets={str(layer):[] for layer in range(1,27)}
    for slot in ordered:buckets[str(slot['key'][0])].append(list(slot['key']))
    native=reference['replacement']
    result['replacement']={'kind':'distance','buckets':buckets,'cursor':native['cursor'],
        'phase_layer':native['phase_layer'],'gate_known':native['gate_known'],
        'batch_order':[],'batch_offset':0,'starting_key':None}
    validate_metadata(result)
    if result['slots']!=donor['slots'] or result['mapping']!=donor['mapping']:
        raise RuntimeError('Transplant altered physical inventory')
    return result


def replay(item,events,policy,*,snapshot=None):
    """Record demand and prefetch by real decode step and physical layer."""
    if policy not in POLICIES:raise ValueError('Unknown policy')
    name=SIM_POLICY[policy]
    if snapshot is not None:
        validate_metadata(snapshot)
        if (snapshot['request_id']!=item['rid'] or snapshot['policy']!=policy
                or any(not x['ready'] for x in snapshot['events'])):
            raise ValueError('Snapshot cannot initialize this all-ready replay')
    cls={'lru_first1':sim.DemandLRU,'segmented192_first1':sim.SegmentedLRU,
         'distance_first1':sim.LayerDistanceLRU}[policy]
    old_init=cls.__init__;old_demand=cls.demand;old_prefetch=sim.prefetch_batch
    steps=defaultdict(Counter);step_layers=defaultdict(Counter);cursor=[0]
    def initialize(cache,*args,**kwargs):
        old_init(cache,*args,**kwargs)
        if snapshot is None:return
        slots=snapshot['slots'];rep=snapshot['replacement']
        if policy=='lru_first1':
            for slot in sorted((x for x in slots if x['key'] is not None),key=lambda x:(x['touched'],x['index'])):
                cache.entries[tuple(slot['key'])]=None
        elif policy=='segmented192_first1':
            for key in rep['probation']:cache.probation[tuple(key)]=None
            for key in rep['protected']:cache.protected[tuple(key)]=None
        else:
            for layer,keys in rep['buckets'].items():
                for key in keys:cache.buckets[int(layer)][tuple(key)]=None
            cache.size=sum(len(v) for v in cache.buckets.values());cache.cursor=rep['cursor']
    def demand(cache,keys):
        step,offset=divmod(cursor[0],26);layer=offset+1
        if any(key[0]!=layer for key in keys):raise ValueError('Unexpected physical layer order')
        fn=(order.sorted_distance_demand if policy=='distance_first1' else
            order.sorted_lru_demand if policy=='lru_first1' else old_demand)
        hits,misses=fn(cache,keys)
        for out in (steps[step],step_layers[(step,layer)]):
            out['demand_hits']+=hits;out['demand_misses']+=misses
        cursor[0]+=1
        return hits,misses
    def prefetch(cache,keys):
        step=cursor[0]//26
        before,admitted,evicted=old_prefetch(cache,keys)
        if keys:
            layer=keys[0][0]
            steps[step]['prefetch_loads']+=len(admitted)
            step_layers[(step,layer)]['prefetch_loads']+=len(admitted)
        return before,admitted,evicted
    with ExitStack() as stack:
        stack.enter_context(patch.object(cls,'__init__',initialize))
        stack.enter_context(patch.object(cls,'demand',demand))
        stack.enter_context(patch.object(sim,'prefetch_batch',side_effect=prefetch))
        total,layers=sim.run_request(item['rid'],item['steps'],item['fields'],events,name)
    if cursor[0]!=item['steps']*26:raise ValueError('Decode demand coverage differs')
    for field in ('demand_hits','demand_misses','prefetch_loads'):
        if sum(v[field] for v in steps.values())!=total[field]:raise ValueError('Per-step accounting differs')
        if sum(v[field] for v in step_layers.values())!=total[field]:raise ValueError('Per-layer accounting differs')
    for layer in range(1,27):
        for field in ('demand_hits','demand_misses','prefetch_loads'):
            if sum(step_layers[(s,layer)][field] for s in range(item['steps']))!=layers[layer][field]:
                raise ValueError('Target layer accounting differs')
    return total,steps,step_layers


def check_prior():
    from .prefill_cache_snapshot_launcher_v1 import hashes as prior_source_hashes
    capture=PRIOR_EXECUTION/'capture_complete.json';replay_receipt=PRIOR_EXECUTION/'replay_complete.json'
    if any(path.is_symlink() or not path.is_file() for path in (capture,replay_receipt)):
        raise ValueError('Missing prior capture or replay receipts')
    a,b=read_json(capture),read_json(replay_receipt)
    frozen_sources=prior_source_hashes()
    summary=PRIOR_REPLAY/'summary.json';data=PRIOR_REPLAY/'request_metrics.json'
    if (a.get('passed') is not True or b.get('passed') is not True or b.get('gpu_requested') is not False
            or a.get('source_sha256')!=frozen_sources or b.get('source_sha256')!=frozen_sources
            or b.get('capture_complete_sha256')!=sha_file(capture)
            or b.get('capture_receipt_sha256')!=a.get('capture_receipt_sha256')
            or b.get('summary_sha256')!=sha_file(summary) or b.get('outputs_sha256')!={'request_metrics.json':sha_file(data)}
            or b.get('ready_rows')!=15 or b.get('unready_rows')!=0):
        raise ValueError('Prior prefill replay was not fully verified')
    metadata,snapshots=load_capture()
    if a.get('capture_receipt_sha256')!=sha_file(ROOT/'receipts/prefill_cache_capture.json'):
        raise ValueError('Capture completion receipt differs')
    prior=read_json(data)
    keys={(x.get('request_id'),x.get('policy')) for x in prior}
    if (len(prior)!=15 or keys!={(rid,p) for rid in metadata['request_ids'] for p in POLICIES}
            or any(x.get('status')!='ideal_ready_replay' for x in prior)):
        raise ValueError('Prior replay request coverage differs')
    return metadata,snapshots,prior,{'capture_complete_sha256':sha_file(capture),'replay_complete_sha256':sha_file(replay_receipt),
        'prior_summary_sha256':sha_file(summary),'prior_metrics_sha256':sha_file(data),
        'timing_config_sha256':a.get('timing_config_sha256')}


def run():
    from .history_v2_budget import v2_budget
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():raise FileExistsError('Preserve previous diagnostics')
    v2_budget(16<<20,limit_bytes=24<<30)
    meta,snapshots,old,identity=check_prior();source=input_manifest()
    old_by={(x['request_id'],x['policy']):x for x in old};rows=[];layers=[];steps=[]
    for rid in meta['request_ids']:
        src=source['requests'][rid];n,fields=read_trace(Path(src['trace_path']),src['trace_sha256_expected'])
        path=Path(src['event_path'])
        if sha(path)!=src['event_sha256_expected']:raise ValueError('Prediction event SHA differs')
        item={'rid':rid,'steps':n,'fields':fields,'event_path':path};events=read_events(item)
        reference=snapshots[(rid,'distance_first1')]
        for policy in POLICIES:
            state=snapshots[(rid,policy)]
            if (state.get('source',{}).get('native_trace_sha256')!=src['trace_sha256_expected']
                    or state.get('source',{}).get('native_metadata_sha256')!=src['trace_metadata_sha256']
                    or state.get('source',{}).get('timing_config_sha256')!=identity.get('timing_config_sha256')
                    or state['first_generated_token_id']!=fields['input_token_ids'][0]):
                raise ValueError('Snapshot trace, token or timing identity differs')
        configurations=(('distance_own_prefill','distance_first1',reference),
            ('distance_lru_prefill','distance_first1',transplant(snapshots[(rid,'lru_first1')],reference)),
            ('distance_segmented_prefill','distance_first1',transplant(snapshots[(rid,'segmented192_first1')],reference)),
            ('distance_cold','distance_first1',None),
            ('lru_own_prefill','lru_first1',snapshots[(rid,'lru_first1')]),
            ('segmented_own_prefill','segmented192_first1',snapshots[(rid,'segmented192_first1')]))
        for variant,policy,state in configurations:
            total,by_step,by_layer=replay(item,events,policy,snapshot=state)
            row={'request_id':rid,'variant':variant,'decode_steps':n,
                'demand_misses':total['demand_misses'],'prefetch_loads':total['prefetch_loads'],
                'total_h2d_loads':total['demand_misses']+total['prefetch_loads']}
            if variant in ('distance_own_prefill','lru_own_prefill','segmented_own_prefill'):
                prior=old_by[(rid,policy)]
                if any(row[k]!=prior[k] for k in ('demand_misses','prefetch_loads','total_h2d_loads')):
                    raise ValueError('Original prefill replay mismatch: '+rid+' '+policy)
            rows.append(row)
            for step in range(n):
                s=by_step[step];steps.append({'request_id':rid,'variant':variant,'decode_step':step,
                    'demand_misses':s['demand_misses'],'prefetch_loads':s['prefetch_loads'],
                    'total_h2d_loads':s['demand_misses']+s['prefetch_loads']})
            for layer in range(1,27):
                chunks=[by_layer[(step,layer)] for step in range(n)]
                layers.append({'request_id':rid,'variant':variant,'layer':layer,
                    'demand_misses':sum(x['demand_misses'] for x in chunks),
                    'prefetch_loads':sum(x['prefetch_loads'] for x in chunks)})
    if len(rows)!=30:raise RuntimeError('Incomplete six-policy/five-request coverage')
    if check_prior()[3]!=identity:raise RuntimeError('Prior identities changed')
    v2_budget(4<<20,limit_bytes=24<<30)
    partial=OUTPUT.with_name(OUTPUT.name+'.partial');partial.mkdir(parents=True)
    for name,value in (('request_metrics.json',rows),('layer_metrics.json',layers),('step_metrics.json',steps)):
        atomic_json(partial/name,value)
    means={variant:{k:statistics.mean(r[k] for r in rows if r['variant']==variant)
           for k in ('demand_misses','prefetch_loads','total_h2d_loads')} for variant in VARIANTS}
    phases={variant:{phase:{k:statistics.mean(sum(x[k] for x in steps
                  if x['request_id']==rid and x['variant']==variant and predicate(x['decode_step']))
                  for rid in meta['request_ids'])
                  for k in ('demand_misses','prefetch_loads','total_h2d_loads')}
                  for phase,predicate in (('first_decode',lambda step:step==0),
                                          ('later_decode',lambda step:step>0))}
                  for variant in VARIANTS}
    by={(r['request_id'],r['variant']):r for r in rows}
    contrasts=[]
    for left,right in (('distance_lru_prefill','distance_own_prefill'),
                       ('distance_segmented_prefill','distance_own_prefill'),
                       ('distance_segmented_prefill','segmented_own_prefill'),
                       ('distance_lru_prefill','lru_own_prefill'),
                       ('distance_own_prefill','distance_cold')):
        for field in ('demand_misses','prefetch_loads','total_h2d_loads'):
            vals={rid:by[(rid,left)][field]-by[(rid,right)][field] for rid in meta['request_ids']}
            contrasts.append({'left':left,'right':right,'metric':field,'request_differences':vals,
                              'mean_difference':statistics.mean(vals.values())})
    report={'passed':True,'requests':len(meta['request_ids']),'variants':list(VARIANTS),'source':identity,
        'means':means,'decode_phase_totals_per_request':phases,'paired_differences':contrasts,'metadata_rule':'Keep donor physical slots/touched. Derive per-layer distance buckets by ascending touched; adopt real distance phase only.',
        'limitations':['counterfactual cross-forward prefill inventory: no real cache transfer or GPU execution',
            'first_decode is not a cold cache except for the explicitly cold-start variant',
            'prefill cost excluded from reported decode loads; compare real strategies including prefill separately',
            'later transfers and prediction assumed immediate; observed-ready boundary is non-atomic',
            'five previously inspected requests; descriptive exploratory results only'],
        'outputs_sha256':{name:sha_file(partial/name) for name in ('request_metrics.json','layer_metrics.json','step_metrics.json')}}
    atomic_json(partial/'summary.json',report);partial.rename(OUTPUT);return report


if __name__=='__main__':
    value=run();print('Completed',value['requests'],'requests')
