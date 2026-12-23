"""Non-causal offline demand-load lower bound, *not* an executable policy.

Future native Top-6 sets are fully revealed. The initial cache is the real
segmented-policy prefill inventory; prefill cost is excluded. Each complete
native batch is pinned and, on a miss, the unpinned resident whose next actual
batch access lies furthest in the future is evicted. Prediction, transfer time,
concurrency, computation and prefetch are deliberately absent.
"""
from collections import Counter, defaultdict, deque
from pathlib import Path

from .cache_replacement_launcher_v1 import input_manifest
from .cache_trace_analysis import read_trace
from .common import atomic_json, sha_file
from .prefill_cross_policy_diagnostic_v1 import check_prior
from .prefill_cache_snapshot_v1 import validate_metadata

ROOT=Path('/opt/moe/data/results/prefill_oracle_lower_bound_v2')
EXECUTION=Path('/opt/moe/data/execution/prefill_oracle_lower_bound_v2')
CAPACITY=320


def validate_guard_root(root):
    """The launcher alone may precreate this empty output directory."""
    root=Path(root);partial=root.with_name(root.name+'.partial')
    if (root.is_symlink() or not root.is_dir() or any(root.iterdir())
            or partial.is_symlink() or partial.exists()):
        raise FileExistsError('Expected guard-created empty output directory and no partial')


def commit_partial(root,partial):
    root=Path(root);partial=Path(partial)
    if partial!=root.with_name(root.name+'.partial') or partial.is_symlink() or not partial.is_dir():
        raise ValueError('Invalid partial directory')
    if root.is_symlink() or not root.is_dir() or any(root.iterdir()):
        raise FileExistsError('Output root changed before commit')
    # Atomic replacement of an empty directory on the same filesystem.
    partial.rename(root)


def belady(batches, initial, capacity):
    """Minimum demand loads for fixed initial keys, ideal instantaneous I/O.

    All keys in each batch must coexist before that batch completes. Ties for
    equal next-use batch are resolved deterministically by key. For a full
    cache, exchanging a later-next-use resident for an earlier-next-use one
    cannot increase the next required loads: the displaced later key is not
    needed until at least the earlier key's next demand. Repeating that
    exchange yields the furthest-next-use eviction, with the current batch
    pinned. The synthetic exhaustive test independently checks the claim.
    """
    if type(capacity) is not int or capacity < 1:raise ValueError('Invalid capacity')
    cache=set(initial)
    if len(cache)>capacity:raise ValueError('Initial cache exceeds capacity')
    future=defaultdict(deque);normalized=[]
    for i, batch in enumerate(batches):
        value=set(batch)
        if not value or len(value)!=len(batch) or len(value)>capacity:
            raise ValueError('Invalid or oversized demand batch')
        normalized.append(value)
        for key in value:future[key].append(i)
    rows=[];never=len(normalized)+1
    for i,required in enumerate(normalized):
        for key in required:
            if not future[key] or future[key].popleft()!=i:raise RuntimeError('Future index corrupted')
        misses=required-cache
        for key in sorted(misses):
            if len(cache)==capacity:
                unpinned=cache-required
                if not unpinned:raise RuntimeError('Pinned batch leaves no eviction candidate')
                victim=max(unpinned,key=lambda x:(future[x][0] if future[x] else never,x))
                cache.remove(victim)
            cache.add(key)
        if len(cache)>capacity or not required<=cache:raise RuntimeError('Batch pin violated')
        rows.append({'demand_hits':len(required)-len(misses),'demand_loads':len(misses)})
    return rows


def batches_from_trace(steps,fields):
    values=fields['expert_ids']; result=[]
    if len(values)!=steps*26*6:raise ValueError('Native trace geometry differs')
    for step in range(steps):
        for layer in range(1,27):
            start=(step*26+layer-1)*6;ids=values[start:start+6]
            if len(set(ids))!=6 or any(type(x) is not int or not 0<=x<64 for x in ids):
                raise ValueError('Invalid native Top-6')
            result.append([(layer,x) for x in ids])
    return result


def run():
    from .history_v2_budget import v2_budget
    validate_guard_root(ROOT)
    v2_budget(8<<20,limit_bytes=24<<30)
    metadata,snapshots,prior,identity=check_prior();manifest=input_manifest()
    old={(r['request_id'],r['policy']):r for r in prior};rows=[];layers=[];tokens=[]
    for rid in metadata['request_ids']:
        entry=manifest['requests'][rid]
        n,fields=read_trace(Path(entry['trace_path']),entry['trace_sha256_expected'])
        snap=snapshots[(rid,'segmented192_first1')];validate_metadata(snap)
        if (snap['source']['native_trace_sha256']!=entry['trace_sha256_expected']
                or snap['source']['native_metadata_sha256']!=entry['trace_metadata_sha256']
                or snap['source']['timing_config_sha256']!=identity['timing_config_sha256']
                or snap['first_generated_token_id']!=fields['input_token_ids'][0]
                or any(not e['ready'] for e in snap['events'])):
            raise ValueError('Prefill, trace, token or timing identity differs')
        initial={tuple(slot['key']) for slot in snap['slots'] if slot['key'] is not None}
        if len(snap['slots'])!=CAPACITY or len(initial)!=sum(slot['key'] is not None for slot in snap['slots']):
            raise ValueError('Initial slot inventory differs')
        batches=batches_from_trace(n,fields);metrics=belady(batches,initial,CAPACITY)
        total=sum(x['demand_loads'] for x in metrics);actual=old[(rid,'segmented192_first1')]
        if (actual['demand_misses']!=actual['real_decode_demand_misses']
                or actual['prefetch_loads']!=actual['real_decode_prefetch_loads']):
            raise ValueError('Prior segmented replay does not match its recorded real trial')
        if total>actual['total_h2d_loads']:raise ValueError('The lower bound exceeds real segmented recorded loads')
        rows.append({'request_id':rid,'decode_steps':n,'initial_resident':len(initial),'oracle_demand_loads':total,
            'segmented_real_decode_demand_loads':actual['real_decode_demand_misses'],
            'segmented_real_decode_prefetch_loads':actual['real_decode_prefetch_loads'],
            'segmented_real_decode_total_loads':actual['real_decode_demand_misses']+actual['real_decode_prefetch_loads'],
            'segmented_replay_total_loads':actual['total_h2d_loads']})
        for layer in range(1,27):
            layers.append({'request_id':rid,'layer':layer,'oracle_demand_loads':sum(metrics[step*26+layer-1]['demand_loads'] for step in range(n))})
        for step in range(n):
            tokens.append({'request_id':rid,'decode_step':step,'oracle_demand_loads':sum(x['demand_loads'] for x in metrics[step*26:(step+1)*26])})
    if len(rows)!=5 or check_prior()[3]!=identity:raise ValueError('Prior identity or request count changed')
    if input_manifest()!=manifest:raise ValueError('Native source manifest changed')
    partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    for name,value in (('per_request.json',rows),('per_layer.json',layers),('per_token.json',tokens)):
        atomic_json(partial/name,value)
    report={'passed':True,'request_count':len(rows),'source':identity,'capacity':CAPACITY,
        'scope':'non-causal theoretical offline lower bound on decode expert loads given actual segmented prefill contents',
        'assumptions':['full future ground-truth Top-6 available to oracle, impossible at inference time',
            'entire demand batch simultaneously pinned; deterministic tie does not affect load count',
            'no speculative prefetch; prefill cost excluded; transfer time, computation and concurrency ignored',
            'same initial cache and demand sequence, but oracle cannot be deployed causally',
            'difference from recorded loads is not a runtime or speedup estimate'],
        'oracle_total_loads':sum(x['oracle_demand_loads'] for x in rows),
        'recorded_segmented_total_loads':sum(x['segmented_real_decode_total_loads'] for x in rows),
        'outputs_sha256':{name:sha_file(partial/name) for name in ('per_request.json','per_layer.json','per_token.json')}}
    atomic_json(partial/'summary.json',report);commit_partial(ROOT,partial);return report


if __name__=='__main__':
    report=run();print('Oracle audit completed:',report['request_count'],'requests')
