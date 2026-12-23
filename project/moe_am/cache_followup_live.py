"""Guarded 895-slot WildChat worker. One process runs one complete warm stream."""
import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import csv
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

from .common import atomic_json, check_lease, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_wildchat_cache_followup_v1')
EX = Path('/opt/moe/data/execution') / ROOT.name


def require(condition, text):
    if not condition:
        raise ValueError(text)


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, separators=(',', ':'),
                                     sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_job(job):
    scope = job['stage']
    require(scope in ('smoke','timing','diagnose') and job['arm'] in ('local','demand')
            and job['policy'] in ('lru','recent16','decay8','slru'), 'Unknown follow-up group')
    r = job['round']
    require(type(r) is int and r in (range(3) if scope=='timing' else (0,)),
            'Invalid measured round')
    out = ROOT/'runs'/scope/job['policy']/job['arm']/f'r{r}'
    require(Path(job['output']) == out and out.resolve() == out, 'Wrong follow-up output')
    require(isinstance(job['binding'], dict) and job['binding'], 'Missing upstream binding')
    require(Path(job['bank_root']) == Path('/opt/moe/data/results/deepseek_history_bank_grid40_weighted_v2'),
            'Unknown sealed history study')
    return out


def _checked_predictions(result, local):
    """Hash scored predictions and selected coordinates only after draining the worker."""
    count = result['decode_steps']
    predictions = result['prediction_events']
    if not local:
        require(not predictions, 'Demand arm published a prediction')
        return ''
    matches = result['resident_matches']
    require(len(matches)==count and len(predictions)==count*25, 'Missing local prediction events')
    fields = ('step','layer','candidate','candidate_source','candidate_publish_seq',
              'legal_publish_cutoff','score','fallback_reason')
    rows=[]
    for t,e in enumerate(matches):
        require((e['step'],e['layer']) == (t,1), 'Wrong resident match position')
        rows.append([e[k] for k in fields])
    for n,e in enumerate(predictions):
        require((e['step'],e['layer']) == (n//25,2+n%25), 'Wrong nonresident forecast position')
        ids=e['ids']
        require(len(ids)==6 and len(set(ids))==6 and all(0<=i<64 for i in ids),
                'Invalid forecast IDs')
        if e['candidate_source']=='fine' and e['candidate'] is not None:
            require(0 < e['candidate_publish_seq'] <= e['legal_publish_cutoff'],
                    'Unpublished fine match')
        rows.append([*([e[k] for k in fields]),list(ids)])
    return fingerprint(rows)


def observe_ids(cache, layer, ids, query, *, local):
    """Read the same copy-ready predicate from the concurrent or model-owned cache."""
    from paper80_gate_readiness import inspect_expert
    require(len(ids)==6 and len(set(ids))==6 and all(0<=i<64 for i in ids),
            'Invalid six native expert IDs')
    if local:
        with cache._metadata_lock:
            return [inspect_expert(cache,layer,e,query) for e in ids]
    # The demand arm has no background writer or reservation protocol. Check model
    # ownership before querying the already allocated slots without mutating LRU.
    cache._check()
    states=[]
    for e in ids:
        slot=cache._by_key.get((layer,e))
        if slot is None:
            states.append('missing_or_reserved')
        else:
            require(slot.key==(layer,e),'Inconsistent demand slot mapping')
            complete,_=query(slot.transfer)
            states.append('unknown' if complete is None else 'ready' if complete else 'copy_pending')
    return states


@contextmanager
def gate_diagnostic(ctx, labels, *, local):
    """Observe readiness at Gate-pre and bracket actual deferred compute-stream waits."""
    from .top4_readiness_probe import _query
    from .local_prefetch_13g_runtime import _step
    from .shared_during_copy import PreparedLeases

    torch = ctx.torch
    rows, waits = {}, []
    # Each event is recorded at most once before its timestamp has been resolved.
    def probe(layer):
        def hook(module, args):
            req=ctx.sink._bound()
            step=_step(req.observer)
            if step is None:
                return
            states=observe_ids(req.cache,layer,labels[step][layer-1],_query,local=local)
            require((step,layer) not in rows,'Repeated Gate check')
            rows[step,layer]=states
        return hook

    old = PreparedLeases.acquire
    def acquire(leases,key):
        index=leases.offset
        slot=leases.base._slots[leases.leases[index]._index]
        if slot.transfer is None:
            return old(leases,key)
        before=leases.dependency_events
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record(ctx.model_stream)
        value=old(leases,key)
        end.record(ctx.model_stream)
        if leases.dependency_events!=before:
            waits.append((key[0],start,end))
        return value

    with ExitStack() as stack:
        for l in range(1,27):
            stack.callback(ctx.modules[l][2].gate.register_forward_pre_hook(probe(l)).remove)
        stack.enter_context(patch.object(PreparedLeases,'acquire',acquire))
        yield rows, waits


def summarize_diagnostic(scans, waits, steps):
    require(set(scans)=={(s,l) for s in range(steps) for l in range(1,27)},'Incomplete Gate observations')
    by_layer={l:dict(checks=0,ready=0,copy_pending=0,missing_or_reserved=0,unknown=0,
                     all6_ready=0,wait_brackets=0,wait_bracket_ms=0.) for l in range(1,27)}
    for (s,l),states in scans.items():
        out=by_layer[l]
        require(len(states)==6,'Invalid readiness width')
        out['checks']+=1
        out['all6_ready']+=int(states.count('ready')==6)
        for state in states:
            out[state]+=1
    for l,start,end in waits:
        require(end.query(),'Deferred model dependency still executing at request retirement')
        by_layer[l]['wait_brackets']+=1
        by_layer[l]['wait_bracket_ms']+=start.elapsed_time(end)
    return by_layer


def local_request(ctx,layout,plan,cap,move,guard,record,metadata,maximum,base_runner):
    """Operational scored path. Reference routed labels remain checked in the native runner.

    Cross-policy prediction equality uses the new locked-weight stream's digest. The old
    reference labels predict with different banks and weights and cannot be used for that.
    """
    from . import paper1600_fate as fate, paper1600_local as local, paper1600_live as live
    live._require_common_scheduler()
    history=ctx.cpu_history
    with ExitStack() as stack:
        stack.enter_context(local.installed(ctx))
        stack.enter_context(fate.scored_sink())
        result=base_runner(ctx, layout, plan, cap, move, guard, record, metadata,
                           mode='background',maximum=maximum,reference=None,audit=False)
    history.retire_request(record,result['decode_steps'])
    result['arm']='local'
    return result


def original_inputs(arm, stage, lease):
    """Revalidate every frozen source and native artifact, allowing new sibling modules."""
    from . import paper1600_source_manifest as src
    from . import paper1600_run_control as control, paper1600_system_worker as system
    expected=read_json(control.ROOT/'config.json')['source_sha256']
    actual=src.current()
    inventory={name:actual.get(name) for name in expected}
    require(inventory==expected, 'Legacy scientific sources changed')
    # The legacy verifier asserts equality of directory listings. Its original inventory
    # remains byte-identical; newly added modules are bound separately by this experiment.
    with patch.object(src,'current',return_value=inventory):
        context=control.preflight()
        original_job=control.make_job(dict(kind='system',scope='repeat80',arm=arm,run_id=stage,cold=False),
                                      context,lease)
        reference=system.preflight(original_job)
    return original_job,reference


def worker(job_path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    import torch

    from cache_policy_study.followup_policy import Policy, installed as install_policy
    from paper80_optimization import core, live
    from paper80_v2 import batch, matcher, resident
    from paper80_single_inflight import policy as one
    from . import cache_followup_history as history, paper1600_live, paper1600_model
    from . import paper1600_stream, paper1600_system_worker as system
    from . import paper_wildchat_supervisor as supervisor

    job=read_json(job_path)
    out=validate_job(job)
    require(Path(job_path).resolve().is_relative_to(EX.resolve()),'Expected guarded job in execution tree')
    require(not (out/'complete.json').exists(),'Stream already committed; controller must use its receipt')
    out.mkdir(parents=True,exist_ok=True)
    lease=job['lease_path']
    guard=lambda: check_lease(lease)
    guard()
    torch.set_num_threads(1)
    run_id = f"cf_{job['stage']}_{job['policy']}_r{job['round']}"
    original_job,(rows,meta,refroot,order_sha)=original_inputs(job['arm'],run_id,lease)
    old_budget=supervisor.budget
    def budget(extra=0):
        return old_budget(extra,root=ROOT,execution=EX)
    budget(2<<20)
    local = job['arm']=='local'
    measured_rows=[]; layer_rows=[]
    shared={}; observed=deque()
    original_demand=paper1600_live.run
    original_build=paper1600_model.build
    phase=job['stage']
    progress=out/'progress.json'
    wall={}
    logical_state=Policy(job['policy'])

    def build(*args,**kwargs):
        result=original_build(*args,**kwargs)
        ctx=result[0]
        require(ctx.expert_slot_engine.slot_count==895 and result[2].cache_payload_bytes==15_484_846_080
                and result[3].allocator_limit_bytes==22_000_000_000
                and result[3].total_process_target_bytes==24_000_000_000,
                'Unexpected physical cache')
        setup=result[-1]
        setup.update(expert_cache_policy=job['policy'],expert_metadata_reset='after warmup, then warm across requests',
                     order_source='paper1600 repeat80',max_prefetch_inflight=1 if local else 0)
        if local:
            active=ctx.cpu_history
            require(len(active.coordinates)==job['coarse'] and active.state.capacity==job['fine']
                    and active.bindings['attention_percent']==job['attention_percent'],
                    'Physical prediction history differs from the locked capacity/weight')
            setup['prior']['history']=f"fixed coarse{job['coarse']} and LRU{job['fine']}"
            setup['retrieval_attention_percent']=job['attention_percent']
            setup['upstream_binding']=job['binding']
        shared['ctx']=ctx
        return result

    def dispatch(ctx,layout,plan,cap,move,monitor,record,metadata,*,arm,maximum,reference,audit):
        require(arm==job['arm'] and not audit,'Unexpected original evaluation mode')
        maximum=9 if shared['short'] else 65
        state=shared['state']
        before=state.total_updates
        diagnostic=None
        with ExitStack() as s:
            if job['policy'] != 'lru':
                s.enter_context(install_policy(ctx,state))
            if phase=='diagnose' and not shared['warm']:
                diagnostic=s.enter_context(gate_diagnostic(ctx,record['expert_ids'].tolist(),local=local))
            if local:
                result=local_request(ctx,layout,plan,cap,move,monitor,record,metadata,maximum,
                                     shared['base_runner'])
            else:
                result=original_demand(ctx,layout,plan,cap,move,monitor,record,metadata,arm='demand',
                                       maximum=maximum,reference=None,audit=False)
        steps=result['decode_steps']
        require(result['generated_token_ids']==metadata['generated_token_ids'][:maximum],
                'Generated token IDs no longer agree with the sealed native references')
        if job['policy']!='lru':
            require(state.total_updates-before==steps*25,'Missing or duplicate decode frequency updates')
        if diagnostic is not None:
            result['_ready']=summarize_diagnostic(*diagnostic,steps)
        return result

    def stream_run(_legacy_output,seq,*,arm,run_one,guard,**_kwargs):
        nonlocal logical_state
        ctx=shared['ctx']
        # A single real 8-step warmup out of band in every cell. Drop logical state only,
        # retain the same pinned CPU expert storage, CUDA allocations and compiled kernels.
        shared.update(short=True,warm=True,state=logical_state)
        warm_start=time.perf_counter()
        warm_result=run_one(seq[0],0)
        require(warm_result['decode_steps']==min(8,max(0,len(meta[seq[0]['id']]['generated_token_ids'])-1)),
                'Unexpected number of warmup decode forwards')
        del warm_result
        if local:
            require(len(observed)==1 and observed.popleft()<=1,'Warmup exceeded single prefetch limit')
            ctx.cpu_history.reset_stream()
        ctx.expert_slot_engine.reset_stream()
        logical_state=Policy(job['policy'])
        wall['warmup_and_reset_ms']=(time.perf_counter()-warm_start)*1000.
        shared.update(short=(phase=='smoke'),warm=False,state=logical_state)
        selected=seq[:2] if phase=='smoke' else seq
        stream_start=time.perf_counter()
        for i,row in enumerate(selected):
            guard()
            result=run_one(row,i)
            steps=result['decode_steps']
            pred_sha=_checked_predictions(result,local)
            inflight=observed.popleft() if local else 0
            require(not observed and inflight in (0,1),'Single-inflight accounting failed')
            layers=system._layer_summary(result,result['_paper_core_timing'])
            def total(k):
                return sum(v[k] for v in layers.values())
            copies=total('prefetch_copies')+total('demand_copies')
            diag=result.get('_ready')
            if diag is not None:
                for layer in range(1,27):
                    layer_rows.append(dict(index=i,id=row['id'],layer=layer,**diag[layer]))
            sample=result['_paper_gpu_sample']['cumulative_device_peak_bytes']
            require(sample<=24_000_000_000,'Sampled GPU memory exceeded 24,000,000,000 bytes')
            measured_rows.append(dict(index=i,id=row['id'],category=row['category'],decode_steps=steps,
                request_ms=result['request_ms'],decode_ms=result['decode_ms'],prefill_ms=result['prefill_ms'],
                text_ready_ms=result['text_ready_ms'],tail_drain_ms=result['tail_drain_ms'],
                decode_demand_copies=total('demand_copies'),decode_prefetch_copies=total('prefetch_copies'),
                decode_transfer_bytes=copies*17_301_504,
                decode_acquire_cpu_ms=total('demand_acquire_wall_ns')/1e6,
                decode_wait_ms=(sum(v['wait_bracket_ms'] for v in diag.values()) if diag is not None else None),
                copy_stream_ms=total('copy_stream_ms'),prediction_core_ns=total('prediction_core_ns'),
                predictions=total('predictions'),enqueue_to_id_ns=total('enqueue_to_ready_ns'),
                inflight_max=inflight,device_sample_peak=sample,
                gpu_allocated_bytes=result['gpu_allocated_bytes'],gpu_reserved_bytes=result['gpu_reserved_bytes'],
                cpu_rss_bytes=result['_paper_cpu_memory']['rss_bytes'],
                native_expert_sha256=result['native_expert_sha256'],
                generated_sha256=fingerprint(result['generated_token_ids']),stop_reason=result['stop_reason'],
                prediction_sha256=pred_sha))
            del result
            if (i+1)%10==0 or i+1==len(selected):
                atomic_json(progress,dict(completed=i+1,total=len(selected),committed=False,updated=now()))
        wall['continuous_ms']=(time.perf_counter()-stream_start)*1000.
        if job['policy']!='lru' and phase!='smoke':
            require(logical_state.victim_calls>0,'No successful live policy substitution in a measured stream')
        return dict(completed=len(selected),arm=arm)

    with ExitStack() as stack:
        stack.enter_context(patch.object(supervisor,'budget',budget))
        # system.run reuses its original preflight result, and writes only its original setup
        # and post-cleanup timing artifacts under our independent experiment root.
        stack.enter_context(patch.multiple(system, ROOT=ROOT, preflight=lambda _: (rows,meta,refroot,order_sha)))
        stack.enter_context(patch.object(paper1600_model,'build',build))
        stack.enter_context(patch.object(paper1600_stream,'run',stream_run))
        if local:
            for m in (core,matcher,live,batch,resident):
                stack.enter_context(m.installed())
            stack.enter_context(one.installed(observed))
            stack.enter_context(history.installed(Path(job['bank_root']),job['coarse'],job['fine'],
                                                  job['attention_percent'],guard))
            shared['base_runner']=resident._runner()
        stack.enter_context(patch.object(paper1600_live,'run',dispatch))
        artifact=system.run(original_job,guard)
    # Cleanup of all borrowed streams, attachments, model context and sampled guard precedes
    # publication. A sealed CSV can be recovered independently of the scheduler's release proof.
    torch.cuda.synchronize()
    guard()
    setup_path=Path(artifact['attempt_setup_path'])
    setup=read_json(setup_path)
    require(setup['allocator_limit_bytes']==22_000_000_000 and setup['cuda_sample_target_bytes']==24_000_000_000,
            'Changed allocator/sample budgets')
    require(len(measured_rows)==(2 if phase=='smoke' else 80),'Incomplete valid stream')
    write_csv(out/'requests.csv',measured_rows)
    files={'requests.csv':sha_file(out/'requests.csv')}
    if layer_rows:
        write_csv(out/'layers.csv',layer_rows)
        files['layers.csv']=sha_file(out/'layers.csv')
    atomic_json(out/'complete.json',dict(passed=True,stage=phase,policy=job['policy'],arm=job['arm'],
        round=job['round'],rows=len(measured_rows),binding=job['binding'],files=files,order_sha256=order_sha,
        setup_path=str(setup_path),setup_sha256=sha_file(setup_path),coarse=job['coarse'],fine=job['fine'],
        attention_percent=job['attention_percent'],wall=wall,
        note='continuous_ms includes per-request reference read, postflight checks and maintenance; '
             'diagnostic wait brackets time actual deferred model-stream dependencies including event overhead and launch gaps',
        victim_calls=logical_state.victim_calls,decode_layer_updates=logical_state.total_updates,
        worker_cleanup_seconds=artifact['resource_cleanup_wall_seconds']))
    if job.get('completion_hint'):
        atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],
            stage=job['hint_stage'],resources_closed=True,completed=len(measured_rows),at=now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('worker',))
    parser.add_argument('--job',type=Path,required=True)
    worker(parser.parse_args().job)
