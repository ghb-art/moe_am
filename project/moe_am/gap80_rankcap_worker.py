"""Paired Top-6 and Top-5 expert prefetch on the original no-reuse repeat80 stream."""
import argparse
import copy
import csv
import gc
import hashlib
import io
import tempfile
from collections import Counter, deque
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from .gap80_admission_worker import checkpoint_boundary, diagnostic_indices, summarize
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .gap80_worker import BLOCK, TOTAL, reference_predictions
from .paper_baselines1600 import require

RUN_ID = 'paired_rank_cap'
CAP = {'top6': 6, 'top5': 5}


def order_for(index):
    return ('top5', 'top6') if index % 2 else ('top6', 'top5')


def rank6_outcomes(result, limit, native):
    """Key sixth-rank outcomes to their target Token/layer after timing."""
    demands = Counter((c['step'],c['layer'],c['expert']) for c in result['transfers']
                      if c['kind']=='demand' and c['phase']=='decode')
    outcomes = {}
    physical_count = 0
    for event in result['gate_events']:
        step, layer = key = event['step'],event['target']
        ranked = tuple(event['schedule_ids'])
        started = {int(expert) for expert in event.get('started_generations',{})}
        require(key not in outcomes and 2<=layer<=26 and len(set(ranked))==len(ranked)==6
                and event['prefetch_top_k']==limit and started.issubset(ranked[:limit])
                and len(started)==event['new_prefetch_copies_started'],
                'Rank cap, physical receipt or full six-expert forecast differs')
        sixth = ranked[-1]
        selected = sixth in native[step][layer-1]
        demand = demands[(step,layer,sixth)]
        require(demand in (0,1) and (not demand or selected),
                'Unexpected sixth-rank physical demand copy')
        physical_count += len(started)
        outcomes[key] = (sixth, selected, sixth in started, bool(demand))
    require(physical_count==sum(c['kind']=='prefetch' for c in result['transfers'])
            and len(outcomes)==result['decode_steps']*25,
            'Rank receipts do not reconcile with forecasts or physical transfers')
    return outcomes


def compare_sixth(left, right):
    """Follow the SAME scored expert under the two actual executions."""
    require(left.keys()==right.keys(), 'Mismatch in paired forecast coordinates')
    counts = Counter(events=len(left), selected=0, top6_prefetched=0, top6_demand=0,
                     top5_demand=0, top6_prefetched_selected=0, prefetch_to_demand=0,
                     new_demand=0, avoided_demand=0)
    for key, (expert,selected,copied,old_demand) in left.items():
        e2,s2,p2,new_demand = right[key]
        require((expert,selected)==(e2,s2) and not p2, 'Sixth-ranked identity/routing or cap differs')
        counts.update(selected=int(selected), top6_prefetched=int(copied), top6_demand=int(old_demand),
                      top5_demand=int(new_demand), top6_prefetched_selected=int(copied and selected),
                      prefetch_to_demand=int(copied and not old_demand and new_demand),
                      new_demand=int(new_demand and not old_demand),
                      avoided_demand=int(old_demand and not new_demand))
    return dict(counts)


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import numpy as np
    import torch
    from paper80_optimization import core
    from paper80_v2 import batch, matcher, resident
    from . import (cache_followup_history as history, cache_followup_live as followup,
                   gap80_rankcap_policy as policy, gap80_rankcap_control as control,
                   gap80_probe, gap80_rankcap_probe as cause,
                   paper1600_checkpoint as checkpoint, paper1600_live, paper1600_model,
                   paper1600_stream as stream, paper1600_system_worker as system,
                   paper_baselines1600 as baseline, paper_baselines_cache as cache,
                   paper_baselines_single as single, paper_baselines_worker as parent,
                   paper_wildchat_supervisor as supervisor)
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(control.EXECUTION.resolve()),
            'Unowned rank-cap comparison job')
    job = read_json(path)
    require((job['stage'], job['policy'], job['arm'], job['round']) == ('rankcap80','none','local',0),
            'Unexpected comparison job')
    config_path = control.ROOT / 'config.json'
    cfg = read_json(config_path)
    require(sha_file(config_path) == job['config_sha256'] and digest(cfg) == job['binding']
            and sha_file(baseline.ROOT/'config.json') == cfg['baseline_config_sha256']
            and all(sha_file(control.PROJECT/rel) == sha for rel,sha in cfg['sources'].items()),
            'Frozen source or experiment configuration changed')
    base = read_json(baseline.ROOT/'config.json')
    h = base['history']
    require(base['sources'] == baseline.manifest() and (h['coarse'], h['fine'], h['attention_percent']) == (384,64,40)
            and base['prefetch_inflight'] == 1 and base['common_slots'] == 895, 'Wrong reference configuration')
    out = control.ROOT/'benchmark'
    require(not (out/'complete.json').exists(), 'Comparison already committed')
    out.mkdir(parents=True, exist_ok=True)
    def guard():
        check_lease(job['lease_path'])
    guard()
    torch.set_num_threads(1)
    source, inputs = followup.original_inputs('local', RUN_ID, job['lease_path'])
    rows, meta, _, order = inputs
    require(order == cfg['order_sha256'], 'Original request order differs')
    refs = reference_predictions(rows, order)
    selected = diagnostic_indices(rows)
    observed = deque()
    handles = {}
    variant, phase = 'top6', 'warmup'
    original_build, original_stream = paper1600_model.build, stream.run

    def build(*args, **kwargs):
        values = original_build(*args, **kwargs)
        ctx, setup = values[0], values[-1]
        setup.update(common_cache='none', prefetch_rank_caps=[6,5], history_capacity=[384,64],
                     attention_percent=40, max_prefetch_inflight=1)
        handles['ctx'] = ctx
        return values

    def dispatch(ctx, layout, plan, cap, move, monitor, record, metadata, *, arm, maximum, **kwargs):
        require(arm == 'local', 'Both arms require the production local predictor')
        maximum = 9 if phase == 'warmup' else maximum
        with ExitStack() as scopes:
            bounds = scopes.enter_context(cache.decode_boundaries(ctx,expire=True))
            limit = CAP[variant]
            scopes.enter_context(policy.installed(limit))
            if phase == 'diagnostic':
                scans, waits = scopes.enter_context(followup.gate_diagnostic(ctx,record['expert_ids'].tolist(),local=True))
                device = scopes.enter_context(gap80_probe.capture(ctx,record['id']))
                host = scopes.enter_context(cause.host_probe(ctx,record['id']))
            before_gc = gc.get_stats()[2]['collections']
            result = followup.local_request(ctx,layout,plan,cap,move,monitor,record,metadata,maximum,handles['runner'])
            result['gen2_collections'] = gc.get_stats()[2]['collections']-before_gc
            bounds(result['decode_steps'])
        steps = result['decode_steps']
        result['_rank6'] = rank6_outcomes(result,limit,record['expert_ids'][:steps].tolist())
        if phase == 'diagnostic':
            trace = device.resolve(result,record['expert_ids'])
            reasons = host.resolve(trace)
            result['diagnostic'] = dict(gate_pre_by_layer=followup.summarize_diagnostic(scans,waits,steps),
                                        backlog=cause.analyze(trace,limit,reasons))
        require(result['generated_token_ids'] == metadata['generated_token_ids'][:maximum]
                and steps == len(result['generated_token_ids']) - 1, 'Greedy sequence changed')
        expected_native = hashlib.sha256(record['expert_ids'][:steps].cpu().numpy().astype('<i8',copy=False).tobytes()).hexdigest()
        require(result['native_expert_sha256'] == expected_native, 'Native expert IDs changed')
        if phase != 'warmup':
            ref = refs[record['id']]
            result['prediction_sha256'] = followup._checked_predictions(result,True)
            require(result['stop_reason'] == metadata['stop_reason'] == ref['stop_reason']
                    and steps == int(ref['decode_steps']) and result['prediction_sha256'] == ref['prediction_sha256'],
                    'Prediction or generation differs from the sealed same-order repeat80')
        return result

    def paired_stream(directory, seq, *, arm, run_one, guard, **kw):
        nonlocal variant, phase
        ctx = handles['ctx']
        original_history = ctx.cpu_history
        def fresh_history():
            # Share the read-only bank, gates, kernels and lookup parameters. Each
            # arm owns its fine slots, LRU order, work buffers and completed set.
            clone = copy.copy(original_history)
            clone._request = None
            clone.reset_stream()
            for key, arr in original_history.state.coarse.items():
                require(np.shares_memory(arr,clone.state.coarse[key]), 'Replicated coarse payload')
            return clone
        histories = {'top6':original_history,'top5':fresh_history()}
        def checked(row,index):
            r = run_one(row,index)
            require(len(observed) == 1, 'Missing scheduler capacity receipt')
            r['inflight_max'] = observed.popleft()
            require(r['inflight_max'] in (0,1), 'One-copy limit exceeded')
            return r
        for variant in CAP:
            ctx.cpu_history = histories[variant]
            warm = checked(seq[0],0)
            require(warm['decode_steps'] == min(8,len(meta[seq[0]['id']]['generated_token_ids'])-1), 'Warmup length differs')
            del warm
            ctx.cpu_history.reset_stream()
        def save(folder, end):
            return checkpoint.save(folder,histories['top6'],None,stream_position=end,stream_total=TOTAL,
                                   random_state=None,budget=control.budget)
        def restore(folder, end):
            for obj in histories.values():
                receipt = checkpoint.restore(folder,obj,None,observe=guard)
                require(receipt['stream_position']==end, 'Wrong restored request stream')
        def pair(row,index):
            nonlocal phase,variant
            diagnostic = index in selected
            with ExitStack() as clean:
                if diagnostic and index:
                    scratch = Path(clean.enter_context(tempfile.TemporaryDirectory(prefix='probe-prefix-',dir=out)))
                    save(scratch,index)
                batch_rows, extras, rank = [], [], {}
                phase = 'formal'
                for variant in order_for(index):
                    ctx.cpu_history = histories[variant]
                    r = checked(row,index)
                    layers = system._layer_summary(r,r['_paper_core_timing'])
                    item = summarize(index,row,variant,r,layers)
                    item['first_in_pair'] = variant == order_for(index)[0]
                    rank[variant] = r['_rank6']
                    batch_rows.append(item)
                    del r
                if diagnostic:
                    phase = 'diagnostic'
                    for variant in reversed(order_for(index)):
                        ctx.cpu_history = fresh_history()
                        if index:
                            restored = checkpoint.restore(scratch,ctx.cpu_history,None,observe=guard)
                            require(restored['stream_position']==index,'Diagnostic prefix changed')
                        r = checked(row,index)
                        extras.append(dict(index=index,id=row['id'],category=row['category'],variant=variant,
                                           steps=r['decode_steps'],prediction_sha256=r['prediction_sha256'],
                                           **r['diagnostic']))
                        del r
                        ctx.cpu_history = original_history
            return dict(formal=batch_rows,diagnostic=extras,rank6=compare_sixth(rank['top6'],rank['top5']))
        def write_pair(folder,index,row,result):
            name = f'requests/{index:04d}.json'
            control.budget(8 << 20 if result['diagnostic'] else 1 << 14)
            atomic_json(folder/name,result)
            return [name]
        kw['binding'].update(method='paired_rankcap',common_cache='none',experiment_sha256=job['config_sha256'])
        kw.update(write_result=write_pair,save_checkpoint=save,restore_checkpoint=restore)
        try:
            with patch.object(stream,'BLOCK_SIZE',BLOCK),patch.object(checkpoint,'_boundary',checkpoint_boundary):
                return original_stream(directory,seq,arm=arm,run_one=pair,guard=guard,**kw)
        finally:
            ctx.cpu_history = original_history

    with ExitStack() as stack:
        stack.enter_context(patch.object(supervisor,'budget',control.budget))
        stack.enter_context(patch.multiple(system,ROOT=control.ROOT,preflight=lambda _: inputs))
        stack.enter_context(patch.object(paper1600_model,'build',build))
        stack.enter_context(patch.object(stream,'run',paired_stream))
        stack.enter_context(cache.installed('none'))
        stack.enter_context(single.installed(observed))
        for component in (core,matcher):
            stack.enter_context(component.installed())
        stack.enter_context(parent._local_scheduler('none'))
        for component in (batch,resident):
            stack.enter_context(component.installed())
        stack.enter_context(history.installed(Path(h['bank_root']),384,64,40,guard))
        handles['runner'] = resident._runner()
        stack.enter_context(patch.object(paper1600_live,'run',dispatch))
        artifact = system.run(source,guard)
    guard()
    require(artifact['completed'] == TOTAL and artifact['blocks'] == TOTAL//BLOCK, 'Paired stream incomplete')
    setup = read_json(artifact['attempt_setup_path'])
    require(sha_file(artifact['attempt_setup_path'])==artifact['attempt_setup_sha256']
            and setup['allocation']['gpu_slot_count']==895 and setup['allocation']['resident_layers']==[]
            and setup['allocator_limit_bytes']==22_000_000_000 and setup['cuda_sample_target_bytes']==24_000_000_000,
            'Model residency or budget differs')
    directory = control.ROOT/'system/repeat80'/RUN_ID/'local'
    measured, diagnostics, ranked = [], [], []
    for i,row in enumerate(rows):
        start = (i//BLOCK)*BLOCK
        folder = directory/f'block-{start:04d}-{min(start+BLOCK,TOTAL):04d}'
        rec = read_json(folder/f'requests/{i:04d}.json')
        require([v['variant'] for v in rec['formal']]==list(order_for(i))
                and all(v['id']==row['id'] for v in rec['formal']), 'Missing paired request')
        measured.extend(rec['formal']); diagnostics.extend(rec['diagnostic'])
        ranked.append(dict(index=i, id=row['id'], category=row['category'], **rec['rank6']))
    require(len(diagnostics)==16 and [v['index'] for v in diagnostics[::2]]==selected,'Incomplete diagnostics')
    for name, data in (('requests.csv',measured),('rank6_by_request.csv',ranked)):
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer,fieldnames=list(data[0]))
        writer.writeheader(); writer.writerows(data)
        system._atomic_bytes(out/name,buffer.getvalue().encode())
    atomic_json(out/'diagnostics.json',diagnostics)
    atomic_json(out/'stream_response.json',artifact)
    files = {name:sha_file(out/name) for name in ('requests.csv','rank6_by_request.csv','diagnostics.json','stream_response.json')}
    ledger = {p.parent.name:sha_file(p) for p in sorted(directory.glob('block-*/commit.json'))}
    require(len(ledger)==TOTAL//BLOCK,'Missing formal block')
    atomic_json(out/'complete.json',dict(passed=True,stage=job['stage'],policy='none',arm='local',round=0,
                binding=job['binding'],completed=len(measured),request_pairs=TOTAL,diagnostic_executions=len(diagnostics),
                selected_indices=selected,order_sha256=order,stream_path=str(directory),ledger=ledger,files=files))
    atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],
                stage=job['hint_stage'],resources_closed=True,completed=len(measured),at=now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('worker',))
    parser.add_argument('--job',type=Path,required=True)
    worker(parser.parse_args().job)
