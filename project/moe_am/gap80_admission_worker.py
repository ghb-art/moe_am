"""Interleaved paired repeat80 benchmark of Python and native speculative admission."""
import argparse
import copy
import csv
import gc
import hashlib
import io
import random
import tempfile
import time
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .gap80_worker import BLOCK, TOTAL, reference_predictions
from .paper_baselines1600 import require

RUN_ID = 'paired_speculative_admission'
VARIANTS = ('python', 'native')


def order_for(index):
    return VARIANTS[::-1] if index % 2 else VARIANTS


def diagnostic_indices(rows):
    categories = {}
    for i, row in enumerate(rows):
        categories.setdefault(row['category'], []).append(i)
    require(len(categories) == 8 and all(len(items) == 10 for items in categories.values()),
            'Expected eight categories with ten fixed repeat80 requests each')
    rng = random.Random(17)
    return sorted(rng.choice(categories[name]) for name in sorted(categories))


def checkpoint_boundary(position, total):
    # In addition to recovery every five requests, one held-out probe per category
    # needs its own exact pre-request fine state. Its payload is removed after use.
    return total == TOTAL and type(position) is int and 0 < position <= total


@contextmanager
def admission_times():
    """Record the public admission call on its real scheduler thread in diagnostics only."""
    from . import cpu_background_runtime as runtime
    actor = runtime.BackgroundArbiter
    original = actor._run
    samples = []
    def run(arbiter):
        issue = arbiter.cache.prefetch
        def measured(key, *, protected=()):
            start = time.perf_counter_ns()
            issued = issue(key, protected=protected)
            end = time.perf_counter_ns()
            samples.append((int(end-start), bool(issued)))
            return issued
        with patch.object(arbiter.cache, 'prefetch', measured):
            return original(arbiter)
    with patch.object(actor, '_run', run):
        yield samples


def summarize(index, row, variant, result, layers):
    def total(key):
        return sum(v[key] for v in layers.values())
    copies = total('demand_copies') + total('prefetch_copies')
    record = dict(index=index, id=row['id'], category=row['category'], variant=variant,
                  first_in_pair=(variant == order_for(index)[0]), decode_steps=result['decode_steps'],
                  decode_demand_copies=total('demand_copies'), decode_prefetch_copies=total('prefetch_copies'),
                  decode_transfer_bytes=copies * 17_301_504,
                  decode_acquire_cpu_ms=total('demand_acquire_wall_ns') / 1e6,
                  copy_stream_ms=total('copy_stream_ms'), prediction_core_ns=total('prediction_core_ns'),
                  predictions=total('predictions'), enqueue_to_id_ns=total('enqueue_to_ready_ns'),
                  generated_sha256=digest(result['generated_token_ids']),
                  peak_sample_bytes=result['_paper_gpu_sample']['cumulative_device_peak_bytes'],
                  cpu_rss_bytes=result['_paper_cpu_memory']['rss_bytes'],
                  cpu_pss_bytes=result['_paper_cpu_memory']['pss_bytes'])
    for name in ('request_ms','decode_ms','prefill_ms','text_ready_ms','tail_drain_ms',
                 'gpu_allocated_bytes','gpu_reserved_bytes','stop_reason','native_expert_sha256',
                 'prediction_sha256','inflight_max','gen2_collections'):
        record[name] = result[name]
    require(record['peak_sample_bytes'] <= 24_000_000_000, 'GPU memory sampling limit exceeded')
    return record


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import numpy as np
    import torch
    from paper80_optimization import core
    from paper80_v2 import batch, matcher, resident
    from . import (cache_followup_history as history, cache_followup_live as followup,
                   gap80_admission_adapter as adapter, gap80_admission_control as control,
                   paper1600_checkpoint as checkpoint, paper1600_live, paper1600_model,
                   paper1600_stream as stream, paper1600_system_worker as system,
                   paper_baselines1600 as baseline, paper_baselines_cache as cache,
                   paper_baselines_single as single, paper_baselines_worker as parent,
                   paper_wildchat_supervisor as supervisor)
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(control.EXECUTION.resolve()),
            'Unowned admission comparison job')
    job = read_json(path)
    require((job['stage'], job['policy'], job['arm'], job['round']) == ('bench80','none','local',0),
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
    variant, phase = 'python', 'warmup'
    original_build, original_stream = paper1600_model.build, stream.run

    def build(*args, **kwargs):
        values = original_build(*args, **kwargs)
        ctx, setup = values[0], values[-1]
        start = time.perf_counter()
        adapter.prepare(ctx)
        setup.update(native_admission_prepare_seconds=time.perf_counter()-start, common_cache='none',
                     history_capacity=[384,64], attention_percent=40, max_prefetch_inflight=1)
        handles['ctx'] = ctx
        return values

    def dispatch(ctx, layout, plan, cap, move, monitor, record, metadata, *, arm, maximum, **kwargs):
        require(arm == 'local', 'Both arms require the production local predictor')
        maximum = 9 if phase == 'warmup' else maximum
        with ExitStack() as scopes:
            bounds = scopes.enter_context(cache.decode_boundaries(ctx,expire=True))
            stats = scopes.enter_context(adapter.installed(ctx, audit=(phase != 'formal'))
                                        if variant == 'native' else nullcontext({}))
            if phase == 'diagnostic':
                scans, waits = scopes.enter_context(followup.gate_diagnostic(ctx,record['expert_ids'].tolist(),local=True))
                calls = scopes.enter_context(admission_times())
            before_gc = gc.get_stats()[2]['collections']
            result = followup.local_request(ctx,layout,plan,cap,move,monitor,record,metadata,maximum,handles['runner'])
            result['gen2_collections'] = gc.get_stats()[2]['collections']-before_gc
            bounds(result['decode_steps'])
        steps = result['decode_steps']
        if variant == 'native':
            physical = sum(t['kind']=='prefetch' for t in result['transfers'])
            require(stats['native_submitted'] == physical and stats['native_attempts'] >= physical,
                    'Native speculative submission count differs from physical copy receipts')
            result['admission'] = dict(stats)
        if phase == 'diagnostic':
            by_layer = followup.summarize_diagnostic(scans,waits,steps)
            require(sum(issued for _,issued in calls) == sum(t['kind']=='prefetch' for t in result['transfers']),
                    'Admission timer missed a speculative copy or counted one twice')
            result['diagnostic'] = dict(gate_pre_by_layer=by_layer, call_ns_issued=[v for v,ok in calls if ok],
                                        call_ns_refused=[v for v,ok in calls if not ok])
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
        histories = {'python':original_history,'native':fresh_history()}
        def checked(row,index):
            r = run_one(row,index)
            require(len(observed) == 1, 'Missing scheduler capacity receipt')
            r['inflight_max'] = observed.popleft()
            require(r['inflight_max'] in (0,1), 'One-copy limit exceeded')
            return r
        for variant in VARIANTS:
            ctx.cpu_history = histories[variant]
            warm = checked(seq[0],0)
            require(warm['decode_steps'] == min(8,len(meta[seq[0]['id']]['generated_token_ids'])-1), 'Warmup length differs')
            del warm
            ctx.cpu_history.reset_stream()
        def save(folder, end):
            return checkpoint.save(folder,histories['python'],None,stream_position=end,stream_total=TOTAL,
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
                batch_rows, extras = [], []
                phase = 'formal'
                for variant in order_for(index):
                    ctx.cpu_history = histories[variant]
                    r = checked(row,index)
                    layers = system._layer_summary(r,r['_paper_core_timing'])
                    item = summarize(index,row,variant,r,layers)
                    for name in ('native_submitted', 'native_attempts', 'cache_prefetch_calls', 'submission_lock_busy'):
                        item[name] = r.get('admission',{}).get(name)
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
                                           native_adapter=r.get('admission'),**r['diagnostic']))
                        del r
                        ctx.cpu_history = original_history
            return dict(formal=batch_rows,diagnostic=extras)
        def write_pair(folder,index,row,result):
            name = f'requests/{index:04d}.json'
            control.budget(2 << 20 if result['diagnostic'] else 1 << 14)
            atomic_json(folder/name,result)
            return [name]
        kw['binding'].update(method='paired_admission',common_cache='none',experiment_sha256=job['config_sha256'])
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
    measured, diagnostics = [], []
    for i,row in enumerate(rows):
        start = (i//BLOCK)*BLOCK
        folder = directory/f'block-{start:04d}-{min(start+BLOCK,TOTAL):04d}'
        rec = read_json(folder/f'requests/{i:04d}.json')
        require([v['variant'] for v in rec['formal']]==list(order_for(i))
                and all(v['id']==row['id'] for v in rec['formal']), 'Missing paired request')
        measured.extend(rec['formal']); diagnostics.extend(rec['diagnostic'])
    require(len(diagnostics)==16 and [v['index'] for v in diagnostics[::2]]==selected,'Incomplete diagnostics')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer,fieldnames=list(measured[0]))
    writer.writeheader(); writer.writerows(measured)
    system._atomic_bytes(out/'requests.csv',buffer.getvalue().encode())
    atomic_json(out/'diagnostics.json',diagnostics)
    atomic_json(out/'stream_response.json',artifact)
    files = {name:sha_file(out/name) for name in ('requests.csv','diagnostics.json','stream_response.json')}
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
