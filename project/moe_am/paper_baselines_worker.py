"""Real native-forward worker for one WildChat predictor and cache mode."""
import argparse
from contextlib import ExitStack, contextmanager
import inspect
import json
from pathlib import Path
from textwrap import dedent
import time
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import paper_baselines1600 as control
from . import paper_baselines_cache as cache


def _verify_no_cache_scheduler(selected):
    from .cache_ablation_policy import NoCrossTokenReuse

    if (not isinstance(selected, NoCrossTokenReuse)
            or selected.resident_depth != 0 or selected._by_key
            or selected._layer_slot_counts != cache.original.COUNTS):
        raise ValueError('The no-cache scheduler requires empty, expiring expert mappings')


@contextmanager
def _local_scheduler(mode):
    """Apply the original batching rules to a genuinely empty expert cache."""
    from paper80_optimization import live
    if mode != 'none':
        with live.installed():
            yield
        return
    original = dedent(inspect.getsource(live.installed.__wrapped__))
    before = ("                    if (cache.resident_depth != 1 or cache.layer_capacity(1) != 64\n"
              "                            or not cache.verify_resident()):\n"
              "                        raise RuntimeError('Resident layer bypass requires all 64 physical experts')")
    if original.count(before) != 1:
        raise RuntimeError('The original local scheduler constructor changed')
    scope = dict(live.installed.__wrapped__.__globals__, _verify_no_cache_scheduler=_verify_no_cache_scheduler)
    adapted = original.replace('@contextmanager\n', '', 1).replace(
        before, '                    _verify_no_cache_scheduler(cache)', 1)
    exec(compile(adapted, __file__+'<empty-cache-scheduler>', 'exec'), scope)
    from . import prefetch_serial_prefill as prefill
    raw = dedent(inspect.getsource(prefill.acquire_prefill))
    check = "if key[0] == 1 and callable(getattr(cache, 'verify_resident', None)):"
    if raw.count(check) != 1:
        raise RuntimeError('Original serial prefill residency check changed')
    namespace = dict(prefill.acquire_prefill.__globals__)
    exec(compile(raw.replace(check,
                 "if key[0] <= getattr(cache, 'resident_depth', 0) and callable(getattr(cache, 'verify_resident', None)):"),
                 __file__+'<explicit-prefill-resident-depth>', 'exec'), namespace)
    with patch.object(prefill, 'acquire_prefill', namespace['acquire_prefill']):
        with contextmanager(scope['installed'])():
            yield


def source_inputs(arm, run_id, lease):
    from . import paper1600_run_control as old, paper1600_system_worker as system
    from . import paper1600_source_manifest as source
    expected = read_json(old.ROOT/'config.json')['source_sha256']
    actual = source.current()
    matched = {name: actual.get(name) for name in expected}
    control.require(matched == expected, 'The previously sealed scientific sources changed')
    with patch.object(source, 'current', return_value=matched):
        old_context = old.preflight()
        job = old.make_job(dict(kind='system', scope='main', arm=arm, run_id=run_id, cold=False),
                           old_context, lease)
        inputs = system.preflight(job)
    return job, inputs


def quality(steps, native_events, forecasts, prediction):
    targets = range(2, 27)
    native = {(e['decode_step'], e['target_layer']): set(e['native_selected_experts'])
              for e in native_events}
    observed = {}
    for row in forecasts:
        key = row['step'], row['layer']
        if key[1] == 1:
            continue
        ids = tuple(row['ids'])
        if key in observed or key not in native or len(ids) > 6 or len(ids) != len(set(ids)):
            raise ValueError('Invalid prediction identity or duplicate expert')
        observed[key] = ids
    if not prediction:
        if forecasts:
            raise ValueError('On-demand control used a predictor')
        return None, None
    def empty():
        return dict(count=0, intersect_sum=0, exact_sum=0, missing=0)
    output = {name: empty() for name in ('first', 'main')}
    output['layers'] = {str(target): {name: empty() for name in ('first', 'main')}
                        for target in targets}
    raw = bytearray()
    for step in range(steps):
        scope = 'main' if step else 'first'
        for target in targets:
            key = step, target
            ids = observed.get(key, ())
            if any(type(expert) is not int or not 0 <= expert < 64 for expert in ids) or len(native[key]) != 6:
                raise ValueError('Invalid expert ID or native route size')
            for part in (output[scope], output['layers'][str(target)][scope]):
                part['count'] += 1
                part['intersect_sum'] += len(native[key].intersection(ids))
                part['exact_sum'] += set(ids) == native[key]
                part['missing'] += not ids
            raw.extend(sorted(ids))
            raw.extend([255]*(6-len(ids)))
    return output, raw


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    from collections import deque
    from . import (cache_followup_history as history, cache_followup_live as followup,
                   paper1600_cache, paper1600_checkpoint, paper1600_live, paper1600_model,
                   paper1600_stream, paper1600_system_worker as system,
                   paper_baselines_live as live, paper_wildchat_supervisor as supervisor)
    from paper80_optimization import core
    from . import paper_baselines_single as one
    from paper80_v2 import batch, matcher, resident

    path = Path(path)
    control.require(path.is_file() and not path.is_symlink()
                    and path.resolve().is_relative_to(control.EXECUTION.resolve()), 'Unowned job')
    job = read_json(path)
    phase, mode, method = job['stage'], job['policy'], job['arm']
    config_path = control.ROOT/'config.json'
    cfg = read_json(config_path)
    control.require(job['config_sha256'] == sha_file(config_path)
                    and job['binding'] == digest(cfg) and cfg['sources'] == control.manifest(),
                    'Changed source or configuration')
    control.require(cfg == json.loads(json.dumps(
        control.configuration(cfg['upstream_sha256']))), 'Changed frozen cohort/calibration')
    out = control.cell(control.ROOT, phase, mode, method)
    control.require(not (out/'complete.json').exists(), 'Already committed cell')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    lease = job['lease_path']
    guard = lambda: check_lease(lease)
    guard()
    arm = method if method in ('demand', 'local') else 'fate'
    run_id = f'{phase}_{mode}_{method}'
    original_job, (rows, metadata, refroot, order_sha) = source_inputs(arm, run_id, lease)
    stream_path = control.ROOT/'system/main'/run_id/arm
    original_build, original_run = paper1600_model.build, paper1600_live.run
    original_stream = paper1600_stream.run
    arc = cache.ArcState() if mode == 'arc' else None
    history_config = cfg['history']
    shared = dict(short=False)

    def build(*args, **kwargs):
        assembled = original_build(*args, **kwargs)
        ctx, setup = assembled[0], assembled[-1]
        shared['ctx'] = ctx
        if arm == 'fate':
            shared['predictor'] = live.prepare(ctx, method,
                                  defaults_path=control.SPEC_ROOT/'defaults.safetensors')
        setup.update(comparison_method=method, common_cache=mode, warm_across_requests=mode != 'none',
                     resident_layers=[1] if mode != 'none' else [], max_prefetch_inflight=method != 'demand',
                     input_sha256=cfg['input_sha256'])
        return assembled

    def dispatch(ctx, layout, plan, cap, move, monitor, record, meta, *, arm, maximum, reference, audit):
        maximum = 9 if shared['short'] else maximum
        with cache.decode_boundaries(ctx, expire=mode == 'none') as boundaries:
            if method == 'local':
                result = followup.local_request(ctx,layout,plan,cap,move,monitor,
                                               record,meta,maximum,shared['local_runner'])
            elif method == 'demand':
                result = original_run(ctx,layout,plan,cap,move,monitor,record,meta,
                                      arm=arm,maximum=maximum,reference=None,audit=False)
            else:
                result = live.run_request(ctx,layout,plan,cap,move,monitor,record,meta,
                                          prepared=shared['predictor'],maximum=maximum,
                                          reference=reference if method == 'fate' else None,
                                          audit=False,no_reuse=mode == 'none')
                result['_comparison_core_timing'] = result['_paper_core_timing']
            result['reuse_lifetime_checks'] = boundaries(result['decode_steps'])
        if result['generated_token_ids'] != meta['generated_token_ids'][:maximum]:
            raise ValueError('Comparison changed real greedy generation')
        if maximum == 65 and result['stop_reason'] != meta['stop_reason']:
            raise ValueError('Comparison changed stop reason')
        result['arm'] = method
        return result

    def write_result(folder, index, row, result, *, native_events, budget):
        score, raw = quality(result['decode_steps'], native_events,
                             result.get('prediction_events', ()), method != 'demand')
        layers = system._layer_summary(result, result.get('_comparison_core_timing',
                                                         result['_paper_core_timing']))
        summary = {k: result.get(k) for k in (
            'request_id','arm','decode_steps','stop_reason','native_expert_sha256',
            'decode_ms','prefill_ms','request_ms','text_ready_ms','tail_drain_ms',
            'generated_token_ids','gpu_allocated_bytes','gpu_reserved_bytes','reuse_lifetime_checks')}
        predictions_digest = None
        key = f'requests/{index:04}'
        paths = [key+'/summary.json']
        # Six byte IDs per event. 255 encodes a missing forecast position.
        if raw is not None:
            import gzip
            import hashlib
            predictions_digest = hashlib.sha256(raw).hexdigest()
            data = gzip.compress(raw, compresslevel=3, mtime=0)
            budget(len(data)+(1<<14))
            paths.append(key+'/predictions.bin.gz')
            system._atomic_bytes(folder/paths[-1], data)
        else:
            budget(1<<14)
        summary.update(category=row['category'], cache_mode=mode, layers=layers, prediction_quality=score,
                       prediction_sha256=predictions_digest, cpu_memory=result['_paper_cpu_memory'],
                       gpu_sample=result['_paper_gpu_sample'], pinned_memory=result['_paper_pinned_memory'],
                       predictor_transport=(result.get('queue') or {}).get('inputs'),
                       map_maintenance_ns=result.get('map_maintenance_ns'),
                       total_physical_copies=len(result.get('transfers', ())))
        atomic_json(folder/paths[0], summary)
        return paths

    def stream_run(output, seq, *, arm, run_one, guard, **kwargs):
        ctx = shared['ctx']
        warm_started = time.perf_counter()
        shared['short'] = True
        warm = run_one(seq[0], 0)
        control.require(warm['decode_steps'] == min(8, len(metadata[seq[0]['id']]['generated_token_ids'])-1),
                        'Wrong warmup decode length')
        del warm
        if method != 'demand':
            control.require(len(observed) == 1 and observed.popleft() in (0,1),
                            'Warmup did not use the shared single-inflight policy')
        if method == 'local':
            ctx.cpu_history.reset_stream()
        if mode != 'none':
            ctx.expert_slot_engine.reset_stream()
            arc.reset()
        if arm == 'fate':
            shared['predictor'] = live.prepare(ctx, method,
                                  defaults_path=control.SPEC_ROOT/'defaults.safetensors')
        shared['short'] = phase == 'smoke'
        warm_seconds = time.perf_counter()-warm_started
        selected = seq[:2] if phase == 'smoke' else seq
        def seal(folder, end):
            folder.mkdir(parents=True, exist_ok=True)
            payload = {}
            if method == 'local':
                paper1600_checkpoint.save(folder/'fine', ctx.cpu_history, None,
                    stream_position=end, stream_total=len(selected), random_state=None,
                    budget=control.budget)
                payload['fine_sha256'] = sha_file(folder/'fine/checkpoint.json')
            elif arm == 'fate':
                bank = shared['predictor'].predictor
                if method in ('finemoe', 'moe_infinity'):
                    control.budget(20<<20)
                    bank.snapshot(folder/'maps.npz')
                    payload['maps_sha256'] = sha_file(folder/'maps.npz')
            payload.update(stream_position=end, mode=mode, method=method)
            if arc is not None:
                payload.update(arc=arc.snapshot(), gpu=ctx.expert_slot_engine.snapshot_metadata())
            atomic_json(folder/'checkpoint.json', payload)
            return {'position': end, 'path': str(folder/'checkpoint.json')}

        def restore(folder, end):
            payload = read_json(folder/'checkpoint.json')
            control.require(payload['stream_position'] == end and payload['mode'] == mode
                            and payload['method'] == method, 'Wrong comparison checkpoint')
            if method == 'local':
                control.require(sha_file(folder/'fine/checkpoint.json') == payload['fine_sha256'],
                                'Changed fine history checkpoint')
                paper1600_checkpoint.restore(folder/'fine', ctx.cpu_history, None, observe=guard)
            if 'maps_sha256' in payload:
                control.require(sha_file(folder/'maps.npz') == payload['maps_sha256'],
                                'Changed probability/activation history checkpoint')
                shared['predictor'] = live.prepare(ctx, method, maps_path=folder/'maps.npz',
                                      defaults_path=control.SPEC_ROOT/'defaults.safetensors')
            if arc is not None:
                arc.restore(payload['arc'])
                ctx.expert_slot_engine.restore_checkpoint(payload['gpu'], observe=guard)

        def counted(row, index):
            result = run_one(row,index)
            if method != 'demand':
                control.require(len(observed) == 1 and observed.popleft() in (0,1),
                                'Shared single-inflight policy did not execute')
            if phase == 'smoke' and result['decode_steps']:
                control.require(result['decode_steps'] == min(8, len(metadata[row['id']]['generated_token_ids'])-1),
                                'Smoke did not use the same native decode')
            return result

        kwargs['binding'].update(method=method, cache_mode=mode, config_sha256=job['config_sha256'])
        kwargs.update(save_checkpoint=seal, restore_checkpoint=restore)
        result = original_stream(output, selected, arm=arm, run_one=counted, guard=guard, **kwargs)
        result['warmup_seconds'] = warm_seconds
        return result

    observed = deque()
    with ExitStack() as stack:
        stack.enter_context(patch.object(supervisor, 'budget', control.budget))
        stack.enter_context(patch.multiple(system, ROOT=control.ROOT,
                            preflight=lambda _: (rows,metadata,refroot,order_sha),
                            _write_result=write_result))
        stack.enter_context(patch.object(paper1600_model, 'build', build))
        stack.enter_context(patch.object(paper1600_stream, 'run', stream_run))
        stack.enter_context(cache.installed(mode, arc))
        if arm != 'demand':
            stack.enter_context(one.installed(observed))
        if arm == 'local':
            for module in (core,matcher):
                stack.enter_context(module.installed())
            stack.enter_context(_local_scheduler(mode))
            for module in (batch,resident):
                stack.enter_context(module.installed())
            stack.enter_context(history.installed(Path(history_config['bank_root']),
                                history_config['coarse'], history_config['fine'],
                                history_config['attention_percent'],guard))
            shared['local_runner'] = resident._runner()
        stack.enter_context(patch.object(paper1600_live, 'run', dispatch))
        artifact = system.run(original_job, guard)
    guard()
    count = 2 if phase == 'smoke' else 1600
    control.require(artifact['completed'] == count, 'Incomplete stream')
    ledger = {path.name+'/commit.json': sha_file(path/'commit.json')
              for path in sorted(stream_path.glob('block-*'))}
    control.require(len(ledger) == (count+79)//80, 'Incomplete block ledger')
    result_path = out/'stream_response.json'
    atomic_json(result_path, artifact)
    atomic_json(out/'complete.json', dict(passed=True,stage=phase,policy=mode,arm=method,round=0,
                binding=job['binding'], completed=count, files={result_path.name:sha_file(result_path)},
                stream_path=str(stream_path), ledger=ledger, order_sha256=order_sha,
                stream_sha256=sha_file(stream_path/'stream.json')))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'],identity=job['identity'],
                stage=job['hint_stage'],resources_closed=True,completed=count,at=now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('worker',))
    parser.add_argument('--job', required=True)
    worker(parser.parse_args().job)
