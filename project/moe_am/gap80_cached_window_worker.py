"""Trace Top-5 prefetch with the first routed layer resident and warm layered LRU."""
import argparse
import gzip
import hashlib
import json
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .gap80_admission_worker import checkpoint_boundary, diagnostic_indices
from .gap80_worker import BLOCK, TOTAL, reference_predictions
from .paper_baselines1600 import require

RUN_ID = 'cached_attention_window'


def selected_cohort(rows, reference):
    indices = diagnostic_indices(rows)
    require(reference['passed'] and reference['completed'] == 2 * TOTAL and
            reference['selected_indices'] == indices, 'Held-out cohorts differ')
    return indices


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    from paper80_optimization import core
    from paper80_v2 import batch, matcher, resident
    from . import (cache_followup_history as history, cache_followup_live as followup,
                   gap80_cached_window_control as control, gap80_attention_window_probe as probe,
                   gap80_rankcap_policy as policy, paper1600_checkpoint as checkpoint, paper1600_live as live,
                   paper1600_model as model, paper1600_stream as stream, paper1600_system_worker as system,
                   paper_baselines1600 as baseline, paper_baselines_cache as cache,
                   paper_baselines_single as single, paper_baselines_worker as parent,
                   paper_wildchat_supervisor as supervisor)

    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(control.EXECUTION.resolve()),
            'Unowned diagnostic job')
    job = read_json(path)
    require((job['stage'], job['policy'], job['arm'], job['round']) == ('cached_attention_window', 'lru', 'local', 0),
            'Unexpected diagnostic job')
    frozen = control.ROOT/'config.json'
    cfg = read_json(frozen)
    require(job['config_sha256'] == sha_file(frozen) and job['binding'] == digest(cfg)
            and sha_file(baseline.ROOT/'config.json') == cfg['baseline_config_sha256']
            and all(sha_file(control.PROJECT/name) == sha for name, sha in cfg['sources'].items()),
            'Diagnostic source or configuration changed')
    base = read_json(baseline.ROOT/'config.json')
    h = base['history']
    require(base['sources'] == baseline.manifest() and (h['coarse'], h['fine'], h['attention_percent'],
            base['common_slots'], base['prefetch_inflight']) == (384, 64, 40, 895, 1),
            'Reference model or history settings differ')
    out = control.ROOT/'diagnostic'
    require(not (out/'complete.json').exists(), 'Completed diagnostic exists')

    def guard():
        check_lease(job['lease_path'])

    guard()
    torch.set_num_threads(1)
    source, inputs = followup.original_inputs('local', RUN_ID, job['lease_path'])
    rows, metadata, _, order = inputs
    prior = Path(cfg['reference_root'])/'benchmark/complete.json'
    reference = read_json(prior)
    require(sha_file(prior) == cfg['reference_sha256'] and
            order == cfg['order_sha256'] == reference['order_sha256'], 'Reference or request order differs')
    selected = selected_cohort(rows, reference)
    stop = max(selected) + 1
    selected_ids = {rows[index]['id'] for index in selected}
    refs = reference_predictions(rows, order)
    observed, handles = deque(), {}
    warming = True
    original_build, original_stream = model.build, stream.run

    def build(*args, **kwargs):
        values = original_build(*args, **kwargs)
        ctx = values[0]
        handles['ctx'] = ctx
        initialization = ctx.resident_initialization
        require(initialization['experts'] == 64 and initialization['resident_layers'] == [1],
                'First routed layer was not fully populated')
        values[-1].update(common_cache='lru', warm_across_requests=True, history_capacity=[384, 64], attention_percent=40,
                          max_prefetch_inflight=1, prefetch_rank_cap=5, resident_initialization=initialization)
        return values

    def dispatch(ctx, layout, plan, cap, move, monitor, record, meta, *, arm, maximum, **kwargs):
        require(arm == 'local', 'Unexpected predictor')
        rid = record['id']
        limit = 9 if warming else maximum
        with ExitStack() as scopes:
            bounds = scopes.enter_context(cache.decode_boundaries(ctx, expire=False))
            scopes.enter_context(policy.installed(5))
            capture = scopes.enter_context(probe.capture(ctx, rid)) if not warming and rid in selected_ids else None
            result = followup.local_request(ctx, layout, plan, cap, move, monitor, record, meta,
                                            limit, handles['runner'])
            steps = result['decode_steps']
            bounds(steps)
        if capture is not None:
            trace = capture.resolve(result, record['expert_ids'])
            require(all(c['layer'] != 1 for c in trace['copies']),
                    'Resident layer issued a request-time physical H2D')
            result['_trace'] = trace
        require(result['generated_token_ids'] == meta['generated_token_ids'][:limit]
                and steps == len(result['generated_token_ids']) - 1, 'Greedy sequence changed')
        expected_native = hashlib.sha256(record['expert_ids'][:steps].cpu().numpy().astype('<i8',copy=False).tobytes())
        require(result['native_expert_sha256'] == expected_native.hexdigest(), 'True native experts differ')
        if not warming:
            ref = refs[rid]
            result['prediction_sha256'] = followup._checked_predictions(result, True)
            require(result['stop_reason'] == meta['stop_reason'] == ref['stop_reason'] and
                    steps == int(ref['decode_steps']) and result['prediction_sha256'] == ref['prediction_sha256'],
                    'Different real generation or predictor history at '+rid)
            require(all(event['prefetch_top_k'] == 5 and
                        set(map(int, event.get('started_generations', {}))).issubset(event['schedule_ids'][:5]) for event in result['gate_events']),
                    'Speculative transfers exceed the scored Top-5 policy')
        return result

    def stream_run(directory, seq, *, arm, run_one, guard, **kw):
        nonlocal warming
        ctx = handles['ctx']

        def checked(row, index):
            result = run_one(row, index)
            require(len(observed) == 1 and observed.popleft() in (0, 1), 'Single-copy limit exceeded')
            return result

        # A fresh continuous fine history is advanced over the ORIGINAL prompt prefix.
        # Only the eight fixed requests allocate timing events and retain physical copy ledgers.
        warm = checked(seq[0], 0)
        require(warm['decode_steps'] == min(8, len(metadata[seq[0]['id']]['generated_token_ids']) - 1),
                'Warmup length differs')
        del warm
        ctx.cpu_history.reset_stream()
        ctx.expert_slot_engine.reset_stream()
        warming = False

        def save(folder, end):
            return checkpoint.save(folder, ctx.cpu_history, ctx.expert_slot_engine, stream_position=end, stream_total=TOTAL,
                                   random_state=None, budget=control.budget)

        def restore(folder, end):
            receipt = checkpoint.restore(folder, ctx.cpu_history, ctx.expert_slot_engine, observe=guard)
            require(receipt['stream_position'] == end and receipt['expert'] is not None
                    and len(ctx.cpu_history.completed_requests) == end,
                    'Wrong resumed causal prefix')

        def write(folder, index, row, result):
            receipt = dict(index=index, id=row['id'], category=row['category'], steps=result['decode_steps'],
                           generation_sha256=digest(result['generated_token_ids']), stop_reason=result['stop_reason'],
                           native_sha256=result['native_expert_sha256'], prediction_sha256=result['prediction_sha256'])
            if index in selected:
                trace = result.pop('_trace')
                require(trace['request_id'] == row['id'] and
                        len(trace['attention_windows']) == result['decode_steps'] * 25, 'Missing GPU boundaries')
                trace.update(cohort_index=index, category=row['category'], rank_cap=5, origin='same-order Top-5, layer 1 resident, warm layered LRU',
                             prediction_sha256=receipt['prediction_sha256'], native_sha256=receipt['native_sha256'],
                             generation_sha256=receipt['generation_sha256'])
                data = gzip.compress(json.dumps(trace, separators=(',', ':'), allow_nan=False).encode(),
                                     compresslevel=1, mtime=0)
                control.budget(len(data) + (128 << 10))
                name = f'requests/{index:04d}/trace.json.gz'
                system._atomic_bytes(out/name, data)
                receipt.update(trace=name, trace_sha256=sha_file(out/name))
            recname = f'requests/{index:04d}.json'
            atomic_json(folder/recname, receipt)
            return [recname]

        kw['binding'].update(diagnostic_sha256=job['config_sha256'], rank_cap=5)
        kw.update(write_result=write, save_checkpoint=save, restore_checkpoint=restore)
        with patch.object(stream, 'BLOCK_SIZE', BLOCK), patch.object(checkpoint, '_boundary', checkpoint_boundary):
            return original_stream(directory, seq[:stop], arm=arm, run_one=checked, guard=guard, **kw)

    with ExitStack() as stack:
        stack.enter_context(patch.object(supervisor, 'budget', control.budget))
        stack.enter_context(patch.multiple(system, ROOT=control.ROOT, preflight=lambda _: inputs))
        stack.enter_context(patch.object(model, 'build', build))
        stack.enter_context(patch.object(stream, 'run', stream_run))
        stack.enter_context(cache.installed('lru'))
        stack.enter_context(single.installed(observed))
        for component in (core, matcher):
            stack.enter_context(component.installed())
        stack.enter_context(parent._local_scheduler('lru'))
        for component in (batch, resident):
            stack.enter_context(component.installed())
        stack.enter_context(history.installed(Path(h['bank_root']), 384, 64, 40, guard))
        handles['runner'] = resident._runner()
        stack.enter_context(patch.object(live, 'run', dispatch))
        artifact = system.run(source, guard)
    guard()
    setup = read_json(artifact['attempt_setup_path'])
    require(artifact['completed'] == stop and sha_file(artifact['attempt_setup_path']) == artifact['attempt_setup_sha256']
            and setup['allocation']['gpu_slot_count'] == 895 and setup['allocation']['resident_layers'] == [1]
            and setup['resident_initialization']['experts'] == 64
            and setup['allocator_limit_bytes'] == 22_000_000_000 and setup['cuda_sample_target_bytes'] == 24_000_000_000,
            'Prefix or residency differs')
    atomic_json(out/'stream_response.json', artifact)
    files = {'stream_response.json': sha_file(out/'stream_response.json')}
    directory = control.ROOT/'system/repeat80'/RUN_ID/'local'
    for index in selected:
        start = index // BLOCK * BLOCK
        folder = directory/f'block-{start:04d}-{min(start + BLOCK, stop):04d}'
        block = read_json(folder/'commit.json')
        name = f'requests/{index:04d}.json'
        require(sha_file(folder/name) == block['files'][name], 'Request receipt differs')
        rec = read_json(folder/name)
        require(rec['id'] == rows[index]['id'] and sha_file(out/rec['trace']) == rec['trace_sha256'],
                'Diagnostic trace differs')
        files[rec['trace']] = rec['trace_sha256']
    atomic_json(out/'complete.json', dict(passed=True, stage=job['stage'], policy='lru', arm='local', round=0,
                binding=job['binding'], completed=len(selected), selected_indices=selected, prefix_requests=stop,
                rank_cap=5, order_sha256=order, reference_sha256=sha_file(prior), files=files, at=now()))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=len(selected), at=now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker',))
    parser.add_argument('--job', type=Path, required=True)
    worker(parser.parse_args().job)
