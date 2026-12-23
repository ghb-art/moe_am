"""Real-model worker for a matched 6544 whole-expert / chunked transfer trial."""

import argparse
from collections import deque
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import cache_followup_live as base
from . import warm_block_grid as baseline
from . import warm_block_grid_live as original
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .warm_block_grid_policy import counts_for, prepare


def references():
    cfg = read_json(baseline.ROOT / 'config.json')
    receipt, full = baseline.read_cell('6544', cfg)
    directory = baseline.OUTPUT / '6544'
    base.require(sha_file(directory / 'smoke.csv') == receipt['files']['smoke.csv'],
                 'Sealed smoke labels changed')
    return baseline.rolling._read_csv(directory / 'smoke.csv'), full


def save_diagnostic(directory, index, rid, result):
    from .paper1600_system_worker import _atomic_bytes

    name = f'diagnostic/{index:03d}.json.gz'
    payload = dict(index=index, id=rid, **result)
    compact = json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()
    path = directory / name
    _atomic_bytes(path, gzip.compress(compact, compresslevel=1, mtime=0))
    return name, sha_file(path)


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch
    from paper80_optimization import core, live
    from paper80_v2 import batch, matcher, resident
    from paper80_single_inflight import policy as single
    from . import cache_followup_history as history, idle_twoahead_worker as previous
    from . import paper1600_live, paper1600_model, paper1600_stream, paper1600_system_worker as system
    from . import paper_wildchat_supervisor as limits, warm_block_chunk as control
    from . import warm_block_chunk_diagnose as diag, warm_block_chunk_transport as transport

    base.require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(control.EXECUTION),
                 'Invalid chunk trial job path')
    job = read_json(path)
    cfg_path = control.ROOT / 'config.json'
    cfg = read_json(cfg_path)
    binding = digest(cfg)
    out = control.OUTPUT
    base.require((job['stage'], job['policy'], job['arm'], job['round']) == ('timing', 'lru', 'grid', 0)
                 and job['output'] == str(out) and job['binding'] == binding
                 and job['config_sha256'] == sha_file(cfg_path) and all(
                     sha_file(baseline.reference.trial.PROJECT / name) == value
                     for name, value in cfg['sources'].items()), 'Chunk trial binding changed')
    base.require(set(cfg['run_order']) == set(control.CODES) and len(cfg['run_order']) == 4 and all(
        cfg['plans'][code] == [6, 5, 4, 4] for code in control.CODES), '6544 arms changed')
    out.mkdir(parents=True, exist_ok=True)
    base.require(out.resolve() == out and not (out / 'complete.json').exists(), 'Invalid or finished output')

    def guard():
        check_lease(job['lease_path'])

    guard()
    control.budget(16 << 20)
    torch.set_num_threads(1)
    source, inputs = base.original_inputs('local', 'block_chunk_' + job['attempt_nonce'][:12], job['lease_path'])
    rows, _, _, order = inputs
    smoke_refs, full_refs = references()
    base.require(order == cfg['order_sha256'] and len(rows) == len(full_refs) == 80
                 and [r['id'] for r in rows] == [r['id'] for r in full_refs]
                 and [r['id'] for r in rows[:2]] == [r['id'] for r in smoke_refs], 'Request order changed')
    row_table = _derive(previous.request_row, (
        ('normal_sha = base._checked_predictions(result, local)', "normal_sha = result['_early']['forecast_sha256']"),
    ))
    policy = prepare((6, 5, 4, 4))
    forecast_counts = counts_for(policy)
    observed = deque()
    handles, active, proofs = {}, {}, {}
    build_model = paper1600_model.build

    def build(*args, **kwargs):
        values = build_model(*args, **kwargs)
        ctx, setup = values[0], values[-1]
        handles['ctx'] = ctx
        bank = ctx.cpu_history
        base.require(ctx.expert_slot_engine.slot_count == cfg['slots'] == 895
                     and values[2].cache_payload_bytes == 15_484_846_080
                     and values[3].total_process_target_bytes == cfg['sample_bytes'] == 24_000_000_000
                     and values[3].allocator_limit_bytes == cfg['allocator_bytes'] == 22_000_000_000
                     and len(bank.coordinates) == cfg['coarse'] and bank.state.capacity == cfg['fine']
                     and bank.bindings['attention_percent'] == cfg['attention_percent'],
                     'Cache, model layout or prediction bank changed')
        setup.update(expert_cache_policy='lru', warm_across_requests=True, max_prefetch_inflight=1,
                     plans=cfg['plans'], run_order=cfg['run_order'])
        return values

    def dispatch(ctx, layout, plan, cap, move, monitor, record, meta, *, arm, maximum, reference, audit):
        base.require(arm == 'local' and not audit, 'Unexpected model runner')
        with ExitStack() as stack:
            stack.enter_context(original.submit_scope(policy))
            previews = stack.enter_context(policy.installed(ctx))
            probe = stack.enter_context(diag.capture(ctx)) if active['diagnose'] else None
            state = stack.enter_context(transport.installed(ctx, chunked=active['chunked'],
                                      piece_callback=probe.piece if probe else None))
            result = base.local_request(ctx, layout, plan, cap, move, monitor, record, meta,
                                        9 if active['short'] else maximum, policy.runner)
        if active['chunked']:
            base.require(state.gates_seen == state.native_batches == 26 * result['decode_steps'],
                         'Incomplete native Gate pause/resume coverage')
        labels = record['expert_ids'].tolist()
        result['_early'] = forecast_counts(result, labels, previews.events)
        result['_piece_counts'] = state.decode_counts(result['transfers'])
        if probe is not None:
            result['_chunk_diagnostic'] = probe.resolve(result, labels)
        return result

    def measurement_row(index, row, result, phase, label):
        item = row_table(index, row, result, observed, phase, label, [])
        item.update(result['_piece_counts'])
        item['decode_transfer_bytes'] = item['decode_speculative_bytes'] + item['decode_demand_bytes']
        item['expert_transfer_envelope_sum_ms'] = item.pop('copy_stream_ms')
        return item

    def reset():
        base.require(not observed, 'Previous request has unconsumed transfer observations')
        ctx = handles['ctx']
        ctx.cpu_history.reset_stream()
        ctx.expert_slot_engine.reset_stream()

    def progress(code, done, count, phase):
        atomic_json(out / 'progress.json', dict(plan=code, completed_plans=list(done),
                    total_plans=len(control.CODES), completed_requests=count, total_requests=80,
                    stage=phase, updated=now()))

    def stream(_directory, seq, *, arm, run_one, guard, **_kwargs):
        done = []
        for code in cfg['run_order']:
            guard()
            folder = out / code
            receipt_path = folder / 'complete.json'
            if receipt_path.exists():
                control.read_cell(code, cfg)
            else:
                folder.mkdir(parents=True, exist_ok=True)
                active.update(chunked=code.startswith('chunk4m'), short=True, diagnose=False)
                progress(code, done, 0, 'warmup')
                t0 = time.perf_counter()
                reset()
                warm = run_one(seq[0], 0)
                base.require(warm['decode_steps'] == 8 and len(observed) == 1 and observed.popleft() <= 1,
                             'Warm-up failed')
                del warm
                reset()
                preparation_ms = (time.perf_counter() - t0) * 1000
                smokes = []
                active['diagnose'] = True
                for index, row in enumerate(seq[:2]):
                    result = run_one(row, index)
                    item = measurement_row(index, row, result, 'smoke', smoke_refs[index])
                    base.require(item['decode_steps'] == 8, 'Smoke must include eight decode steps')
                    trace = result['_chunk_diagnostic']
                    base.require(len(trace['layers']) == 26
                                 and trace['totals']['prefetch_bytes'] == item['decode_speculative_bytes']
                                 and trace['totals']['demand_bytes'] == item['decode_demand_bytes'],
                                 'Smoke diagnostic does not reconcile with expert payloads')
                    smokes.append(item)
                    del result
                reset()
                active.update(short=False, diagnose=code.endswith('_diag'))
                progress(code, done, 0, 'diagnose' if active['diagnose'] else 'timing')
                measured, files = [], {}
                started = time.perf_counter()
                for i, row in enumerate(seq):
                    guard()
                    result = run_one(row, i)
                    item = measurement_row(i, row, result, code, full_refs[i])
                    measured.append(item)
                    if active['diagnose']:
                        control.budget(1 << 17)
                        name, identity = save_diagnostic(folder, i, row['id'], result['_chunk_diagnostic'])
                        files[name] = identity
                    del result
                    if (i + 1) % 5 == 0:
                        progress(code, done, i + 1, 'diagnose' if active['diagnose'] else 'timing')
                continuous_ms = (time.perf_counter() - started) * 1000
                guard()
                control.budget(1 << 20)
                for name, data in (('smoke.csv', smokes), ('requests.csv', measured)):
                    base.write_csv(folder / name, data)
                    files[name] = sha_file(folder / name)
                atomic_json(receipt_path, dict(name=code, passed=True, binding=binding,
                            ordered_caps=list(policy.caps.values()), order_sha256=order,
                            attempt_nonce=job['attempt_nonce'], rows=len(measured), files=files,
                            wall=dict(continuous_ms=continuous_ms, warmup_and_reset_ms=preparation_ms)))
                control.read_cell(code, cfg)
            done.append(code)
            proofs[str(receipt_path.relative_to(out))] = sha_file(receipt_path)
            progress(code, done, len(seq), 'plan_complete')
        return dict(completed=len(seq) * len(done), arm=arm, completed_plans=done)

    with ExitStack() as stack:
        stack.enter_context(patch.object(limits, 'budget', control.budget))
        stack.enter_context(patch.multiple(system, ROOT=control.ROOT, preflight=lambda _: inputs))
        stack.enter_context(patch.object(paper1600_model, 'build', build))
        stack.enter_context(patch.object(paper1600_stream, 'run', stream))
        for component in (core, matcher, live, batch, resident):
            stack.enter_context(component.installed())
        stack.enter_context(single.installed(observed))
        stack.enter_context(history.installed(Path(cfg['bank_root']), cfg['coarse'], cfg['fine'],
                                              cfg['attention_percent'], guard))
        stack.enter_context(patch.object(paper1600_live, 'run', dispatch))
        artifact = system.run(source, guard)

    torch.cuda.synchronize()
    guard()
    setup_path = Path(artifact['attempt_setup_path'])
    setup = read_json(setup_path)
    base.require(setup['allocation']['resident_layers'] == [1] and setup['allocation']['gpu_slot_count'] == 895
                 and len(proofs) == 4 and artifact['completed'] == 320, 'Incomplete trial')
    atomic_json(out / 'complete.json', dict(passed=True, stage='timing', policy='lru', arm='grid', round=0,
                binding=binding, rows=320, files=proofs, setup_path=str(setup_path),
                setup_sha256=sha_file(setup_path), worker_cleanup_seconds=artifact['resource_cleanup_wall_seconds']))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=320, at=now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('worker',))
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    worker(args.job)
