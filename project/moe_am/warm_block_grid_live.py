"""Reuse one real model and its physical slots across independently reset streams."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from pathlib import Path
import time
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import (cache_followup_live as base, cpu_background_runtime,
               warm_block_grid as grid, warm_lookahead as rolling)
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .warm_block_grid_policy import counts_for, prepare


def _references(cfg):
    refs = Path(cfg['reference_root']) / 'runs'
    results = []
    for stage, count in (('smoke', 2), ('timing', 80)):
        path = refs / stage / 'lru/local/r0'
        receipt = read_json(path / 'complete.json')
        grid.reference.trial.baseline.checked_outputs(path, receipt['files'])
        rows = rolling._read_csv(path / 'requests.csv')
        base.require(len(rows) == count and receipt['order_sha256'] == cfg['order_sha256'],
                     'Incorrect frozen comparison stream')
        results.append(rows)
    return results


def _periods(windows, completions, span):
    from .gap80_probe import EVENT_RESOLUTION_NS

    by_block, by_position = defaultdict(dict), defaultdict(Counter)
    for row in windows:
        block = by_block[row['index'], row['step'], row['group_source']]
        p = row['period']
        w, busy, spec = (row[k] for k in ('window_ns', 'any_expert_h2d_ns', 'block_prefetch_ns'))
        base.require(p not in block and 1 <= p <= span and 0 <= spec <= busy <= w,
                     'Inconsistent cycle diagnostic')
        block[p] = spec > EVENT_RESOLUTION_NS
        by_position[p].update(windows=1, windows_with_prefetch=block[p], span_ns=w,
                              any_h2d_ns=busy, prefetch_ns=spec)
    prefetches = {h: Counter(copies=0, before_gate=0, after_gate=0, uncertain=0)
                   for h in range(1, span + 1)}
    for row in completions:
        prefetches[row['horizon']].update({key: row[key] for key in prefetches[row['horizon']]})
    whole = [block for block in by_block.values() if len(block) == span]
    base.require(len(whole) == (25 // span) * 16 and len(windows) == 25 * 16,
                 'Incomplete two-request cycle diagnostic')
    return [dict(position=h, **counts, **prefetches[h],
                 full_blocks=len(whole), blocks_filled=sum(all(b.values()) for b in whole))
            for h, counts in sorted(by_position.items())]


def submit_scope(policy):
    # The enclosing system context has already bound the scheduler class.
    return patch.object(cpu_background_runtime.BackgroundArbiter, 'submit', policy.submit)


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch
    from paper80_optimization import core, live
    from paper80_v2 import batch, matcher, resident
    from paper80_single_inflight import policy as single
    from . import (cache_followup_history as history, idle_twoahead_worker as previous,
                   paper1600_live, paper1600_model, paper1600_stream, paper1600_system_worker as system,
                   paper_wildchat_supervisor as limits)

    base.require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(grid.EXECUTION),
                 'Unowned grid job')
    job = read_json(path)
    cfg_path = grid.ROOT / 'config.json'
    cfg = read_json(cfg_path)
    binding = digest(cfg)
    base.require((job['stage'], job['policy'], job['arm'], job['round']) == ('timing', 'lru', 'grid', 0)
                 and job['binding'] == binding and job['output'] == str(grid.OUTPUT)
                 and job['config_sha256'] == sha_file(cfg_path)
                 and all(sha_file(grid.reference.trial.PROJECT / name) == value
                         for name, value in cfg['sources'].items()), 'Grid job or source binding changed')
    out = grid.OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    base.require(out.resolve() == out and not (out / 'complete.json').exists(), 'Wrong grid output')
    observed = deque()
    def guard():
        check_lease(job['lease_path'])

    guard()
    grid.budget(16 << 20)
    torch.set_num_threads(1)
    source, inputs = base.original_inputs('local', 'block_grid_' + job['attempt_nonce'][:12], job['lease_path'])
    rows, metadata, _, order = inputs
    small, full = _references(cfg)
    base.require(len(rows) == 80 and order == cfg['order_sha256'] and
                 [r['id'] for r in rows] == [r['id'] for r in full] and
                 [r['id'] for r in rows[:2]] == [r['id'] for r in small], 'The test order changed')
    row_table = _derive(previous.request_row, (
        ('normal_sha = base._checked_predictions(result, local)', "normal_sha = result['_early']['forecast_sha256']"),
        ("'stop_reason', 'prediction_sha256'):", "'stop_reason'):"),
    ))
    active = {}
    handle = {}
    proofs = {}
    build_model = paper1600_model.build

    def build(*args, **kwargs):
        values = build_model(*args, **kwargs)
        ctx, setup = values[0], values[-1]
        handle['ctx'] = ctx
        bank = ctx.cpu_history
        base.require(ctx.expert_slot_engine.slot_count == cfg['slots'] and
                     values[2].cache_payload_bytes == 15_484_846_080 and
                     values[3].total_process_target_bytes == cfg['sample_bytes'] and
                     values[3].allocator_limit_bytes == cfg['allocator_bytes'] and
                     len(bank.coordinates) == cfg['coarse'] and bank.state.capacity == cfg['fine'] and
                     bank.bindings['attention_percent'] == cfg['attention_percent'],
                     'Physical cache or prediction bank geometry changed')
        setup.update(expert_cache_policy='lru', warm_across_requests=True, max_prefetch_inflight=1,
                     history_capacity=[cfg['coarse'], cfg['fine']], attention_percent=cfg['attention_percent'],
                     plans=cfg['plans'], run_order=cfg['run_order'])
        return values

    def dispatch(ctx, layout, plan, cap, move, monitor, record, meta, *, arm, maximum, reference, audit):
        base.require(arm == 'local' and not audit, 'Unexpected real inference entry')
        policy = active['policy']
        with ExitStack() as stack:
            stack.enter_context(submit_scope(policy))
            probe = stack.enter_context(policy.capture(ctx)) if active['diagnostic'] else None
            previews = stack.enter_context(policy.installed(ctx))
            result = base.local_request(ctx, layout, plan, cap, move, monitor, record, meta,
                                        9 if active['short'] else maximum, policy.runner)
        result['_early'] = active['count'](result, record['expert_ids'].tolist(), previews.events)
        if probe is not None:
            result['_cycle_probe'] = probe.resolve(result)
        return result

    def progress(code, complete, count, stage):
        atomic_json(out / 'progress.json', dict(plan=code, completed_plans=list(complete), total_plans=9,
                    completed_requests=count, total_requests=80, stage=stage, updated=now()))

    def reset(ctx):
        base.require(not observed, 'Incomplete previous request state')
        ctx.cpu_history.reset_stream()
        ctx.expert_slot_engine.reset_stream()

    def stream(_directory, seq, *, arm, run_one, guard, **_kwargs):
        ctx = handle['ctx']
        done = []
        for code in cfg['run_order']:
            guard()
            folder = out / code
            receipt_path = folder / 'complete.json'
            if receipt_path.exists():
                grid.read_cell(code, cfg)
                proofs[str(receipt_path.relative_to(out))] = sha_file(receipt_path)
                done.append(code)
                continue
            policy = prepare(tuple(cfg['plans'][code]))
            active.update(policy=policy, count=counts_for(policy), short=True, diagnostic=False)
            progress(code, done, 0, 'warmup')
            warmed = time.perf_counter()
            reset(ctx)
            warm = run_one(seq[0], 0)
            base.require(warm['decode_steps'] == 8 and len(observed) == 1
                         and observed.popleft() <= 1, 'Invalid warmup')
            del warm
            reset(ctx)
            preparation_ms = (time.perf_counter() - warmed) * 1e3
            active['diagnostic'] = True
            smokes, windows, completions = [], [], []
            for index, row in enumerate(seq[:2]):
                result = run_one(row, index)
                smokes.append(row_table(index, row, result, observed, 'smoke', small[index], []))
                periods, ends = result['_cycle_probe']
                windows.extend(dict(index=index, **item) for item in periods)
                completions.extend(dict(index=index, **item) for item in ends)
                del result
            cycles = _periods(windows, completions, policy.span)
            base.require(sum(int(row['copies']) for row in cycles) ==
                         sum(int(row['decode_prefetch_copies']) for row in smokes)
                         and all(r['decode_steps'] == 8 and r[f'h{policy.span}_valid'] > 0 for r in smokes),
                         'Missing real smoke or physical copy evidence')
            reset(ctx)
            active.update(short=False, diagnostic=False)
            progress(code, done, 0, 'timing')
            measured = []
            start = time.perf_counter()
            for index, row in enumerate(seq):
                guard()
                result = run_one(row, index)
                measured.append(row_table(index, row, result, observed, 'timing', full[index], []))
                del result
                n = index + 1
                if n % 5 == 0 or n == len(seq):
                    progress(code, done, n, 'timing')
            continuous_ms = (time.perf_counter() - start) * 1e3

            # Commit only after all requests/copies in this plan drained. A
            # later platform preemption can resume independently reset plans.
            guard()
            grid.budget(1 << 20)
            folder.mkdir(parents=True, exist_ok=True)
            names = {'requests.csv': measured, 'smoke.csv': smokes,
                     'windows.csv': windows, 'cycles.csv': cycles}
            for filename, data in names.items():
                base.write_csv(folder / filename, data)
            atomic_json(receipt_path, dict(name=code, passed=True, binding=binding, ordered_caps=list(policy.caps.values()),
                        order_sha256=order, attempt_nonce=job['attempt_nonce'],
                        rows=len(measured), files={name: sha_file(folder / name) for name in names},
                        wall=dict(continuous_ms=continuous_ms, warmup_and_reset_ms=preparation_ms)))
            grid.read_cell(code, cfg)
            proofs[str(receipt_path.relative_to(out))] = sha_file(receipt_path)
            done.append(code)
            progress(code, done, len(measured), 'plan_complete')
        return dict(completed=len(seq) * len(done), arm=arm, completed_plans=done)

    with ExitStack() as stack:
        stack.enter_context(patch.object(limits, 'budget', grid.budget))
        stack.enter_context(patch.multiple(system, ROOT=grid.ROOT, preflight=lambda _: inputs))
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
                 and len(proofs) == len(grid.CODES) and artifact['completed'] == 720,
                 'Invalid model placement or incomplete grid')
    atomic_json(out / 'complete.json', dict(passed=True, stage='timing', policy='lru', arm='grid',
                round=0, binding=binding, rows=artifact['completed'], files=proofs,
                setup_path=str(setup_path), setup_sha256=sha_file(setup_path),
                worker_cleanup_seconds=artifact['resource_cleanup_wall_seconds']))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=720, at=now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker',))
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    worker(args.job)
