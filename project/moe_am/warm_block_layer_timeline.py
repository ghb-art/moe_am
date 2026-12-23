"""Align the warm demand-LRU and whole-expert 6544 routed end times."""

import argparse
from collections import deque
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import cache_followup_live as base, warm_block_chunk as sealed, warm_block_grid as grid
from .cache_followup_queue import PROJECT, checked_outputs
from .common import atomic_json, check_lease, digest, now, read_json, sha_file


ENTRY = 'moe_am.warm_block_layer_timeline'
UNIT = 'moe-wildchat-6544-layer-timeline-v3'
ROOT = grid.ROOT.with_name('deepseek_wildchat_lru24g_6544_layer_timeline_v3')
EXECUTION = grid.EXECUTION.with_name(ROOT.name)
OUTPUT = ROOT / 'grid'
CODES = ('lru', '6544')

publish = _derive(grid.publish, (), ROOT=ROOT)
budget = _derive(grid.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def configuration():
    cfg = sealed.baseline_config()
    proof = grid.OUTPUT / '6544' / 'complete.json'
    sealed.sealed_rows()
    historical = sealed.ROOT / 'complete.json'
    accepted = read_json(historical)
    base.require(accepted['passed'] and accepted['config_sha256'] == sha_file(sealed.ROOT / 'config.json'),
                 'Missing whole-expert timing receipt')
    checked_outputs(sealed.ROOT / 'report', accepted['files'])
    wait_reference = cfg_path('deepseek_wildchat_lru24g_wait_cost80_v1', 'report/system.csv')
    sources = [*(PROJECT / 'moe_am').glob('warm_block_layer_*.py'),
               PROJECT / 'tests/test_warm_block_layer_timeline.py']
    return dict(cfg, sources={**cfg['sources'], **{str(p.relative_to(PROJECT)): sha_file(p) for p in sources}},
                run_order=list(CODES), plans={'lru': [], '6544': [6, 5, 4, 4]},
                arms={'lru': 'demand', '6544': 'local'},
                scope='Same 80-request warm flow; model-stream timing diagnostic; whole-expert 6544',
                baseline_cell_sha256=sha_file(proof), historical_whole_seal=sha_file(historical),
                historical_lru_summary=sha_file(wait_reference))


def cfg_path(name, relative):
    return ROOT.with_name(name) / relative


def read_cell(code, cfg):
    folder = OUTPUT / code
    item = read_json(folder / 'complete.json')
    base.require(item['name'] == code and item['binding'] == digest(cfg)
                 and item['passed'] and item['rows'] == 80, f'Wrong {code} timeline receipt')
    checked_outputs(folder, item['files'])
    rows = grid.rolling._read_csv(folder / 'requests.csv')
    reference = sealed.sealed_rows(cfg)
    base.require(sum(int(r['decode_steps']) for r in rows) == 5093 and
                 all(all(x[k] == y[k] for k in grid.rolling.NATIVE)
                     and x['prediction_sha256'] == (y['prediction_sha256'] if code == '6544' else '')
                     for x, y in zip(rows, reference, strict=True)), f'Changed native outcomes in {code}')
    base.require(len(rows) == 80 and [int(r['index']) for r in rows] == list(range(80)),
                 f'Incomplete {code} stream')
    return item, rows


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else
            ENTRY if arg == 'moe_am.warm_block_grid' else arg for arg in grid.launch_command()]


def report(cfg):
    from .warm_block_layer_report import report as summarize
    return summarize(cfg)


run = _derive(grid.run, (
    ('moe_am.warm_block_grid_live', ENTRY),
    ('tests.test_warm_block_grid', 'tests.test_warm_block_layer_timeline'),
    ('python3 -B -m moe_am.warm_block_grid status', f'python3 -B -m {ENTRY} status'),
), ROOT=ROOT, EXECUTION=EXECUTION, OUTPUT=OUTPUT, configuration=configuration,
    report=report, publish=publish, budget=budget, launch_command=launch_command)


def system_runner(system, selected_arm):
    """Switch the normal request scopes inside one assembled worker."""
    return _derive(system.run, (
        ("                with execution('demand' if arm == 'demand' else 'l1', torch)",
         "                method = selected_arm()\n"
         "                with execution('demand' if method == 'demand' else 'l1', torch)"),
        ("                    if arm == 'local':\n                        _prediction_scopes",
         "                    if method == 'local':\n                        _prediction_scopes"),
        ("                    elif arm == 'fate':\n                        scopes.enter_context(full_policy",
         "                    elif method == 'fate':\n                        scopes.enter_context(full_policy"),
        ("                    if arm != 'demand':\n                        scopes.enter_context(schedule_scope",
         "                    if method != 'demand':\n                        scopes.enter_context(schedule_scope"),
        ("with _prediction_timing(arm) as timing:", "with _prediction_timing(method) as timing:"),
        ("record, metadata[row['id']], arm=arm, maximum=65,\n"
         "                            reference=None if arm == 'demand' else reference, audit=False)",
         "record, metadata[row['id']], arm=method, maximum=65,\n"
         "                            reference=None if method == 'demand' else reference, audit=False)"),
    ), selected_arm=selected_arm)


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch
    from paper80_optimization import core, live
    from paper80_single_inflight import policy as single
    from paper80_v2 import batch, matcher, resident
    from . import cache_followup_history as history, idle_twoahead_worker as rows_api
    from . import paper1600_live, paper1600_model, paper1600_stream, paper1600_system_worker as system
    from . import paper_wildchat_supervisor as limits, warm_block_grid_live, warm_block_grid_policy
    from . import warm_block_layer_probe as timeline
    from .warm_block_chunk_live import references

    base.require(path.is_file() and path.resolve().is_relative_to(EXECUTION), 'Unowned timeline job')
    job = read_json(path)
    cfg_path = ROOT / 'config.json'
    cfg = read_json(cfg_path)
    binding = digest(cfg)
    base.require(job['binding'] == binding and job['config_sha256'] == sha_file(cfg_path)
                 and job['output'] == str(OUTPUT)
                 and all(sha_file(PROJECT / name) == sha for name, sha in cfg['sources'].items()),
                 'Run binding or source changed')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    def guard():
        check_lease(job['lease_path'])

    guard()
    budget(24 << 20)
    source, inputs = base.original_inputs('local', 'layer_timeline_' + job['attempt_nonce'][:12], job['lease_path'])
    rows, _, _, order = inputs
    smoke_refs, full_refs = references()
    base.require(order == cfg['order_sha256'] and len(rows) == 80
                 and [r['id'] for r in rows] == [r['id'] for r in full_refs], 'Input order changed')
    plan6544 = warm_block_grid_policy.prepare((6, 5, 4, 4))
    counts = warm_block_grid_policy.counts_for(plan6544)
    row_table = _derive(rows_api.request_row, (
        ('normal_sha = base._checked_predictions(result, local)',
         "normal_sha = result['_early']['forecast_sha256'] if local else base._checked_predictions(result, False)"),
    ))
    observed, proofs = deque(), {}
    active = dict(method='demand', short=True, trace=False, profile=False)
    old_build, demand = paper1600_model.build, paper1600_live.run
    context = {}

    def build(*args, **kwargs):
        items = old_build(*args, **kwargs)
        ctx, setup = items[0], items[-1]
        context['ctx'] = ctx
        bank = ctx.cpu_history
        base.require(ctx.expert_slot_engine.slot_count == 895 and items[2].cache_payload_bytes == 15_484_846_080
                     and items[3].total_process_target_bytes == 24_000_000_000
                     and items[3].allocator_limit_bytes == 22_000_000_000
                     and len(bank.coordinates) == 384 and bank.state.capacity == 64
                     and bank.bindings['attention_percent'] == 40, 'Model placement or history changed')
        setup.update(layer_timeline_arms=cfg['arms'], common_resident_slots=895, warm_across_requests=True)
        return items

    def dispatch(ctx, layout, plan, cap, move, monitor, record, meta, *, arm, maximum, reference, audit):
        base.require(arm == active['method'] and not audit, 'Unexpected measured arm')
        maximum = 9 if active['short'] else maximum
        arguments = (ctx, layout, plan, cap, move, monitor, record, meta)
        probe = prof = None
        with ExitStack() as stack:
            if active['trace']:
                probe = stack.enter_context(timeline.capture(ctx, annotate=active['profile']))
            if active['profile']:
                prof = stack.enter_context(torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]))
            if arm == 'local':
                stack.enter_context(warm_block_grid_live.submit_scope(plan6544))
                previews = stack.enter_context(plan6544.installed(ctx))
                result = base.local_request(*arguments, maximum, plan6544.runner)
            else:
                result = demand(*arguments, arm='demand', maximum=maximum, reference=None, audit=False)
        result['_timeline'] = probe
        result['_early'] = (counts(result, record['expert_ids'].tolist(), previews.events) if arm == 'local'
                            else rows_api.early_fields([], None, None))
        if prof is not None:
            try:
                result['_kernels'] = dict(rows=timeline.kernel_rows(prof, torch, result['decode_steps']))
            except (RuntimeError, AttributeError, ValueError) as error:
                result['_kernels'] = dict(unavailable=repr(error))
        return result

    def progress(code, done, count, phase):
        atomic_json(OUTPUT / 'progress.json', dict(plan=code, completed_plans=list(done),
                    total_plans=len(CODES), completed_requests=count, total_requests=80,
                    stage=phase, updated=now()))

    def stream(_folder, seq, *, arm, run_one, guard, **_):
        done = []
        ctx = context['ctx']

        def reset():
            base.require(not observed, 'Unconsumed scheduler result')
            ctx.cpu_history.reset_stream()
            ctx.expert_slot_engine.reset_stream()

        def measured(index, row, label, phase):
            result = run_one(row, index)
            item = row_table(index, row, result, observed, phase,
                             label if active['method'] == 'local' else dict(label, prediction_sha256=''), [])
            spans = result['_timeline'].resolve(result, result['shared_copy'])
            base.require(sum(layer[3] for token in spans['tokens'] for layer in token[2])
                         == item['decode_demand_copies'], 'Physical demand ledger differs from timeline')
            item['decode_prefill_removed_core_ms'] = (spans['tokens'][-1][1][0] -
                                                     spans['tokens'][0][0][0]) / 1e6
            return item, spans, result.get('_kernels')

        for code in cfg['run_order']:
            guard()
            folder = OUTPUT / code
            receipt = folder / 'complete.json'
            if not receipt.exists():
                active.update(method=cfg['arms'][code], short=True, trace=False, profile=False)
                folder.mkdir(parents=True, exist_ok=True)
                progress(code, done, 0, 'warmup')
                reset()
                warm = run_one(seq[0], 0)
                base.require(warm['decode_steps'] == 8, 'Invalid warmup')
                if active['method'] == 'local':
                    base.require(len(observed) == 1 and observed.popleft() <= 1, 'Wrong warmup copy capacity')
                del warm
                reset()
                active.update(trace=True)
                progress(code, done, 0, 'smoke')
                smokes, files = [], {}
                for i, row in enumerate(seq[:2]):
                    active['profile'] = i == 1
                    item, spans, kernels = measured(i, row, smoke_refs[i], 'smoke')
                    base.require(item['decode_steps'] == 8, 'Smoke length changed')
                    smokes.append(item)
                    name = f'smoke{i}.json.gz'
                    payload = dict(id=row['id'], index=i, **spans, kernel_profile=kernels)
                    files[name] = save(folder / name, payload)
                reset()
                active.update(short=False, profile=False)
                progress(code, done, 0, 'trace')
                started = time.perf_counter()
                output = []
                for i, row in enumerate(seq):
                    guard()
                    item, spans, _ = measured(i, row, full_refs[i], code)
                    name = f'timeline/{i:03d}.json.gz'
                    files[name] = save(folder / name, dict(id=row['id'], index=i, **spans))
                    output.append(item)
                    if (i + 1) % 5 == 0 or i + 1 == len(seq):
                        progress(code, done, i + 1, 'trace')
                continuous_ms = (time.perf_counter() - started) * 1000
                for name, values in (('requests.csv', output), ('smoke.csv', smokes)):
                    base.write_csv(folder / name, values)
                    files[name] = sha_file(folder / name)
                atomic_json(receipt, dict(name=code, passed=True, binding=binding, order_sha256=order,
                            rows=len(output), files=files, wall=dict(continuous_ms=continuous_ms)))
            read_cell(code, cfg)
            proofs[str(receipt.relative_to(OUTPUT))] = sha_file(receipt)
            done.append(code)
            progress(code, done, 80, 'plan_complete')
        return dict(completed=80 * len(done), arm=arm, completed_plans=done)

    with ExitStack() as stack:
        stack.enter_context(patch.object(limits, 'budget', budget))
        stack.enter_context(patch.multiple(system, ROOT=ROOT, preflight=lambda _: inputs))
        stack.enter_context(patch.object(paper1600_model, 'build', build))
        stack.enter_context(patch.object(paper1600_stream, 'run', stream))
        for component in (core, matcher, live, batch, resident):
            stack.enter_context(component.installed())
        stack.enter_context(single.installed(observed))
        stack.enter_context(history.installed(Path(cfg['bank_root']), 384, 64, 40, guard))
        stack.enter_context(patch.object(paper1600_live, 'run', dispatch))
        execute = system_runner(system, lambda: active['method'])
        artifact = execute(source, guard)
    guard()
    setup_path = Path(artifact['attempt_setup_path'])
    setup = read_json(setup_path)
    base.require(setup['allocation']['resident_layers'] == [1]
                 and setup['allocation']['gpu_slot_count'] == 895 and artifact['completed'] == 160,
                 'Timeline model layout or coverage changed')
    atomic_json(OUTPUT / 'complete.json', dict(passed=True, stage='timing', policy='lru', arm='grid', round=0,
                binding=binding, rows=160, files=proofs, setup_path=str(setup_path),
                setup_sha256=sha_file(setup_path), worker_cleanup_seconds=artifact['resource_cleanup_wall_seconds']))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=160, at=now()))


def save(path, payload):
    from .paper1600_system_worker import _atomic_bytes

    packed = gzip.compress(json.dumps(payload, separators=(',', ':')).encode(), compresslevel=1, mtime=0)
    budget(len(packed) + (1 << 16))
    _atomic_bytes(path, packed)
    return sha_file(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        if args.job is None:
            parser.error('worker requires --job')
        worker(args.job)
    else:
        path = ROOT / 'status.json'
        status = read_json(path) if path.exists() else {'phase': 'not_started'}
        if (OUTPUT / 'progress.json').exists():
            status['progress'] = read_json(OUTPUT / 'progress.json')
        print(json.dumps(status, indent=2, ensure_ascii=False))
