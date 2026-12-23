"""Measure input grouping and deferred fine keys on the warm WildChat 6544 path."""

import argparse
from collections import deque
from contextlib import ExitStack, nullcontext
import fcntl
import json
from pathlib import Path
import random
import shlex
import shutil
from statistics import fmean
import time
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import cache_followup_live as base, warm_block_chunk as reference
from . import warm_block_grid as grid, warm_block_handoff as treatment
from .cache_followup_queue import PROJECT, checked_outputs
from .common import atomic_json, check_lease, digest, now, read_json, sha_file


ENTRY = 'moe_am.warm_block_handoff_bench'
UNIT = 'moe-wildchat-6544-handoff-v3'
ROOT = grid.ROOT.with_name('deepseek_wildchat_lru24g_6544_handoff_v3')
EXECUTION = grid.EXECUTION.with_name(ROOT.name)
NATIVE_BUILD = EXECUTION.with_name('deepseek_wildchat_lru24g_6544_handoff_v1') / 'native'
CONTRACT_ROOT = ROOT.with_name('deepseek_wildchat_lru24g_6544_handoff_v2')
METHODS = ('lru', '6544', 'grouped', 'deferred', 'combined')
PREFIX = 10
SEED = 17
publish = _derive(grid.publish, (), ROOT=ROOT)
budget = _derive(grid.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else
            ENTRY if arg == 'moe_am.warm_block_grid' else arg for arg in grid.launch_command()]


def config():
    original = reference.baseline_config()
    rows = reference.sealed_rows()
    files = sorted((PROJECT / 'moe_am').glob('warm_block_handoff*'))
    files += [PROJECT / 'tests/test_warm_block_handoff.py',
              PROJECT / 'moe_am/prefetch_direct_inputs.cpp']
    sources = {str(path.relative_to(PROJECT)): sha_file(path) for path in files}
    order = list(METHODS)
    random.Random(SEED).shuffle(order)
    return dict(original, sources={**original['sources'], **sources}, new_sources=list(sources),
                screen_rounds=[order, order[::-1]], screen_ids=[r['id'] for r in rows[:PREFIX]],
                full_ids=[r['id'] for r in rows], seed=SEED,
                promotion='decode difference below zero in both rounds; paired 95% upper bound below zero',
                native_build_sha256=sha_file(NATIVE_BUILD / 'build.json'),
                fixed_image_contract_sha256=sha_file(CONTRACT_ROOT / 'contracts.json'),
                baseline_cell_sha256=sha_file(grid.OUTPUT / '6544/complete.json'),
                scope='6544 whole expert / 895 slots / matched warm request streams; screen on the first ten')


def schedule(cfg, stage, winner=None):
    if stage == 'screen':
        return [(r, method) for r, methods in enumerate(cfg['screen_rounds']) for method in methods]
    order = ['lru', '6544', winner]
    base.require(stage == 'full' and winner in METHODS[2:], 'Invalid confirmation treatment')
    random.Random(SEED).shuffle(order)
    return [(0, method) for method in order]


def cell_path(root, round_no, method):
    return root / f'r{round_no}' / method


def read_cell(root, cfg, round_no, method, size):
    folder = cell_path(root, round_no, method)
    receipt = read_json(folder / 'complete.json')
    ids = cfg['full_ids'][:size]
    base.require((receipt['round'], receipt['method'], receipt['binding'], receipt['passed']) ==
                 (round_no, method, digest(cfg), True), 'Wrong completed timing cell')
    checked_outputs(folder, receipt['files'])
    rows = grid.rolling._read_csv(folder / 'requests.csv')
    base.require([r['id'] for r in rows] == ids and
                 all(int(r['index']) == i and int(r['decode_steps']) > 0 for i, r in enumerate(rows)),
                 'Unaligned measured requests')
    if size == 80:
        base.require(sum(int(r['decode_steps']) for r in rows) == 5093, 'Full stream decode coverage differs')
    return receipt, rows


def read_phase(cfg, stage, winner=None):
    root = ROOT / stage
    value = read_json(root / 'complete.json')
    cells = schedule(cfg, stage, winner)
    size = PREFIX if stage == 'screen' else 80
    base.require(value['passed'] and value['binding'] == digest(cfg) and value['experiment_stage'] == stage
                 and value['rows'] == size * len(cells), 'Unsealed phase')
    checked_outputs(root, value['files'])
    return {key: read_cell(root, cfg, *key, size)[1] for key in cells}


def run():
    from .paper1600_run_control import require_controller_limits
    from .warm_block_handoff_report import create_report

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    attempt = _derive(reference.reference.trial.baseline.stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
    ), ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg, path = config(), ROOT / 'config.json'
            base.require(not path.exists() or read_json(path) == cfg, 'Frozen experiment changed')
            if (ROOT / 'complete.json').exists():
                return
            budget(16 << 20)
            if not path.exists():
                for name in cfg['new_sources']:
                    destination = ROOT / 'source' / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(PROJECT / name, destination)
                atomic_json(path, cfg)
            checked_outputs(ROOT / 'source', {name: cfg['sources'][name] for name in cfg['new_sources']})
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n\n'
                f'python3 -B -m {ENTRY} status\n', encoding='utf8')
            verify_contract(cfg)

            def execute(stage, winner=None):
                publish(stage, progress=str(ROOT / stage / 'progress.json'), selected_optimization=winner)
                job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                           experiment_stage=stage, selected_optimization=winner,
                           output=str(ROOT / stage), config_sha256=sha_file(path))
                attempt('handoff_' + stage, ROOT / stage / 'complete.json', None, gpu=True, job=job)
                return read_phase(cfg, stage, winner)

            screen = execute('screen')
            winner, _ = create_report(ROOT, screen, None, None)
            full = execute('full', winner) if winner else None
            winner, files = create_report(ROOT, screen, winner, full)
            atomic_json(ROOT / 'complete.json', dict(passed=True, selected_optimization=winner,
                        full=full is not None, config_sha256=sha_file(path), files=files))
            checked_outputs(ROOT / 'report', files)
            publish('complete', selected_optimization=winner, full=full is not None,
                    report=str(ROOT / 'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


def verify_contract(cfg):
    path = CONTRACT_ROOT / 'contracts.json'
    receipt = read_json(path)
    owner = read_json(CONTRACT_ROOT / 'owners/handoff_contracts.json')
    original = read_json(CONTRACT_ROOT / 'config.json')
    base.require(owner['sha256'] == cfg['fixed_image_contract_sha256'] == sha_file(path)
                 and receipt['binding'] == digest(original) and receipt['passed']
                 and not receipt['cuda_initialized'] and receipt['tests'] == 8
                 and receipt['build_sha256'] == cfg['native_build_sha256'] == sha_file(NATIVE_BUILD / 'build.json'),
                 'Missing fixed-image input contract')
    modules = ('moe_am/warm_block_handoff.py', 'moe_am/warm_block_handoff_cuda.cpp',
               'moe_am/warm_block_handoff_cuda.py', 'moe_am/warm_block_handoff_probe.py',
               'tests/test_warm_block_handoff.py')
    base.require(all(original['sources'][name] == cfg['sources'][name] for name in modules),
                 'Verified transport or probe source changed')


def _event_metrics(result, item, *, grouped, local):
    item.update(input_waits_per_token=0, input_bytes_per_token=0, max_retained_input_bytes=0,
                anchor_ID_wait_mean_us=None, anchor_ID_wait_p95_us=None, anchor_ID_before_Gate=None,
                anchor_ID_lead_mean_us=None, anchor_metadata_sha256='')
    if not local:
        return
    steps = result['decode_steps']
    inputs = result['queue']['inputs']
    first = result['queue']['first_layer_inputs']
    packets = inputs['d2h_packets'] + first['packets']
    total_bytes = inputs['d2h_input_bytes'] + first['d2h_bytes']
    base.require(packets == steps * (9 if grouped else 27) and total_bytes == steps * 225_280
                 and inputs['d2h_copy_calls'] == steps * 53 and inputs['used'] == steps * 27,
                 'Actual input groups, original vectors or fixed slots differ')
    by_gate = {(row['step'], row['target']): row for row in result['gate_events']}
    predictions = result['prediction_events']
    delays, lead, identity = [], [], []
    for p in predictions:
        gate = by_gate[p['step'], p['layer']]
        delays.append((gate['cpu_ready_ns'] - p['enqueued_ns']) / 1000)
        lead.append((gate['native_gate_cpu_ns'] - gate['cpu_ready_ns']) / 1000)
        identity.append([p[k] for k in ('step', 'layer', 'candidate', 'candidate_source',
                         'candidate_publish_seq', 'legal_publish_cutoff', 'score', 'fallback_reason', 'ids')])
    ordered = sorted(delays)
    item.update(input_waits_per_token=packets / steps, input_bytes_per_token=total_bytes / steps,
                max_retained_input_bytes=inputs['retained_native_payload_peak_bytes'],
                anchor_ID_wait_mean_us=fmean(delays), anchor_ID_wait_p95_us=ordered[(len(ordered) * 95 - 1)//100],
                anchor_ID_before_Gate=fmean(float(x > 0) for x in lead), anchor_ID_lead_mean_us=fmean(lead),
                anchor_metadata_sha256=base.fingerprint(identity))


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch
    from paper80_optimization import core, live
    from paper80_single_inflight import policy as single
    from paper80_v2 import batch, matcher, resident
    from . import cache_followup_history as history, idle_twoahead_worker as rows_api
    from . import paper1600_live, paper1600_model, paper1600_stream, paper1600_system_worker as system
    from . import paper_wildchat_supervisor as limits
    from . import warm_block_grid_live, warm_block_grid_policy, warm_block_handoff_cuda as cuda
    from . import warm_block_handoff_probe as probe
    from .warm_block_chunk_live import references
    from .warm_block_layer_timeline import system_runner

    base.require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(EXECUTION),
                 'Unowned timing job')
    job, cfg = read_json(path), read_json(ROOT / 'config.json')
    stage = job['experiment_stage']
    root = ROOT / stage
    binding = digest(cfg)
    base.require(stage in ('screen', 'full') and job['output'] == str(root) and job['binding'] == binding
                 and job['config_sha256'] == sha_file(ROOT / 'config.json')
                 and all(sha_file(PROJECT / name) == value for name, value in cfg['sources'].items()),
                 'Frozen trial or job identity changed')
    verify_contract(cfg)
    native = cuda.load(NATIVE_BUILD)
    root.mkdir(parents=True, exist_ok=True)
    size = PREFIX if stage == 'screen' else 80
    cells = schedule(cfg, stage, job['selected_optimization'])

    def guard():
        check_lease(job['lease_path'])

    guard()
    budget(16 << 20)
    torch.set_num_threads(1)
    source, inputs = base.original_inputs('local', 'handoff_' + job['attempt_nonce'][:12], job['lease_path'])
    input_rows, _, _, order = inputs
    smoke_refs, full_refs = references()
    base.require(order == cfg['order_sha256'] and [r['id'] for r in input_rows] == cfg['full_ids'],
                 'Warm request order differs')
    policy = warm_block_grid_policy.prepare(treatment.CAPS)
    deferred = treatment.deferred_policy()
    counts = warm_block_grid_policy.counts_for(policy)
    observed, proofs, context = deque(), {}, {}
    active = dict(method='lru', short=True, trace=False)
    old_build, demand = paper1600_model.build, paper1600_live.run
    row_table = _derive(rows_api.request_row, (
        ('normal_sha = base._checked_predictions(result, local)',
         "normal_sha = result['_early']['forecast_sha256'] if local else base._checked_predictions(result, False)"),
    ))

    def build(*args, **kwargs):
        items = old_build(*args, **kwargs)
        ctx, bank = items[0], items[0].cpu_history
        context['ctx'] = ctx
        base.require(ctx.expert_slot_engine.slot_count == cfg['slots'] == 895 and
                     items[2].cache_payload_bytes == 15_484_846_080 and
                     items[3].total_process_target_bytes == cfg['sample_bytes'] == 24_000_000_000 and
                     items[3].allocator_limit_bytes == cfg['allocator_bytes'] == 22_000_000_000 and
                     len(bank.coordinates) == cfg['coarse'] == 384 and bank.state.capacity == cfg['fine'] == 64 and
                     bank.bindings['attention_percent'] == 40, 'The reference layout or history changed')
        return items

    def model_arm():
        return 'demand' if active['method'] == 'lru' else 'local'

    def dispatch(ctx, layout, plan, cap, move, monitor, record, meta, *, arm, maximum, reference, audit):
        base.require(arm == model_arm() and not audit, 'Unexpected live method')
        maximum = 9 if active['short'] else maximum
        args = ctx, layout, plan, cap, move, monitor, record, meta
        with ExitStack() as stack:
            diagnostic = stack.enter_context(probe.timeline.capture(ctx)) if active['trace'] else None
            active['diagnostic'] = diagnostic
            if arm == 'local':
                method = active['method']
                selected = deferred if method in ('deferred', 'combined') else policy
                stack.enter_context(warm_block_grid_live.submit_scope(policy))
                previews = stack.enter_context(selected.installed(ctx))
                if method in ('grouped', 'combined'):
                    stack.enter_context(treatment.attach_grouping(native))
                audit_hash = stack.enter_context(probe.equivalence(ctx)) if diagnostic else None
                result = base.local_request(*args, maximum, selected.runner)
                result['_early'] = counts(result, record['expert_ids'].tolist(), previews.events)
                if audit_hash:
                    result['_equivalence'] = audit_hash()
            else:
                result = demand(*args, arm=arm, maximum=maximum, reference=None, audit=False)
                result['_early'] = rows_api.early_fields([], None, None)
        result['_handoff_probe'] = diagnostic
        return result

    def reset():
        base.require(not observed, 'Unconsumed expert copy results')
        ctx = context['ctx']
        ctx.cpu_history.reset_stream()
        ctx.expert_slot_engine.reset_stream()

    def progress(method, round_no, count, phase, finished):
        atomic_json(root / 'progress.json', dict(method=method, round=round_no + 1, completed=count,
                    requests_per_stream=size, phase=phase, completed_streams=finished,
                    total_streams=len(cells), updated=now()))

    def stream(_folder, seq, *, arm, run_one, guard, **_kw):
        finished = 0
        for round_no, method in cells:
            guard()
            folder = cell_path(root, round_no, method)
            receipt = folder / 'complete.json'
            if not receipt.exists():
                folder.mkdir(parents=True, exist_ok=True)
                active.update(method=method, short=True, trace=False)
                local = method != 'lru'
                grouped = method in ('grouped', 'combined')

                def measured(index, row, label, phase):
                    result = run_one(row, index)
                    if not local:
                        label = dict(label, prediction_sha256='')
                    item = row_table(index, row, result, observed, phase, label, [])
                    _event_metrics(result, item, grouped=grouped, local=local)
                    item.update(method=method, round=round_no + 1)
                    return item, result

                reset()
                progress(method, round_no, 0, 'warmup', finished)
                t0 = time.perf_counter()
                warm = run_one(seq[0], 0)
                base.require(warm['decode_steps'] == 8, 'Invalid warm-up')
                if local:
                    base.require(observed.popleft() <= 1 and not observed, 'Warm-up copy limit changed')
                del warm
                preparation_ms = (time.perf_counter() - t0) * 1e3
                reset()
                files = {}
                if stage == 'screen' and round_no == 0:
                    active['trace'] = True
                    progress(method, round_no, 0, 'diagnostic', finished)
                    checks = []
                    for index in range(2):
                        with probe.native_ids(lambda: active.get('diagnostic')) as stamps:
                            item, result = measured(index, seq[index], smoke_refs[index], 'smoke')
                        base.require(item['decode_steps'] == 8, 'Incomplete real diagnostic')
                        checks.append(dict(id=item['id'], anchor_sha256=item['anchor_metadata_sha256'],
                                           equivalence=result.get('_equivalence'),
                                           layers=probe.resolve(result, result['_handoff_probe'], stamps)))
                        active['diagnostic'] = None
                        del result
                    atomic_json(folder / 'diagnostic.json', checks)
                    files['diagnostic.json'] = sha_file(folder / 'diagnostic.json')
                    reset()

                active.update(short=False, trace=False)
                started = time.perf_counter()
                results = []
                progress(method, round_no, 0, 'timing', finished)
                for index, row in enumerate(seq[:size]):
                    item, result = measured(index, row, full_refs[index], stage)
                    results.append(item)
                    del result
                    if (index + 1) % 2 == 0 or index + 1 == size:
                        progress(method, round_no, index + 1, 'timing', finished)
                continuous_ms = (time.perf_counter() - started) * 1e3
                budget(2 << 20)
                base.write_csv(folder / 'requests.csv', results)
                files['requests.csv'] = sha_file(folder / 'requests.csv')
                atomic_json(receipt, dict(method=method, round=round_no, passed=True, binding=binding,
                            attempt_nonce=job['attempt_nonce'], files=files, warmup_ms=preparation_ms,
                            continuous_ms=continuous_ms))
            read_cell(root, cfg, round_no, method, size)
            proofs[str(receipt.relative_to(root))] = sha_file(receipt)
            finished += 1
            progress(method, round_no, size, 'stream_complete', finished)
        return dict(completed=size * finished, arm=arm, completed_plans=finished)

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
        artifact = system_runner(system, model_arm)(source, guard)
    guard()
    setup_path = Path(artifact['attempt_setup_path'])
    setup = read_json(setup_path)
    base.require(setup['allocation']['resident_layers'] == [1] and
                 setup['allocation']['gpu_slot_count'] == 895 and artifact['completed'] == size * len(cells),
                 'Invalid model placement or incomplete warm stream')
    atomic_json(root / 'complete.json', dict(passed=True, binding=binding, stage=job['stage'], policy='lru',
                arm='grid', round=0, rows=artifact['completed'], files=proofs, experiment_stage=stage,
                setup_path=str(setup_path), setup_sha256=sha_file(setup_path)))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=artifact['completed'], at=now()))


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
        for stage in ('screen', 'full'):
            progress = ROOT / stage / 'progress.json'
            if progress.exists():
                status[stage] = read_json(progress)
        print(json.dumps(status, ensure_ascii=False, indent=2))
