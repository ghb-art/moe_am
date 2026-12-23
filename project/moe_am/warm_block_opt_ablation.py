"""Paired ablations of three 6544 optimizations and a selected full comparison."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import random
import shlex
import shutil
from statistics import fmean

from paper80_v2.resident import _derive

from . import warm_block_latest_timeline as baseline, warm_block_native_ids
from . import warm_block_batch_experts as batch_experts
from . import warm_block_group_input as group_input, warm_block_pressure as pressure_policy
from .cache_followup_live import fingerprint, require
from .cache_followup_queue import PROJECT, checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .warm_lookahead import NATIVE


ENTRY = 'moe_am.warm_block_opt_ablation'
UNIT = 'moe-wildchat-6544-opt-ablation-v2'
ROOT = baseline.ROOT.with_name('deepseek_wildchat_lru24g_6544_opt_ablation_v2')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
BUILD_ROOT = ROOT.with_name('deepseek_wildchat_lru24g_6544_opt_ablation_v1')
BATCH_BUILD = EXECUTION.with_name(BUILD_ROOT.name) / 'native'
prior = baseline.prior
publish = _derive(prior.grid.publish, (), ROOT=ROOT)
budget = _derive(prior.grid.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
SCREEN = ('lru_ids', 'combined_ids', 'lru_batch', 'combined_group', 'combined_batch', 'combined_pressure')
OPTIONS = ('group', 'batch', 'pressure')


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == baseline.ENTRY else arg
            for arg in baseline.launch_command()]


def config():
    before = baseline.config()
    seal = read_json(baseline.ROOT / 'complete.json')
    require(seal['passed'] and seal['rows'] == 160 and read_json(baseline.ROOT / 'config.json') == before,
            'The matched 80-request comparison changed')
    checked_outputs(baseline.ROOT / 'report', seal['files'])
    names = ('warm_block_opt_ablation.py', 'warm_block_opt_report.py', 'warm_block_batch_experts.py',
             'warm_block_batch_experts.cpp', 'warm_block_group_input.py', 'warm_block_pressure.py')
    sources = {f'moe_am/{name}': sha_file(PROJECT / 'moe_am' / name) for name in names}
    # Rotate the same six warm streams in opposite orders under one model.
    order = list(SCREEN)
    random.Random(17).shuffle(order)
    proof = BUILD_ROOT / 'native_batch.json'
    owner = read_json(BUILD_ROOT / 'owners/expert_batch_contract.json')
    native = read_json(proof)
    require(native['passed'] and native['cpu_only'] and native['build_sha256'] == sha_file(BATCH_BUILD / 'build.json')
            and owner['sha256'] == sha_file(proof) and usable(Path(owner['attempt']), gpu=False),
            'The validated CPU build or its release evidence is incomplete')
    return dict(before, sources={**before['sources'], **sources}, new_sources=list(sources),
                screen_rounds=[order, order[::-1]], screen_count=prior.PREFIX, full_count=80,
                native_batch_build_sha256=sha_file(proof),
                baseline_timeline_sha256=sha_file(baseline.ROOT / 'complete.json'),
                selection_rule='negative paired decode effect in both rounds and pooled 95% upper bound below zero',
                pressure_threshold=1)


def schedule(cfg, stage, selection=None):
    if stage == 'screen':
        return [(round_no, name) for round_no, order in enumerate(cfg['screen_rounds']) for name in order]
    require(stage == 'full' and selection is not None, 'Full stream needs frozen screen selection')
    demand = 'lru_batch' if selection['lru_batch'] else 'lru_ids'
    local = 'combined_' + '+'.join(selection['local']) if selection['local'] else 'combined_ids'
    order = list(dict.fromkeys((demand, 'combined_ids', local)))
    random.Random(17).shuffle(order)
    return [(0, name) for name in order]


def variants(method):
    prefix, names = method.split('_', 1)
    value = frozenset() if names == 'ids' else frozenset(names.split('+'))
    if (prefix not in ('combined', 'lru') or not value <= set(OPTIONS)
            or (prefix == 'lru' and value - {'batch'})):
        raise ValueError(f'Unknown ablation {method}')
    return value


def active_counts(result, labels, previews, counters):
    """Validate every enabled forecast, and reconcile actual prefetch submissions."""
    skipped = getattr(previews, 'skipped', set())
    steps = result['decode_steps']
    events = {(row['step'], row['target']): row for row in result['gate_events']}
    expected = {(step, target) for step in range(steps) for target in range(2, 27)
                if group_input.anchor(step, target) not in skipped}
    invalid = {(row['step'], row['target']) for row in previews.events if not row['ranked_ids']}
    require(events.keys() == expected - invalid and len(events) == len(result['gate_events']),
            'Predicted group delivery differs from its causal selection')
    lookups = len(result['prediction_events'])
    require(lookups + len(skipped) == steps * 7, 'Incomplete active or skipped searches')
    actual_copies = Counter()
    total_hits = prefix_hits = early_copies = 0
    for (step, target), row in events.items():
        truth = set(labels[step][target - 1])
        width = (6, 5, 4, 4)[group_input.horizon(target) - 1]
        top = row['schedule_ids'][:width]
        started = row.get('started_generations', {})
        require(row['prefetch_top_k'] == width and len(top) == width and set(started) <= set(top)
                and len(started) == row['new_prefetch_copies_started'], 'Prefetch escaped its ranked prefix')
        total_hits += len(truth.intersection(row['predicted_ids']))
        prefix_hits += len(truth.intersection(top))
        early_copies += len(started) if group_input.horizon(target) > 1 else 0
        actual_copies.update((target, expert) for expert in started)
    physical = Counter((e['layer'], e['expert']) for e in result['transfers']
                       if e['phase'] == 'decode' and e['kind'] == 'prefetch')
    require(physical == actual_copies, 'Prefetch accounting differs from physical copies')
    return dict(twoahead_started=early_copies, history_lookups=lookups, skipped_groups=len(skipped),
                pressure_demand_copies=0 if counters is None else counters.demand_copies,
                pressure_prefetch_first_used=0 if counters is None else counters.prefetch_first_used,
                prediction_coverage=len(events) / (steps * 25),
                recall_top6_when_offered=total_hits / (len(events) * 6) if events else None,
                recall_top6_all_targets=total_hits / (steps * 25 * 6),
                prefix_recall_all_targets=prefix_hits / (steps * 25 * 6),
                forecast_sha256=fingerprint([(*key, row['schedule_ids']) for key, row in events.items()]))


def validate_request(item, expected, method):
    fields = (*NATIVE, 'native_id_source')
    if 'pressure' not in variants(method):
        fields += ('prediction_sha256', 'anchor_metadata_sha256')
    require(all(str(item[key]) == expected[key] for key in fields),
            f"Request {item['index']} differs from the sealed {method} reference")


def request_metrics(result, item, *, local):
    prior._event_metrics(result, item, grouped=local, local=local)
    predicted = result['_early']
    item.update(
        batched_layers=result['_opt_batch']['batched_layers'],
        batched_experts=result['_opt_batch']['batched_experts'],
        batch_compute_fences=result['_opt_batch']['batch_compute_fences'],
        history_lookups=predicted.get('history_lookups', 0),
        skipped_groups=predicted.get('skipped_groups', 0),
        recall_top6_when_offered=predicted.get('recall_top6_when_offered'),
        recall_top6_all_targets=predicted.get('recall_top6_all_targets'),
    )


def execute_request(ctx, arm, method, args, *, maximum, trace, id_state, native, deferred, policy,
                    expert_batch, labels, demand, rows_api, submit_scope, local_request):
    from . import warm_block_handoff as treatment, warm_block_handoff_probe as probe

    enabled = variants(method)
    local = arm == 'local'
    with ExitStack() as stack:
        stack.enter_context(id_state.install_capture())
        timeline = stack.enter_context(probe.timeline.capture(ctx)) if trace else None
        stats = dict(batched_layers=0, batched_experts=0, batch_compute_fences=0)
        if 'batch' in enabled:
            stats = stack.enter_context(batch_experts.installed(expert_batch))
        pressure = stack.enter_context(pressure_policy.installed()) if 'pressure' in enabled else None
        if local:
            selected = group_input.prepare_policy() if enabled & {'group', 'pressure'} else deferred
            stack.enter_context(submit_scope(policy))
            previews = stack.enter_context(selected.installed(ctx))
            previews.pressure, previews.skipped = pressure, set()
            grouping = group_input.attach if 'group' in enabled else treatment.attach_grouping
            stack.enter_context(grouping(native))
            audit = stack.enter_context(probe.equivalence(ctx)) if trace else None
            result = local_request(*args, maximum, selected.runner)
            if pressure is not None:
                pressure.verify(result)
            result['_early'] = active_counts(result, labels.tolist(), previews, pressure)
            if audit is not None:
                result['_equivalence'] = audit()
        else:
            result = demand(*args, arm=arm, maximum=maximum, reference=None, audit=False)
            result['_early'] = rows_api.early_fields([], None, None)
        if 'batch' in enabled:
            require(stats['batched_layers'] > 0 and stats['batched_experts'] == 6 * stats['batched_layers']
                    and stats['batch_compute_fences'] == stats['batched_layers'],
                    'Batched execution did not reach the real native path')
    result['_handoff_probe'] = timeline
    result['_opt_batch'] = stats
    return result


def smoke_record(item, result, index, method):
    probe = result['_handoff_probe']
    trace = probe.resolve(result, result['shared_copy'])
    wait = sum(layer[2] for _, _, layers in trace['tokens'] for layer in layers) / (trace['steps'] * 1e6)
    if method.startswith('combined'):
        path = baseline.previous.ROOT / 'screen/r0/combined_ids/diagnostic.json'
        expected = read_json(path)[index]
        measured = result['_equivalence']
        if 'pressure' in variants(method):
            require(measured['truth_and_keys_sha256'] == expected['equivalence']['truth_and_keys_sha256'],
                    'Pressure changed real branches or their history keys')
        else:
            require(measured == expected['equivalence'] and item['anchor_metadata_sha256'] == expected['anchor_sha256'],
                    'Independent optimization changed a real branch, key, candidate, prediction, or score')
    return {**item, 'explicit_weight_wait_ms_per_token': wait, 'equivalence': result.get('_equivalence')}


def make_worker():
    # Adopt the original warm cache/reset, native model, and request receipts.
    return _derive(prior.worker, (
        ('    native = cuda.load(NATIVE_BUILD)', "    native = cuda.load(NATIVE_BUILD)\n"
         "    expert_batch = batch_experts.load(BATCH_BUILD)"),
        ('    counts = warm_block_grid_policy.counts_for(policy)\n', ''),
        ("        return 'demand' if active['method'] == 'lru' else 'local'",
         "        return 'local' if active['method'].startswith('combined') else 'demand'"),
        ("        with ExitStack() as stack:\n"
         "            diagnostic = stack.enter_context(probe.timeline.capture(ctx)) if active['trace'] else None\n"
         "            active['diagnostic'] = diagnostic\n"
         "            if arm == 'local':\n"
         "                method = active['method']\n"
         "                selected = deferred if method in ('deferred', 'combined') else policy\n"
         "                stack.enter_context(warm_block_grid_live.submit_scope(policy))\n"
         "                previews = stack.enter_context(selected.installed(ctx))\n"
         "                if method in ('grouped', 'combined'):\n"
         "                    stack.enter_context(treatment.attach_grouping(native))\n"
         "                audit_hash = stack.enter_context(probe.equivalence(ctx)) if diagnostic else None\n"
         "                result = base.local_request(*args, maximum, selected.runner)\n"
         "                result['_early'] = counts(result, record['expert_ids'].tolist(), previews.events)\n"
         "                if audit_hash:\n"
         "                    result['_equivalence'] = audit_hash()\n"
         "            else:\n"
         "                result = demand(*args, arm=arm, maximum=maximum, reference=None, audit=False)\n"
         "                result['_early'] = rows_api.early_fields([], None, None)\n"
         "        result['_handoff_probe'] = diagnostic\n"
         "        return result",
         "        return execute_request(ctx, arm, active['method'], args, maximum=maximum, trace=active['trace'],\n"
         "               id_state=active['native_ids'], native=native, deferred=deferred, policy=policy,\n"
         "               expert_batch=expert_batch, labels=record['expert_ids'], demand=demand, rows_api=rows_api,\n"
         "               submit_scope=warm_block_grid_live.submit_scope, local_request=base.local_request)"),
        ("        finished = 0\n        for round_no, method in cells:",
         "        frozen = baseline.reference_rows(cfg)\n        finished = 0\n        for round_no, method in cells:"),
        ("                local = method != 'lru'\n                grouped = method in ('grouped', 'combined')",
         "                local = method.startswith('combined')\n\n"
         "                def request(row, index):\n"
         "                    with warm_block_native_ids.dispatch(reuse=True) as state:\n"
         "                        active['native_ids'] = state\n"
         "                        return run_one(row, index)"),
        ("                    result = run_one(row, index)\n                    if not local:",
         "                    result = request(row, index)\n"
         "                    if local and 'pressure' in variants(method):\n"
         "                        label = dict(label, prediction_sha256=result['_early']['forecast_sha256'])\n"
         "                    if not local:"),
        ("                    _event_metrics(result, item, grouped=grouped, local=local)\n"
         "                    item.update(method=method, round=round_no + 1)",
         "                    request_metrics(result, item, local=local)\n"
         "                    item.update(method=method, round=round_no + 1, native_id_source='cpu_dispatch')\n"
         "                    if phase != 'smoke':\n"
         "                        validate_request(item, frozen['combined_ids' if local else 'lru_ids'][index], method)"),
        ("                warm = run_one(seq[0], 0)", "                warm = request(seq[0], 0)"),
        ("                if stage == 'screen' and round_no == 0:", "                if round_no == 0:"),
        ("                        with probe.native_ids(lambda: active.get('diagnostic')) as stamps:\n"
         "                            item, result = measured(index, seq[index], smoke_refs[index], 'smoke')\n"
         "                        base.require(item['decode_steps'] == 8, 'Incomplete real diagnostic')\n"
         "                        checks.append(dict(id=item['id'], anchor_sha256=item['anchor_metadata_sha256'],\n"
         "                                           equivalence=result.get('_equivalence'),\n"
         "                                           layers=probe.resolve(result, result['_handoff_probe'], stamps)))\n"
         "                        active['diagnostic'] = None",
         "                        item, result = measured(index, seq[index], smoke_refs[index], 'smoke')\n"
         "                        base.require(item['decode_steps'] == 8, 'Incomplete real diagnostic')\n"
         "                        checks.append(smoke_record(item, result, index, method))"),
    ), ROOT=ROOT, EXECUTION=EXECUTION, BATCH_BUILD=BATCH_BUILD, schedule=schedule, budget=budget, baseline=baseline,
       batch_experts=batch_experts, warm_block_native_ids=warm_block_native_ids, variants=variants,
       execute_request=execute_request, request_metrics=request_metrics,
       validate_request=validate_request, smoke_record=smoke_record)


def read_phase(cfg, stage, selection=None):
    root = ROOT / stage
    receipt = read_json(root / 'complete.json')
    cells = schedule(cfg, stage, selection)
    size = cfg['screen_count'] if stage == 'screen' else cfg['full_count']
    require(receipt['passed'] and receipt['binding'] == digest(cfg) and receipt['experiment_stage'] == stage
            and receipt['rows'] == size * len(cells), 'Unsealed optimization stage')
    checked_outputs(root, receipt['files'])
    return {request: prior.read_cell(root, cfg, *request, size)[1] for request in cells}


def run():
    from .paper1600_run_control import require_controller_limits
    from .warm_block_opt_report import report, select

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if (ROOT / 'complete.json').is_file():
                return
            cfg, path = config(), ROOT / 'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Frozen ablation changed')
            budget(16 << 20)
            if not path.exists():
                for name in cfg['new_sources']:
                    out = ROOT / 'source' / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(PROJECT / name, out)
                atomic_json(path, cfg)
                (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n\n'
                      f'python3 -B -m {ENTRY} status\n', encoding='utf8')
            checked_outputs(ROOT / 'source', {name: cfg['sources'][name] for name in cfg['new_sources']})

            def execute(stage, selected=None):
                publish(stage, selected_optimization=selected)
                job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                           experiment_stage=stage, selected_optimization=selected,
                           output=str(ROOT / stage), config_sha256=sha_file(path))
                attempt('optimization_' + stage, ROOT / stage / 'complete.json', None, gpu=True, job=job)
                return read_phase(cfg, stage, selected)

            screen = execute('screen')
            selected = select(screen)
            atomic_json(ROOT / 'selection.json', selected)
            full = execute('full', selected)
            publish('report')
            files = report(cfg, screen, full, selected)
            checked_outputs(ROOT / 'report', files)
            atomic_json(ROOT / 'complete.json', dict(passed=True, config_sha256=sha_file(path),
                        screen_sha256=sha_file(ROOT / 'screen/complete.json'),
                        full_sha256=sha_file(ROOT / 'full/complete.json'),
                        selection_sha256=sha_file(ROOT / 'selection.json'), files=files))
            publish('complete', report=str(ROOT / 'report/summary.md'), selected_optimization=selected)
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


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
        make_worker()(args.job)
    else:
        path = ROOT / 'status.json'
        status = read_json(path) if path.exists() else {'phase': 'not_started'}
        for stage in ('screen', 'full'):
            progress = ROOT / stage / 'progress.json'
            if progress.is_file():
                status[stage] = read_json(progress)
        print(json.dumps(status, ensure_ascii=False, indent=2))
