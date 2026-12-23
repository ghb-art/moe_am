"""Compare projected residual 6544, retained 6544 and demand LRU on WildChat."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shlex
import shutil

from paper80_v2.resident import _derive

from . import paired_residual_live as single, paired_residual_6544_runtime as projected
from . import warm_block_gate_bench as baseline, warm_block_handoff_bench as prior
from .cache_followup_live import require
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, now, read_json, sha_file

ROOT = single.ROOT.with_name('deepseek_wildchat_lru24g_paired_residual_6544_v2')
EXECUTION = single.EXECUTION.with_name(ROOT.name)
PROJECT = single.PROJECT
ENTRY = 'moe_am.paired_residual_6544'
UNIT = 'moe-wildchat-residual-6544-20261126-v2'
METHODS = ('lru', 'old6544', 'new6544')
RUN_ORDER = ('new6544', 'old6544', 'lru')
FILES = ('paired_residual_6544.py', 'paired_residual_6544_runtime.py', 'paired_residual_6544_report.py')
NATIVE_BUILD = prior.NATIVE_BUILD


def budget(extra=0):
    values = single.previous.disk_budget(extra, root=ROOT, execution=EXECUTION)
    if values['new_bytes'] + extra > 64 << 20:
        raise RuntimeError('The comparison reached its 64 MiB artifact budget')
    return values


def publish(phase, **fields):
    values = dict(phase=phase, updated=now(), **fields)
    atomic_json(ROOT/'status.json', values)
    print(json.dumps(values, ensure_ascii=False), flush=True)


def configuration():
    old_path = baseline.ROOT/'config.json'
    old = read_json(old_path)
    seal = read_json(baseline.ROOT/'complete.json')
    require(old == baseline.config() and seal['passed'] and seal['full']
            and seal['config_sha256'] == sha_file(old_path), 'Previous validated 6544 setup changed')
    checked_outputs(baseline.ROOT/'report', seal['files'])
    baseline.read_phase(old, 'full', 'combined_ids')
    new = single.configuration()
    previous_run = read_json(single.ROOT/'complete.json')
    require(previous_run['passed'] and previous_run['config_sha256'] == sha_file(single.ROOT/'config.json')
            and read_json(single.ROOT/'config.json') == new and new['order_sha256'] == old['order_sha256'],
            'The measured one-layer projected model or input stream changed')
    sources = {**old['sources'], **new['sources']}
    additions = {f'moe_am/{name}': sha_file(Path(__file__).with_name(name)) for name in FILES}
    return dict(old, extension=new['extension'], calibration_path=new['calibration_path'],
        calibration_sha256=new['calibration_sha256'], model_revision=new['model_revision'],
        order=list(RUN_ORDER), sources={**sources, **additions}, new_sources=list(additions),
        old_config_sha256=sha_file(old_path), old_complete_sha256=sha_file(baseline.ROOT/'complete.json'),
        old_full_sha256=sha_file(baseline.ROOT/'full/complete.json'),
        old_smoke_sha256=sha_file(baseline.ROOT/'screen/r0/combined_ids/diagnostic.json'),
        last_oneahead_complete_sha256=sha_file(single.ROOT/'complete.json'),
        scope='Warm 80 requests, 895 slots, single in-flight whole-expert copy, per-expert dispatch',
        prediction_caps=[6, 5, 4, 4], anchors=list(projected.handoff.ANCHORS),
        score_space='W[target](gamma[target] * FP32 grouped prefix sum) plus projected true anchor',
        confidence='Frozen one-ahead anchor scale applies to the entire selected group',
        native_ids='reuse same CPU dispatch IDs in all three arms')


def schedule(cfg, stage, _):
    require(stage == 'full' and cfg['order'] == list(RUN_ORDER), 'Unexpected formal timing plan')
    return [(0, name) for name in RUN_ORDER]


def references(cfg):
    checked_outputs(baseline.ROOT, {'config.json': cfg['old_config_sha256'],
                                  'complete.json': cfg['old_complete_sha256'],
                                  'full/complete.json': cfg['old_full_sha256'],
                                  'screen/r0/combined_ids/diagnostic.json': cfg['old_smoke_sha256']})
    rows = baseline.read_phase(read_json(baseline.ROOT/'config.json'), 'full', 'combined_ids')[0, 'combined_ids']
    smoke = read_json(baseline.ROOT/'screen/r0/combined_ids/diagnostic.json')
    return rows, smoke


def execute_request(ctx, arm, args, *, maximum, active, policy, deferred, native, record, counts,
                    demand, rows_api, submit_scope, local_request):
    from .paired_residual_live_runtime import collect_smoke

    with ExitStack() as stack:
        stack.enter_context(active['native_id_scope'].install_capture())
        if arm == 'demand':
            result = demand(*args, arm=arm, maximum=maximum, reference=None, audit=False)
            result['_early'] = rows_api.early_fields([], None, None)
            return result
        new = active['method'] == 'new6544'
        stack.enter_context(submit_scope(policy))
        session = stack.enter_context(projected.predictor_session(ctx, deferred, projected=new))
        stack.enter_context(projected.handoff.attach_grouping(native))
        audit = stack.enter_context(collect_smoke(ctx)) if new and active['trace'] else None
        result = local_request(*args, maximum, deferred.runner)
        result['_early'] = projected.inspect_forecasts(record['expert_ids'], result, session.events, counts)
    if audit is not None:
        if 'shadow' not in active:
            active['shadow'] = ctx.cpu_history.new_predictor()
        result['_projection_audit'] = projected.verify_smoke(ctx, audit, record, result, active['shadow'])
    return result


def smoke_record(item, result, index, method, trusted):
    native = {field: item[field] for field in single.NATIVE}
    require(item['decode_steps'] == 8, 'The fixed real smoke must contain eight decode steps')
    audit = result.get('_projection_audit')
    if method == 'old6544':
        require(item['id'] == trusted[index]['id'] and item['anchor_metadata_sha256'] == trusted[index]['anchor_sha256'],
                'Original 6544 smoke selected different history or IDs')
    if method == 'new6544':
        require(audit is not None and audit['norm_checks'] == 200 and audit['anchor_matches'] == 56
                and audit['projection_checks'] == 200, 'Insufficient live projected group checks')
    return dict(native=native, projection=audit, anchor_sha256=item['anchor_metadata_sha256'])


def compare_formal(item, expected):
    require(all(str(item[field]) == expected[field] for field in single.NATIVE),
            f"Native output differed for {item['method']} request {item['index']}")
    if item['method'] == 'old6544':
        names = ('prediction_sha256', 'anchor_metadata_sha256')
        require(all(item[k] == expected[k] for k in names), 'Original grouped method forecast differs')


def make_worker():
    from . import warm_block_native_ids as native_ids

    dispatch_start = "        with ExitStack() as stack:\n            diagnostic = stack.enter_context(probe.timeline.capture(ctx))"
    import inspect

    raw = inspect.getsource(prior.worker)
    start = raw.index(dispatch_start)
    end = raw.index('\n    def reset():', start)
    return _derive(prior.worker, (
        ("source, inputs = base.original_inputs('local', 'handoff_'", "source, inputs = base.original_inputs('local', 'residual6544_'"),
        ('    smoke_refs, full_refs = references()', '    smoke_refs, full_refs = references()\n'
         '    old_full, old_smoke = reference_forecasts(cfg)'),
        ('''"normal_sha = result['_early']['forecast_sha256'] if local else base._checked_predictions(result, False)"),''',
         '''"normal_sha = result['_early']['forecast_sha256'] if local else base._checked_predictions(result, False)"),
        ("'stop_reason', 'prediction_sha256'):", "'stop_reason'):"),'''),
        ("        context['ctx'] = ctx\n", "        context['ctx'] = ctx\n        context['ordinary'] = bank\n"),
        (raw[start:end],
         "        return execute_request(ctx, arm, args, maximum=maximum, active=active, policy=policy,\n"
         "            deferred=deferred, native=native, record=record, counts=counts, demand=demand,\n"
         "            rows_api=rows_api, submit_scope=warm_block_grid_live.submit_scope, local_request=base.local_request)\n"),
        ("        ctx.cpu_history.reset_stream()\n        ctx.expert_slot_engine.reset_stream()",
         "        active.pop('shadow', None)\n"
         "        ordinary = context['ordinary']\n"
         "        ctx.cpu_history = ordinary.projected_6544 if active['method']=='new6544' else ordinary\n"
         "        ctx.cpu_history.reset_stream()\n        ctx.expert_slot_engine.reset_stream()"),
        ("                grouped = method in ('grouped', 'combined')", "                grouped = local\n\n"
         "                def request(row, index):\n"
         "                    with native_ids.dispatch(reuse=True) as scope:\n"
         "                        active['native_id_scope'] = scope\n"
         "                        return run_one(row, index)"),
        ('                    result = run_one(row, index)', '                    result = request(row, index)'),
        ('                    item.update(method=method, round=round_no + 1)',
         "                    item.update(method=method, round=round_no + 1, native_id_source='cpu_dispatch')\n"
         "                    if phase != 'smoke':\n                        compare_formal(item, old_full[index])"),
        ('                warm = run_one(seq[0], 0)', '                warm = request(seq[0], 0)'),
        ("                if stage == 'screen' and round_no == 0:", '                if round_no == 0:'),
        ("                        with probe.native_ids(lambda: active.get('diagnostic')) as stamps:\n"
         "                            item, result = measured(index, seq[index], smoke_refs[index], 'smoke')\n"
         "                        base.require(item['decode_steps'] == 8, 'Incomplete real diagnostic')\n"
         "                        checks.append(dict(id=item['id'], anchor_sha256=item['anchor_metadata_sha256'],\n"
         "                                           equivalence=result.get('_equivalence'),\n"
         "                                           layers=probe.resolve(result, result['_handoff_probe'], stamps)))\n"
         "                        active['diagnostic'] = None",
         "                        item, result = measured(index, seq[index], smoke_refs[index], 'smoke')\n"
         "                        checks.append(smoke_record(item, result, index, method, old_smoke))"),
        ("        stack.enter_context(history.installed(Path(cfg['bank_root']), 384, 64, 40, guard))",
         "        stack.enter_context(history.installed(Path(cfg['bank_root']), 384, 64, 40, guard))\n"
         "        stack.enter_context(projected_histories(cfg, guard))"),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, schedule=schedule,
       reference_forecasts=references, execute_request=execute_request, native_ids=native_ids,
       compare_formal=compare_formal, smoke_record=smoke_record, projected_histories=projected.histories)


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == 'moe_am.paired_residual_live' else arg
            for arg in single.launch_command()]


def accepted(cfg):
    folder = ROOT/'full'
    proof = folder/'complete.json'
    receipt = read_json(proof)
    operator = read_json(ROOT/'owners/paired_residual_6544.json')
    attempt = Path(operator['attempt'])
    require(operator['gpu'] and Path(operator['proof']) == proof and operator['sha256'] == sha_file(proof)
            and all(operator[f'{k}_sha256'] == sha_file(attempt/f'{k}.json') for k in ('terminal', 'release'))
            and usable(attempt, True) and receipt['passed'] and receipt['rows'] == 240
            and receipt['binding'] == digest(cfg) and sha_file(receipt['setup_path']) == receipt['setup_sha256'],
            'Incomplete three-arm run, setup or verified GPU release')
    checked_outputs(folder, receipt['files'])
    runs = {method: prior.read_cell(folder, cfg, 0, method, 80) for method in METHODS}
    phase = [tuple(r[k] for k in single.NATIVE) for r in runs['lru'][1]]
    smoke = None
    for name, (marker, rows) in runs.items():
        require(phase == [tuple(row[k] for k in single.NATIVE) for row in rows], 'Native outputs differed across groups')
        path = prior.cell_path(folder, 0, name)/'diagnostic.json'
        short = read_json(path)
        current = [row['native'] for row in short]
        if smoke is None:
            smoke = current
        require(len(current) == 2 and smoke == current and 'diagnostic.json' in marker['files'], 'Short native labels differ')
        for r in rows:
            steps = int(r['decode_steps'])
            demand = int(r['decode_demand_copies'])
            copied = int(r['decode_prefetch_copies'])
            lookup = int(r.get('history_lookups', 0))
            require((demand + copied)*17_301_504 == int(r['decode_transfer_bytes'])
                    and r['native_id_source'] == 'cpu_dispatch'
                    and float(r['device_sample_peak']) <= cfg['sample_bytes'], 'Copies, dispatch or memory sample differ')
            require((not copied and not lookup) if name == 'lru' else lookup == 7*steps, 'Invalid anchor lookup count')
    return runs


def run():
    from .paper1600_run_control import require_controller_limits
    from .paired_residual_6544_report import report

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    (EXECUTION/'source').mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        cfg, path = configuration(), ROOT/'config.json'
        require(not path.exists() or read_json(path) == cfg, 'Frozen projected 6544 configuration changed')
        budget(16 << 20)
        atomic_json(path, cfg)
        for name in FILES:
            shutil.copyfile(Path(__file__).with_name(name), EXECUTION/'source'/name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch_command())+'\n', encoding='utf-8')
        attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                          ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
        try:
            publish('full')
            out = ROOT/'full'
            job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                       experiment_stage='full', selected_optimization=None, output=str(out),
                       config_sha256=sha_file(path))
            attempt('paired_residual_6544', out/'complete.json', None, gpu=True, job=job)
            publish('report')
            proof = report(ROOT, accepted(cfg), cfg)
            atomic_json(ROOT/'complete.json', dict(passed=True, requests=80, arms=3,
                        config_sha256=sha_file(path), report_sha256=sha_file(proof),
                        worker_owner_sha256=sha_file(ROOT/'owners/paired_residual_6544.json')))
            publish('complete', report=str(proof.parent/'summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


def main():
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
        status = ROOT/'status.json'
        values = read_json(status) if status.exists() else dict(phase='not_started')
        p = ROOT/'full/progress.json'
        if p.exists():
            values['progress'] = read_json(p)
        print(json.dumps(values, ensure_ascii=False))


if __name__ == '__main__':
    main()
