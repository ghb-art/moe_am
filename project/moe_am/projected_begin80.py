"""Run the grouped 6544 first-input wake and both controls on the fixed WildChat stream."""
import argparse
import fcntl
import shlex
import shutil
from pathlib import Path

from paper80_v2.resident import _derive

from . import projected_group_pilot as pilot
from .cache_followup_live import require
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file


ROOT = pilot.ROOT.with_name('deepseek_projected_begin80_v1')
EXECUTION = pilot.EXECUTION.with_name(ROOT.name)
PROJECT = pilot.previous.PROJECT
ENTRY = 'moe_am.projected_begin80'
UNIT = 'moe-projected-begin80-20261126-v1'
ORDERS = (('new6544', 'deferred_begin', 'lru'), ('lru', 'deferred_begin', 'new6544'))
FILES = ('moe_am/projected_begin80.py', 'moe_am/projected_group_pilot.py',
         'moe_am/projected_defer_begin.py', 'tests/test_projected_defer_begin.py',
         'tests/test_projected_defer_begin_lifecycle.py')
publish = _derive(pilot.measured.retained.publish, (), ROOT=ROOT)
budget = _derive(pilot.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == pilot.ENTRY else arg
            for arg in pilot.command()]


def execute(ctx, arm, args, *, active, **options):
    if not active.get('opening'):
        return pilot.execute(ctx, arm, args, active=active, **options)
    with pilot.opening(ctx) as probe:
        result = pilot.execute(ctx, arm, args, active=dict(active, opening=False), **options)
    steps = result['decode_steps']
    require(probe.calls == steps + 1 and len(probe.layers) == steps, 'Incomplete dense0 observations')
    result['_opening_ms'] = []
    result['_adjacent_ms'] = []
    for t in range(steps):
        begin = probe.tokens[t][0][0]
        layer = probe.layers[t, 0]
        result['_opening_ms'].append([begin.elapsed_time(layer[s][0]) for s in ('enter', 'ffn_end')])
        if t:
            previous_end = probe.tokens[t - 1][1][0]
            result['_adjacent_ms'].append([previous_end.elapsed_time(begin),
                                           previous_end.elapsed_time(layer['enter'][0])])
    return result


def make_worker():
    # Keep the pilot's real model, warm reset, stream order, router and request
    # comparisons. Only the stream length and the independent diagnostic round change.
    save_opening = "files[name] = sha_file(folder/name)\\n                    results.append(item)"
    save_both = ("files[name] = sha_file(folder/name)\\n"
                 "                        name = f'adjacent{index}.json'\\n"
                 "                        atomic_json(folder/name, result.pop('_adjacent_ms'))\\n"
                 "                        files[name] = sha_file(folder/name)\\n                    results.append(item)")
    factory = _derive(pilot.make_worker, (('entrypilot_', 'begin80_'),
                                         ('(round_no == 2)', '(round_no == 1)'),
                                         (save_opening, save_both)), ROOT=ROOT, EXECUTION=EXECUTION,
                      budget=budget, execute=execute)
    return factory()


def run():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    source = EXECUTION / 'source'
    source.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = ROOT / 'complete.json'
        if seal.exists():
            checked_outputs(ROOT / 'report', read_json(seal)['files'])
            return
        try:
            original = read_json(pilot.ROOT / 'config.json')
            require(read_json(pilot.ROOT / 'complete.json')['passed']
                    and len(set(original['full_ids'])) == 80, 'Missing validated pilot or request stream')
            additions = {name: sha_file(PROJECT / name) for name in FILES}
            cfg = dict(original, sources={**original['sources'], **additions},
                       pilot_size=80, pilot_orders=[list(order) for order in ORDERS],
                       pilot_method='Original 6544 and first-input wake, with native demand LRU',
                       rounds=['quiet', 'opening_diagnostic'], paired_bootstrap_seed=17,
                       pilot_seal_sha256=sha_file(pilot.ROOT / 'complete.json'))
            path = ROOT / 'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Existing run identities changed')
            budget(16 << 20)
            atomic_json(path, cfg)
            for name in FILES:
                dest = source / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT / name, dest)
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(command())+'\n')
            out = ROOT / 'full'
            job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                       experiment_stage='full', selected_optimization=None, output=str(out),
                       config_sha256=sha_file(path))
            attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            publish('running', progress=str(out / 'progress.json'))
            attempt('begin80', out / 'complete.json', None, gpu=True, job=job)
            require(read_json(out / 'complete.json')['rows'] == 480, 'Incomplete matched streams')
            publish('report')
            from . import projected_begin80_report
            shutil.copyfile(projected_begin80_report.__file__, source / 'moe_am/projected_begin80_report.py')
            files = projected_begin80_report.report(ROOT, cfg)
            checked_outputs(ROOT / 'report', files)
            atomic_json(seal, dict(passed=True, files=files, config_sha256=sha_file(path),
                                   report_source_sha256=sha_file(source / 'moe_am/projected_begin80_report.py'),
                                   worker_sha256=sha_file(out / 'complete.json'),
                                   owner_sha256=sha_file(ROOT / 'owners/begin80.json')))
            publish('complete', report=str(ROOT / 'report/summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'worker':
        make_worker()(args.job)
    elif args.action == 'run':
        run()
    else:
        for p in (ROOT / 'status.json', ROOT / 'full/progress.json'):
            if p.exists():
                print(p.read_text())
