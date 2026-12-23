"""Profile the current warm 6544 phases and test ordered CPU-ID reuse."""

import argparse
import fcntl
import json
from pathlib import Path
import shlex
import shutil

from paper80_v2.resident import _derive

from . import warm_block_handoff_bench as prior, warm_block_kernel_phases as kernels
from . import warm_block_native_ids as native_ids
from .cache_followup_live import require
from .cache_followup_queue import PROJECT, checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file


ENTRY = 'moe_am.warm_block_gate_bench'
UNIT = 'moe-wildchat-6544-native-id-v1'
ROOT = prior.ROOT.with_name('deepseek_wildchat_lru24g_6544_native_id_v1')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
METHODS = ('lru', 'combined', 'combined_ids', 'lru_ids')
publish = _derive(prior.grid.publish, (), ROOT=ROOT)
budget = _derive(prior.grid.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else
            ENTRY if arg == prior.ENTRY else arg for arg in prior.launch_command()]


def is_local(method):
    return method.startswith('combined')


def reused(method):
    return method.endswith('_ids')


def config():
    path = prior.ROOT / 'config.json'
    baseline = read_json(path)
    sealed = read_json(prior.ROOT / 'complete.json')
    require(baseline == prior.config() and sealed['passed'] and sealed['full']
            and sealed['selected_optimization'] == 'combined' and sealed['config_sha256'] == sha_file(path),
            'The completed 80-request combined control changed')
    checked_outputs(prior.ROOT / 'report', sealed['files'])
    prior.verify_contract(baseline)
    source_names = ('moe_am/warm_block_gate_bench.py', 'moe_am/warm_block_gate_report.py',
                    'moe_am/warm_block_kernel_phases.py', 'moe_am/warm_block_native_ids.py',
                    'tests/test_warm_block_native_ids.py')
    hashes = {name: sha_file(PROJECT / name) for name in source_names}
    return dict(baseline, sources={**baseline['sources'], **hashes}, new_sources=list(hashes),
                prior_receipt_sha256=sha_file(prior.ROOT / 'complete.json'),
                screen_rounds=[list(METHODS), list(reversed(METHODS))],
                scope='Current combined 6544 and matched demand LRU, with native ID reuse as one change',
                diagnostic='Both retained input requests, 8 real decode steps each, CUPTI plus CPU phase markers')


def schedule(cfg, stage, winner=None):
    if stage == 'screen':
        return [(i, method) for i, order in enumerate(cfg['screen_rounds']) for method in order]
    require(stage == 'full' and winner == 'combined_ids', 'Invalid full confirmation arm')
    return [(0, name) for name in ('combined', 'lru_ids', 'combined_ids')]


def read_phase(cfg, stage, selected=None):
    root = ROOT / stage
    receipt = read_json(root / 'complete.json')
    cells = schedule(cfg, stage, selected)
    size = prior.PREFIX if stage == 'screen' else 80
    require(receipt['passed'] and receipt['binding'] == digest(cfg) and receipt['experiment_stage'] == stage
            and receipt['rows'] == size * len(cells), 'Incomplete timing stage')
    checked_outputs(root, receipt['files'])
    return {key: prior.read_cell(root, cfg, *key, size)[1] for key in cells}


def run():
    from .paper1600_run_control import require_controller_limits
    from .warm_block_gate_report import report

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg, path = config(), ROOT / 'config.json'
            if path.exists():
                require(read_json(path) == cfg, 'Frozen Gate trial changed')
            if (ROOT / 'complete.json').is_file():
                return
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
                attempt('native_id_' + stage, ROOT / stage / 'complete.json', None, gpu=True, job=job)
                return read_phase(cfg, stage, selected)

            screen = execute('screen')
            eligible, _ = report(ROOT, screen)
            full = execute('full', 'combined_ids') if eligible else None
            _, files = report(ROOT, screen, full)
            receipt = dict(passed=True, full=full is not None, config_sha256=sha_file(path), files=files)
            checked_outputs(ROOT / 'report', files)
            atomic_json(ROOT / 'complete.json', receipt)
            publish('complete', full=full is not None, report=str(ROOT / 'report/summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


def make_worker():
    """Reuse all cache/reset, model validation, and stream receipt machinery."""
    return _derive(prior.worker, (
        ("    def model_arm():\n        return 'demand' if active['method'] == 'lru' else 'local'",
         "    def model_arm():\n        return 'local' if is_local(active['method']) else 'demand'"),
        ("            diagnostic = stack.enter_context(probe.timeline.capture(ctx)) if active['trace'] else None\n"
         "            active['diagnostic'] = diagnostic",
         "            state = active.get('native_id_scope')\n"
         "            if state is not None and state.reuse:\n"
         "                stack.enter_context(state.install_capture())\n"
         "            diagnostic = stack.enter_context(probe.timeline.capture(ctx, annotate=True)) if active['trace'] else None\n"
         "            active['diagnostic'] = diagnostic\n"
         "            profiler = None\n"
         "            if diagnostic is not None:\n"
         "                stack.enter_context(kernels.markers(ctx, diagnostic))\n"
         "                profiler = stack.enter_context(torch.profiler.profile(activities=[\n"
         "                    torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]))"),
        ("                method = active['method']\n"
         "                selected = deferred if method in ('deferred', 'combined') else policy",
         "                selected = deferred"),
        ("                if method in ('grouped', 'combined'):\n"
         "                    stack.enter_context(treatment.attach_grouping(native))",
         "                stack.enter_context(treatment.attach_grouping(native))"),
        ("        result['_handoff_probe'] = diagnostic\n        return result",
         "        result['_handoff_probe'] = diagnostic\n"
         "        result['_native_id_source'] = 'cpu_dispatch' if state is not None and state.reuse else 'gate_gpu_capture'\n"
         "        result['_phase_profiler'] = profiler\n        return result"),
        ("                local = method != 'lru'\n                grouped = method in ('grouped', 'combined')",
         "                local = is_local(method)\n                grouped = local\n\n"
         "                def request(row, index):\n"
         "                    get_probe = (lambda: active.get('diagnostic')) if active['trace'] else None\n"
         "                    with native_ids.dispatch(reuse=reused(method), get_probe=get_probe) as state:\n"
         "                        active['native_id_scope'] = state\n"
         "                        result = run_one(row, index)\n"
         "                        result['_id_stamps'] = state.stamps if get_probe is not None else None\n"
         "                        return result"),
        ('                    result = run_one(row, index)\n                    if not local:',
         '                    result = request(row, index)\n                    if not local:'),
        ('                    item.update(method=method, round=round_no + 1)',
         "                    item.update(method=method, round=round_no + 1, native_id_source=result['_native_id_source'])"),
        ('                warm = run_one(seq[0], 0)', '                warm = request(seq[0], 0)'),
        ("                        with probe.native_ids(lambda: active.get('diagnostic')) as stamps:\n"
         "                            item, result = measured(index, seq[index], smoke_refs[index], 'smoke')",
         "                        item, result = measured(index, seq[index], smoke_refs[index], 'smoke')\n"
         "                        stamps = result['_id_stamps']"),
        ("                                           equivalence=result.get('_equivalence'),\n"
         "                                           layers=probe.resolve(result, result['_handoff_probe'], stamps)))",
         "                                           equivalence=result.get('_equivalence'),\n"
         "                                           kernels=kernels.resolve(result['_phase_profiler'], torch, 8,\n"
         "                                               result['shared_copy']['shared_moved_before_wait']),\n"
         "                                           moved_shared=result['shared_copy']['shared_moved_before_wait'],\n"
         "                                           outside_ns=kernels.outside(result['_handoff_probe'].resolve(\n"
         "                                               result, result['shared_copy'])),\n"
         "                                           layers=probe.resolve(result, result['_handoff_probe'], stamps)))"),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, schedule=schedule,
       is_local=is_local, reused=reused, native_ids=native_ids, kernels=kernels)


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
