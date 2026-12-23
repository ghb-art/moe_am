"""Compare whole-expert and two-half prefetch on the fixed projected 6544 stream."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
import shlex
import shutil

from paper80_v2.resident import _derive

from . import paired_residual_6788 as wide, projected_begin80 as prior
from . import warm_block_chunk_diagnose as diagnose, warm_block_half_transport as half
from .cache_followup_live import require
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .projected_group_pilot import validate as compare_formal
from .projected_progress import budget as comparison_budget

ROOT = prior.ROOT.with_name('deepseek_wildchat_lru24g_projected_6544_half_v4')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
PROJECT = prior.PROJECT
ENTRY = 'moe_am.warm_block_half'
UNIT = 'moe-wildchat-6544-half-v4'
ORDERS = (('half6544', 'new6544'), ('new6544', 'half6544'))
DIAGNOSTIC_SIZE = 8
FILES = ('moe_am/warm_block_half.py', 'moe_am/warm_block_half_transport.py',
         'moe_am/warm_block_half_report.py', 'moe_am/warm_block_chunk_transport.py',
         'moe_am/warm_block_chunk_diagnose.py', 'tests/test_warm_block_half_transport.py')
publish = _derive(wide.retained.publish, (), ROOT=ROOT)
budget = _derive(comparison_budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
projected_request = _derive(wide.retained.execute_request, (
    ("active['method'] == 'new6544'", "active['method'] in ('new6544', 'half6544')"),
))


def command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == prior.ENTRY else arg
            for arg in prior.command()]


def schedule(cfg, stage, _):
    require(stage == 'full', 'Unexpected copy experiment phase')
    return [(i, method) for i, order in enumerate(cfg['half_orders']) for method in order]


def stream_size(cfg, round_no):
    return cfg['diagnostic_size'] if round_no else 80


def summarize_probe(probe, run, labels, totals):
    device = {}
    for start, end, kind, _, _, size, _, _ in probe.pieces:
        item = device.setdefault((kind, size), Counter())
        item['copies'] += 1
        item['total_stream_ms'] += start.elapsed_time(end)
    diagnosis = probe.resolve(run, labels)
    for kind, field in (('demand', 'decode_demand_bytes'), ('prefetch', 'decode_speculative_bytes')):
        require(diagnosis['totals'][kind + '_bytes'] == totals[field],
                'Physical diagnostic bytes differ from the transfer ledger')
    return dict(diagnosis, h2d_units=[dict(kind=kind, bytes_per_unit=size, **item)
                                    for (kind, size), item in sorted(device.items())])


def execute(ctx, arm, args, *, active, record, **options):
    split = active['method'] == 'half6544'
    profiled = active.get('copy_profile', False)
    with ExitStack() as stack:
        probe = stack.enter_context(diagnose.capture(ctx)) if profiled else None
        timing = half.Timings() if profiled else None
        state = stack.enter_context(half.installed(ctx, probe.piece if probe else None,
                                                  chunked=split, timings=timing))
        if timing is not None:
            stack.enter_context(timing.instrument())
        result = projected_request(ctx, arm, args, active=active, record=record, **options)
    steps = result['decode_steps']
    if split:
        require(state.gates_seen == state.native_batches == steps * 26,
                'Incomplete half-expert native-demand coverage')
    totals = half.account(result['transfers'])
    result['_half_counts'] = totals
    if probe is not None:
        diagnostic = summarize_probe(probe, result, record['expert_ids'].tolist(), totals)
        diagnostic['host_timing'] = timing.totals()
        result['_copy_profile'] = diagnostic
    return result


def save_profile(folder, index, item, result, files):
    name = f'profile{index}.json'
    atomic_json(folder / name, dict(id=item['id'], steps=item['decode_steps'], **result['_copy_profile']))
    files[name] = sha_file(folder / name)


def make_worker():
    def adapt(original, edits, **scope):
        edits = (*edits,
            ("'residual6788_' + job['attempt_nonce']", "'half6544_' + job['attempt_nonce']"),
            ("ordinary.projected_6544 if active['method'] in ('new6544', 'new6788') else ordinary",
             "ordinary.projected_6544"),
            ("    size = PREFIX if stage == 'screen' else 80\n", ""),
            ("    def progress(method, round_no, count, phase, finished):\n",
             "    def progress(method, round_no, count, phase, finished):\n"
             "        size = stream_size(cfg, round_no)\n"),
            ("        for round_no, method in cells:\n", "        completed = 0\n"
             "        for round_no, method in cells:\n            size = stream_size(cfg, round_no)\n"),
            ("active.update(method=method, short=True, trace=False)",
             "active.update(method=method, short=True, trace=False, copy_profile=False)"),
            ("active.update(short=False, trace=False)",
             "active.update(short=False, trace=False, copy_profile=bool(round_no))"),
            ("                    return item, result",
             "                    item.update(result['_half_counts'])\n"
             "                    item['decode_transfer_bytes'] = (item['decode_speculative_bytes'] +"
             " item['decode_demand_bytes'])\n                    return item, result"),
            ("                    results.append(item)\n                    del result",
             "                    if active['copy_profile']:\n"
             "                        save_profile(folder, index, item, result, files)\n"
             "                    results.append(item)\n                    del result"),
            ("            finished += 1\n", "            finished += 1\n            completed += size\n"),
            ("return dict(completed=size * finished, arm=arm", "return dict(completed=completed, arm=arm"),
            ("artifact['completed'] == size * len(cells)",
             "artifact['completed'] == sum(stream_size(cfg, r) for r, _ in cells)"),
        )
        scope.update(ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, schedule=schedule,
                     compare_formal=compare_formal, execute_request=execute,
                     save_profile=save_profile, stream_size=stream_size)
        return _derive(original, edits, **scope)

    def adapt_factory(original, edits, **scope):
        return _derive(original, edits, _derive=adapt, **scope)

    return _derive(wide.make_worker, (), _derive=adapt_factory)()


def run():
    from .paper1600_run_control import require_controller_limits
    from .warm_block_half_report import report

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
            previous_path = prior.ROOT / 'config.json'
            previous = read_json(previous_path)
            previous_seal = read_json(prior.ROOT / 'complete.json')
            require(previous_seal['passed'] and previous_seal['config_sha256'] == sha_file(previous_path),
                    'Missing sealed projected 6544 comparison')
            additions = {name: sha_file(PROJECT / name) for name in FILES}
            cfg = dict(previous, sources={**previous['sources'], **additions},
                       half_orders=[list(order) for order in ORDERS], diagnostic_size=DIAGNOSTIC_SIZE,
                       half_bytes=half.HALF_BYTES, rounds=['quiet', 'copy_diagnostic'],
                       control='same projected 6544, whole expert, direct pinned native H2D',
                       cancellation='target native IDs exclude a partial expert, abandon only its unsubmitted half',
                       previous_seal_sha256=sha_file(prior.ROOT / 'complete.json'))
            path = ROOT / 'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Existing source or configuration changed')
            budget(16 << 20)
            atomic_json(path, cfg)
            for name in FILES:
                dest = source / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT / name, dest)
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(command()) + '\n', encoding='utf-8')
            out = ROOT / 'full'
            job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                       experiment_stage='full', selected_optimization=None, output=str(out),
                       config_sha256=sha_file(path))
            attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            publish('running', progress=str(out / 'progress.json'))
            attempt('half6544', out / 'complete.json', None, gpu=True, job=job)
            worker_proof = out / 'complete.json'
            require(read_json(worker_proof)['rows'] == 2 * (80 + DIAGNOSTIC_SIZE),
                    'Incomplete model comparison')
            publish('report')
            files = report(ROOT, cfg)
            checked_outputs(ROOT / 'report', files)
            atomic_json(seal, dict(passed=True, files=files, config_sha256=sha_file(path),
                                   worker_sha256=sha_file(worker_proof),
                                   owner_sha256=sha_file(ROOT / 'owners/half6544.json')))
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
        if args.job is None:
            cli.error('worker requires --job')
        make_worker()(args.job)
    elif args.action == 'run':
        run()
    else:
        for path in (ROOT / 'status.json', ROOT / 'full/progress.json'):
            if path.exists():
                print(path.read_text())
