"""Paired 80-request evaluation of 6788 and ordinary per-expert LRU."""

import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shlex
import shutil

from paper80_v2.resident import _derive

from . import warm_block_latest_timeline as baseline, warm_block_native_ids as native_ids
from . import warm_block_6788_policy as wide, warm_block_wide_route as route
from .cache_followup_live import require
from .cache_followup_queue import PROJECT, checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .warm_lookahead import NATIVE


ENTRY = 'moe_am.warm_block_6788'
UNIT = 'moe-wildchat-6788-v3'
ROOT = baseline.ROOT.with_name('deepseek_wildchat_lru24g_6788_v3')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
CONTRACT_ROOT = ROOT.with_name('deepseek_wildchat_lru24g_6788_v1')
BUILD = EXECUTION.with_name(CONTRACT_ROOT.name) / 'native'
prior = baseline.prior
publish = _derive(prior.grid.publish, (), ROOT=ROOT)
budget = _derive(prior.grid.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
METHODS = ('6788', 'lru')


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == baseline.ENTRY else arg
            for arg in baseline.launch_command()]


def config():
    previous = baseline.config()
    seal = read_json(baseline.ROOT / 'complete.json')
    require(seal['passed'] and seal['rows'] == 160 and read_json(baseline.ROOT / 'config.json') == previous,
            'The sealed comparison with the ordinary LRU path changed')
    checked_outputs(baseline.ROOT / 'report', seal['files'])
    names = ('moe_am/warm_block_6788.py', 'moe_am/warm_block_6788_policy.py',
             'moe_am/warm_block_6788_report.py', 'moe_am/warm_block_wide_route.py',
             'moe_am/warm_block_wide_route.cpp', 'moe_am/wildchat_ready_cpu.py',
             'moe_am/wildchat_ready_cpu.cpp', 'moe_am/warm_lookahead_policy.py',
             'moe_am/warm_block3_probe.py', 'tests/test_warm_block_6788.py')
    sources = {name: sha_file(PROJECT / name) for name in names}
    return dict(previous, sources={**previous['sources'], **sources}, new_sources=list(names),
                original_timeline_sha256=sha_file(baseline.ROOT / 'complete.json'),
                rank_proof_sha256=sha_file(CONTRACT_ROOT / 'ranks_contract.json'),
                order=list(METHODS), caps=list(wide.CAPS), expert_dispatch='per_expert_both_arms',
                scope='Same warm 80-request flow, 895 slots, demand vs 6788, one in-flight prefetch')


def schedule(cfg, stage, _):
    require(stage == 'full' and cfg['order'] == list(METHODS), 'Unexpected paired timing plan')
    return [(0, method) for method in METHODS]


def verify_wide(cfg):
    path = CONTRACT_ROOT / 'ranks_contract.json'
    receipt = read_json(path)
    old = read_json(CONTRACT_ROOT / 'config.json')
    owner = read_json(CONTRACT_ROOT / 'owners/ranks_contract.json')
    policy_path = 'moe_am/warm_block_6788_policy.py'
    old_policy = CONTRACT_ROOT / 'source' / policy_path
    corrected = old_policy.read_text().replace('_derive(handoff_probe.equivalence, (',
                                              '_derive(handoff_probe.equivalence.__wrapped__, (')
    require(receipt['passed'] and not receipt['cuda_initialized'] and receipt['binding'] == digest(old)
            and receipt['build_sha256'] == sha_file(BUILD / 'build.json')
            and owner['sha256'] == cfg['rank_proof_sha256'] == sha_file(path)
            and usable(Path(owner['attempt']), gpu=False)
            and sha_file(old_policy) == old['sources'][policy_path]
            and corrected == (PROJECT / policy_path).read_text()
            and all(value == cfg['sources'].get(name) for name, value in old['sources'].items()
                    if name not in ('moe_am/warm_block_6788.py', policy_path)),
            'Missing fixed-image rank extension proof')


def execute_request(ctx, arm, args, *, maximum, trace, id_state, input_native, deferred, labels,
                    demand, rows_api, submit_scope, local_request):
    from . import warm_block_handoff as handoff

    with ExitStack() as stack:
        stack.enter_context(id_state.install_capture())
        if arm == 'demand':
            result = demand(*args, arm=arm, maximum=maximum, reference=None, audit=False)
            result['_early'] = rows_api.early_fields([], None, None)
            return result

        stack.enter_context(submit_scope(wide))
        previews = stack.enter_context(wide.installed(ctx, deferred))
        stack.enter_context(handoff.attach_grouping(input_native))
        trace_probe = stack.enter_context(wide.capture(ctx)) if trace else None
        semantic = stack.enter_context(wide.equivalence(ctx)) if trace else None
        result = local_request(*args, maximum, deferred.runner)
        result['_early'] = wide.counts(result, labels.tolist(), previews)
        if trace:
            result['_equivalence'] = semantic()
            result['_copy_probe'] = trace_probe.resolve(result)
        return result


def smoke_record(item, result, index, method):
    if method == 'lru':
        return item
    reference = baseline.previous.ROOT / 'screen/r0/combined_ids/diagnostic.json'
    row = read_json(reference)[index]
    require(item['id'] == row['id'] and item['anchor_metadata_sha256'] == row['anchor_sha256']
            and result['_equivalence'] == row['equivalence'],
            'BF16 state, candidate, keys or native six changed in the real smoke')
    return dict(item, equivalence=result['_equivalence'], prefetch_copy_probe=result['_copy_probe'])


def make_worker():
    from . import wildchat_ready_cpu as scored_cpu

    return _derive(prior.worker, (
        ('    verify_contract(cfg)\n', '    verify_contract(cfg)\n    verify_wide(cfg)\n'),
        ('    policy = warm_block_grid_policy.prepare(treatment.CAPS)\n', ''),
        ('    counts = warm_block_grid_policy.counts_for(policy)\n', ''),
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
         "        return execute_request(ctx, arm, args, maximum=maximum, trace=active['trace'],\n"
         "               id_state=active['native_ids'], input_native=native, deferred=deferred,\n"
         "               labels=record['expert_ids'], demand=demand, rows_api=rows_api,\n"
         "               submit_scope=warm_block_grid_live.submit_scope, local_request=base.local_request)"),
        ('        finished = 0\n        for round_no, method in cells:',
         '        frozen = baseline.reference_rows(cfg)\n        finished = 0\n        for round_no, method in cells:'),
        ("                grouped = method in ('grouped', 'combined')", "                grouped = local\n\n"
         "                def request(row, index):\n"
         "                    with native_ids.dispatch(reuse=True) as state:\n"
         "                        active['native_ids'] = state\n"
         "                        return run_one(row, index)"),
        ('                    result = run_one(row, index)', '                    result = request(row, index)'),
        ('                    item.update(method=method, round=round_no + 1)',
         "                    item.update(method=method, round=round_no + 1, native_id_source='cpu_dispatch')\n"
         "                    if phase != 'smoke':\n"
         "                        baseline.validate_request(item, frozen['combined_ids' if local else 'lru_ids'][index])"),
        ('                warm = run_one(seq[0], 0)', '                warm = request(seq[0], 0)'),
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
        ('        artifact = system_runner(system, model_arm)(source, guard)',
         "        wide_native = route.load(BUILD)\n"
         "        stack.enter_context(patch.object(scored_cpu, 'load', lambda: wide_native))\n"
         '        artifact = system_runner(system, model_arm)(source, guard)'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, schedule=schedule, verify_wide=verify_wide,
       baseline=baseline, execute_request=execute_request, smoke_record=smoke_record,
       native_ids=native_ids, scored_cpu=scored_cpu, route=route, BUILD=BUILD)


def run():
    from .paper1600_run_control import require_controller_limits
    from .warm_block_6788_report import report

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if (ROOT / 'complete.json').exists():
                return
            cfg, path = config(), ROOT / 'config.json'
            require(not path.exists() or cfg == read_json(path), 'Frozen 6788 trial changed')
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
            verify_wide(cfg)
            publish('full')
            path_full = ROOT / 'full/complete.json'
            job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                       experiment_stage='full', selected_optimization=None, output=str(path_full.parent),
                       config_sha256=sha_file(path))
            result = attempt('warm_6788', path_full, None, gpu=True, job=job)
            require(result['rows'] == 2 * len(cfg['full_ids']), 'The two formal streams are incomplete')
            publish('report')
            files = report(ROOT, cfg)
            checked_outputs(ROOT / 'report', files)
            atomic_json(ROOT / 'complete.json', dict(passed=True, rows=result['rows'], files=files,
                        config_sha256=sha_file(path), full_sha256=sha_file(path_full),
                        contract_sha256=cfg['rank_proof_sha256']))
            publish('complete', report=str(ROOT / 'report/summary.md'))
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
        status = read_json(path) if path.is_file() else {'phase': 'not_started'}
        progress = ROOT / 'full/progress.json'
        if progress.is_file():
            status['full'] = read_json(progress)
        print(json.dumps(status, ensure_ascii=False, indent=2))
