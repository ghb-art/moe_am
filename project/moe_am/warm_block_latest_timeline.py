"""Measure the model-stream timeline of the two sealed native-ID variants."""

import argparse
import fcntl
import gzip
import json
from pathlib import Path
import shlex
import shutil

from paper80_v2.resident import _derive

from . import warm_block_gate_bench as previous, warm_block_native_ids as native_ids
from .cache_followup_live import require
from .cache_followup_queue import PROJECT, checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .warm_lookahead import NATIVE


ENTRY = 'moe_am.warm_block_latest_timeline'
UNIT = 'moe-wildchat-6544-current-timeline-v1'
ROOT = previous.ROOT.with_name('deepseek_wildchat_lru24g_6544_current_timeline_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
METHODS = ('lru_ids', 'combined_ids')
prior = previous.prior
publish = _derive(prior.grid.publish, (), ROOT=ROOT)
budget = _derive(prior.grid.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)

CPU_ID_EDGES = ('gate_end', 'transfer_start', 'transfer_end', 'ids_ready',
                'demand_start', 'demand_registered', 'native_ids')
CPU_ID_PHASES = ('before_id_transfer', 'id_transfer_and_wait', 'id_to_list',
                 'demand_key_preparation', 'demand_registration', 'dispatch_after_registration')


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else
            ENTRY if arg == previous.ENTRY else arg for arg in previous.launch_command()]


def config():
    frozen = read_json(previous.ROOT / 'config.json')
    seal = read_json(previous.ROOT / 'complete.json')
    require(frozen == previous.config() and seal['passed'] and seal['full'] and
            seal['config_sha256'] == sha_file(previous.ROOT / 'config.json'),
            'The completed native-ID comparison changed')
    checked_outputs(previous.ROOT / 'report', seal['files'])
    previous.read_phase(frozen, 'full', 'combined_ids')
    names = ('moe_am/warm_block_latest_timeline.py', 'moe_am/warm_block_latest_report.py',
             'moe_am/warm_block_layer_probe.py', 'moe_am/warm_block_layer_report.py')
    sources = {name: sha_file(PROJECT / name) for name in names}
    return dict(frozen, sources={**frozen['sources'], **sources}, new_sources=list(sources),
                previous_config_sha256=sha_file(previous.ROOT / 'config.json'),
                previous_seal_sha256=sha_file(previous.ROOT / 'complete.json'),
                previous_full_sha256=sha_file(previous.ROOT / 'full/complete.json'),
                order=list(METHODS), scope='Matched 80-request native-ID variants, whole-expert copies',
                diagnostic='CUDA model-stream events and CPU timestamps; no CUPTI in full streams')


def reference_rows(cfg):
    checked_outputs(previous.ROOT, {'config.json': cfg['previous_config_sha256'],
                                  'complete.json': cfg['previous_seal_sha256'],
                                  'full/complete.json': cfg['previous_full_sha256']})
    cells = previous.read_phase(read_json(previous.ROOT / 'config.json'), 'full', 'combined_ids')
    return {method: cells[0, method] for method in METHODS}


def schedule(cfg, stage, selected):
    require(stage == 'full' and selected == 'combined_ids' and cfg['order'] == list(METHODS),
            'Wrong native-ID timeline schedule')
    return [(0, method) for method in METHODS]


def validate_request(item, expected):
    fields = (*NATIVE, 'prediction_sha256', 'anchor_metadata_sha256', 'native_id_source')
    require(all(str(item[name]) == expected[name] for name in fields),
            f"Request {item['index']} differs from sealed {item['method']} outputs")


def cpu_splits(probe, stamps, steps):
    require(len(stamps) == steps * 26, 'Incomplete host expert ID boundaries')
    out = []
    for step in range(steps):
        token = []
        for layer in range(1, 27):
            key = step, layer
            edge = probe.layers[key]
            marks = {**stamps[key], 'gate_end': edge['gate_end'][1], 'native_ids': edge['native_ids'][1]}
            boundaries = [marks[name] for name in CPU_ID_EDGES]
            durations = [b - a for a, b in zip(boundaries, boundaries[1:])]
            require(min(durations) >= 0, f'Out-of-order CPU ID boundaries at {key}')
            token.append(durations)
        out.append(token)
    return out


def save_trace(path, item, result):
    from .paper1600_system_worker import _atomic_bytes

    probe = result['_handoff_probe']
    trace = probe.resolve(result, result['shared_copy'])
    require(sum(row[3] for _, _, layers in trace['tokens'] for row in layers) == item['decode_demand_copies'],
            'The model timeline does not reconcile with the demand copy ledger')
    item['shared_moved_before_wait'] = result['shared_copy']['shared_moved_before_wait']
    payload = dict(id=item['id'], index=item['index'], **trace,
                   cpu_id_ns=cpu_splits(probe, result['_id_stamps'], trace['steps']))
    packed = gzip.compress(json.dumps(payload, separators=(',', ':')).encode(), compresslevel=1, mtime=0)
    budget(len(packed) + (1 << 16))
    _atomic_bytes(path, packed)
    return sha_file(path)


def make_worker():
    # The confirmed worker already provides the common model, transport and warm-cache lifecycle.
    # Keep its native dispatch/branch ordering and add only the paired timeline probes.
    def extend(original, edits, **scope):
        revised = []
        for before, after in edits:
            after = after.replace('probe.timeline.capture(ctx, annotate=True)', 'probe.timeline.capture(ctx)')
            if '                profiler = stack.enter_context(torch.profiler.profile' in after:
                after = after.partition('            profiler = None')[0].rstrip()
            if "result['_phase_profiler'] = profiler" in after:
                after = after.replace("        result['_phase_profiler'] = profiler\n", '')
            if 'kernels=kernels.resolve' not in after:
                revised.append((before, after))

        revised.extend((
            ("                audit_hash = stack.enter_context(probe.equivalence(ctx)) if diagnostic else None",
             "                audit_hash = (stack.enter_context(probe.equivalence(ctx))\n"
             "                              if diagnostic is not None and active['short'] else None)"),
            ("        finished = 0\n        for round_no, method in cells:",
             "        frozen = reference_rows(cfg)\n        finished = 0\n        for round_no, method in cells:"),
            ("                if stage == 'screen' and round_no == 0:", "                if round_no == 0:"),
            ("                        checks.append(dict(id=item['id'], anchor_sha256=item['anchor_metadata_sha256'],\n"
             "                                           equivalence=result.get('_equivalence'),\n"
             "                                           layers=probe.resolve(result, result['_handoff_probe'], stamps)))",
             "                        checks.append(dict(id=item['id'], anchor_sha256=item['anchor_metadata_sha256'],\n"
             "                                           equivalence=result.get('_equivalence')))\n"
             "                        name = f'smoke{index}.json.gz'\n"
             "                        files[name] = save_trace(folder / name, item, result)"),
            ("                    atomic_json(folder / 'diagnostic.json', checks)",
             "                    if local:\n"
             "                        expected = read_json(previous.ROOT / 'screen/r0' / method / 'diagnostic.json')\n"
             "                        keys = ('id', 'anchor_sha256', 'equivalence')\n"
             "                        base.require(checks == [{k: r[k] for k in keys} for r in expected],\n"
             "                                     'BF16 states or keys changed in diagnostic smoke')\n"
             "                    atomic_json(folder / 'diagnostic.json', checks)"),
            ("                active.update(short=False, trace=False)",
             "                active.update(short=False, trace=True)\n"
             "                (folder / 'timeline').mkdir(exist_ok=True)"),
            ("                    results.append(item)\n                    del result",
             "                    validate_request(item, frozen[method][index])\n"
             "                    name = f'timeline/{index:03d}.json.gz'\n"
             "                    files[name] = save_trace(folder / name, item, result)\n"
             "                    results.append(item)\n"
             "                    active['diagnostic'] = None\n"
             "                    del result"),
        ))
        return _derive(original, revised, **dict(scope, ROOT=ROOT, EXECUTION=EXECUTION,
                         budget=budget, schedule=schedule, previous=previous, save_trace=save_trace,
                         reference_rows=reference_rows, validate_request=validate_request))

    return _derive(previous.make_worker, (), _derive=extend)()


def run():
    from .paper1600_run_control import require_controller_limits
    from .warm_block_latest_report import report

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg, path = config(), ROOT / 'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Frozen timeline changed')
            if (ROOT / 'complete.json').exists():
                return
            budget(40 << 20)
            if not path.exists():
                for name in cfg['new_sources']:
                    out = ROOT / 'source' / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(PROJECT / name, out)
                atomic_json(path, cfg)
                (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n\n'
                    f'python3 -B -m {ENTRY} status\n', encoding='utf8')
            checked_outputs(ROOT / 'source', {name: cfg['sources'][name] for name in cfg['new_sources']})
            publish('timeline')
            proof = ROOT / 'full/complete.json'
            job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                       experiment_stage='full', selected_optimization='combined_ids',
                       output=str(ROOT / 'full'), config_sha256=sha_file(path))
            result = attempt('current_timeline', proof, None, gpu=True, job=job)
            require(result['rows'] == 2 * len(cfg['full_ids']), 'Incomplete paired timeline')
            publish('report')
            files = report(cfg)
            checked_outputs(ROOT / 'report', files)
            atomic_json(ROOT / 'complete.json', dict(passed=True, rows=result['rows'],
                        config_sha256=sha_file(path), timeline_sha256=sha_file(proof), files=files))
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
        status = read_json(path) if path.exists() else {'phase': 'not_started'}
        path = ROOT / 'full/progress.json'
        if path.is_file():
            status['progress'] = read_json(path)
        print(json.dumps(status, ensure_ascii=False, indent=2))
