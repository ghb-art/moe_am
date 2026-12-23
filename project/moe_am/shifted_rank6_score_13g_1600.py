"""Compare fixed three-layer caps with the selected rank-six score on 1,600 prompts."""

import argparse
from collections import Counter
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import shifted_rank6_threshold_sweep as sweep
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .paper1600_run_control import require_controller_limits


PRIOR = sweep.prior
HANDOFF = sweep.BASELINE.handoff
FORMAT, METHOD = sweep.FORMAT, sweep.METHOD
FIXED, DYNAMIC = sweep.FIXED, 'scored_rank6'
ROOT = sweep.ROOT.with_name('deepseek_shifted_rank6_score_13g_1600_v2')
EXECUTION = sweep.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.shifted_rank6_score_13g_1600'
UNIT = 'moe-shifted-rank6-score-13g-1600-v2'
BLOCK = HANDOFF.stream.BLOCK_SIZE
TOTAL = 1600
BOUNDARIES = (400, 800, 1200, TOTAL)
PROTOCOL = tuple((end, arm) for i, end in enumerate(BOUNDARIES)
                 for arm in ((DYNAMIC, FIXED) if i % 2 == 0 else (FIXED, DYNAMIC)))
rebind = sweep.rebind
publish = rebind(sweep.publish, ROOT=ROOT)


def budget(additional=0):
    result = HANDOFF.stream_budget(additional, root=ROOT, execution=EXECUTION)
    if result['free_bytes'] - additional < (41 << 29):
        raise RuntimeError('The 20.5 GiB /data reserve would be violated')
    return result


run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def demand_reference(expected_sha=None):
    path = HANDOFF.ROOT / '13g_1600/demand/measurement.json'
    sha = sha_file(path)
    if expected_sha is not None and sha != expected_sha:
        raise ValueError('The archived demand-only reference changed')
    receipt = read_json(path)
    owner = read_json(HANDOFF.ROOT / 'owners' / f'{receipt["stage"]}.json')
    if (receipt['passed'] is not True or receipt['requests'] != TOTAL or owner['sha256'] != sha
            or not usable(Path(owner['attempt']), True)):
        raise ValueError('Expected an accepted 1,600-request demand-only reference')
    return sha


def configuration():
    short, _ = sweep.previous_config()
    receipt_path = sweep.ROOT / 'complete.json'
    receipt = read_json(receipt_path)
    if receipt['passed'] is not True or receipt['config_sha256'] != sha_file(sweep.ROOT / 'config.json'):
        raise ValueError('The threshold sweep is not sealed')
    checked_outputs(sweep.ROOT, receipt['files'])
    selected = read_json(sweep.ROOT / 'summary.json')['selected']
    threshold = sweep.THRESHOLDS[selected]
    if threshold != short['arms'][DYNAMIC]['rank6_score']['threshold_ns']:
        raise ValueError('The selected threshold differs from the calibrated runtime')
    large = HANDOFF.configuration()
    if read_json(HANDOFF.ROOT / 'config.json') != large:
        raise ValueError('The archived 1,600-request configuration changed')
    case = large['cases']['13g_1600']
    if (len(case['ids']) != TOTAL or case['expert_slots'] != 256
            or any(end % BLOCK for end in BOUNDARIES) or BOUNDARIES[-1] != TOTAL):
        raise ValueError('Unexpected full workload, cache geometry or checkpoint schedule')
    sources = {**short['arms'][FIXED]['sources'], **large['sources'],
               Path(sweep.__file__).name: sha_file(Path(sweep.__file__)),
               Path(__file__).name: sha_file(Path(__file__))}
    arms = {arm: dict(short['arms'][arm], cases={FORMAT: case}, sources=sources)
            for arm in (FIXED, DYNAMIC)}
    return dict(arms=arms, schedule=[list(stage) for stage in PROTOCOL], threshold_ns=threshold,
                sweep_receipt_sha256=sha_file(receipt_path), demand_reference_sha256=demand_reference())


def calibration_payload(model):
    if model is None:
        return None
    return [[layer, expert, count, model.expert_hits[layer, expert]]
            for (layer, expert), count in sorted(model.expert_count.items()) if count]


def restore_calibration(model, payload):
    if model is None:
        if payload is not None:
            raise ValueError('Unexpected learned state for fixed prefetch')
        return
    if not isinstance(payload, list):
        raise ValueError('Missing rank-six calibration state')
    counts, hits = Counter(), Counter()
    for layer, expert, count, hit in payload:
        key = layer, expert
        if (layer not in PRIOR.LAYERS or type(expert) is not int or not 0 <= expert < 64
                or key in counts or type(count) is not int or type(hit) is not int or not 0 <= hit <= count
                or count == 0):
            raise ValueError('Invalid rank-six calibration entry')
        counts[key], hits[key] = count, hit
    model.expert_count, model.expert_hits = counts, hits
    model.layer_count, model.layer_hits = Counter(), Counter()
    for layer, expert in counts:
        model.layer_count[layer] += counts[layer, expert]
        model.layer_hits[layer] += hits[layer, expert]


def checkpoints(model):
    def save(folder, *args, **kwargs):
        folder = Path(folder)
        result = HANDOFF.checkpoint.save(folder, *args, **kwargs)
        path = folder / 'checkpoint.json'
        payload = calibration_payload(model)
        atomic_json(path, dict(read_json(path), rank6_calibration=payload))
        return dict(result, rank6_calibration_sha256=digest(payload))

    def restore(folder, *args, **kwargs):
        folder = Path(folder)
        result = HANDOFF.checkpoint.restore(folder, *args, **kwargs)
        restore_calibration(model, read_json(folder / 'checkpoint.json')['rank6_calibration'])
        return result

    return SimpleNamespace(ordinary_restore=HANDOFF.checkpoint.ordinary_restore, save=save, restore=restore)


def bounded_stream(boundary):
    return _derive(HANDOFF.stream.run, (
        ('    rows = _validate_rows(rows)\n', '    rows = _validate_rows(rows)\n'
         '    if len(rows) != 1600 or boundary not in allowed:\n'
         '        raise ValueError("Unexpected full stream or stage boundary")\n'),
        ('    position = sum(len(record[\'request_ids\']) for record in committed)\n',
         '    position = sum(len(record[\'request_ids\']) for record in committed)\n'
         '    if position > boundary:\n'
         '        raise ValueError("A later segment is already committed")\n'),
        ('for start in range(position, len(rows), BLOCK_SIZE):',
         'for start in range(position, boundary, BLOCK_SIZE):'),
        ('completed=len(rows),\n                blocks=', 'completed=boundary,\n                blocks='),
    ), boundary=boundary, allowed=BOUNDARIES)


def proof_name(boundary):
    return 'measurement.json' if boundary == TOTAL else f'measurement_{boundary:04d}.json'


def worker_entry(boundary, model):
    stream = SimpleNamespace(_identity=HANDOFF.stream._identity, _block_path=HANDOFF.stream._block_path,
                             BLOCK_SIZE=BLOCK, run=bounded_stream(boundary))
    return _derive(HANDOFF.worker, (
        ('    input_loader = original_inputs if is_24g else main_inputs', '    input_loader = main_inputs'),
        ('    from .residual_history_early import fine_digest',
         '    from .shifted_compact_history import (fresh_predictor, load_banks, payload_sizes,\n'
         '                                          retained_digest as fine_digest)'),
        ('            banks = stack.enter_context(load(cfg[\'predictor\'], Path(MODEL_PATH), guard, budget,\n'
         "                                             rows, ('shifted',), check_rank=True))",
         '            source = load(cfg[\'predictor\'], Path(MODEL_PATH), guard, budget,\n'
         "                          rows, ('shifted',), check_rank=True)\n"
         '            banks = stack.enter_context(load_banks(source, case_name))'),
        ('                predictor = prior.trial.shifted.predictor_for(banks[\'shifted\'])',
         "                predictor = fresh_predictor(banks['shifted'])"),
        ('            setup_path = folder/',
         "            setup['history_payload'] = payload_sizes(fresh_predictor(banks['shifted']).state)\n"
         '            setup_path = folder/'),
        ('                item = summarize(row, result, method)',
         '                item = summarize_case(row, result, method, predictor, row_index[rid], smoke)'),
        ('progress(dict(completed=len(chosen), total=len(chosen), sealed=len(chosen),',
         'progress(dict(completed=boundary, total=len(chosen), sealed=boundary,'),
        ('for start in range(0, len(chosen), stream.BLOCK_SIZE):',
         'for start in range(0, boundary, stream.BLOCK_SIZE):'),
        ("atomic_json(folder/'measurement.json',", 'atomic_json(folder/measurement_name,'),
        ('requests=len(chosen), peak_sample_bytes=peak', 'requests=boundary, peak_sample_bytes=peak'),
        ('resources_closed=True, completed=len(chosen),', 'resources_closed=True, completed=boundary,'),
    ), METHODS=(METHOD,), stream=stream, checkpoint=checkpoints(model), boundary=boundary,
       measurement_name=proof_name(boundary))


def stage_label(arm, boundary):
    return f'rank6-1600-{arm.replace("_", "-")}-{boundary:04d}'


def run_worker(path):
    job = read_json(path)
    boundary, arm = job['boundary'], job['score_arm']
    if (boundary, arm) not in PROTOCOL or job['stage'] != stage_label(arm, boundary):
        raise ValueError('Unexpected large scored stage')
    model = None

    def make_model(policy, native_ready):
        nonlocal model
        model = PRIOR.RankSix(policy, native_ready)
        return model

    pair = SimpleNamespace(PLAN=PRIOR.pair.PLAN, lower_caps=PRIOR.pair.lower_caps,
                           BASELINE=SimpleNamespace(worker_entry=lambda: worker_entry(boundary, model)))
    rebind(PRIOR.run_worker, ROOT=ROOT, EXECUTION=EXECUTION, STAGES={arm: job['stage']},
           budget=budget, pair=pair, RankSix=make_model, summarize=sweep.summarize)(path)


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == sweep.ENTRY else arg
            for arg in sweep.launch()]


def report(cfg, peaks):
    demand_reference(cfg['demand_reference_sha256'])
    case = cfg['arms'][FIXED]['cases'][FORMAT]
    demand, _ = HANDOFF.compiled_rows('13g_1600', case, 'demand')
    results = {}
    for arm in (FIXED, DYNAMIC):
        rows, smokes, payload, _ = rebind(sweep.BASELINE.read_measurement, ROOT=ROOT / arm)(
            FORMAT, cfg['arms'][arm])
        results[arm] = rows, smokes, payload, peaks[arm]
    def paired_blocks(left, right, field, *, block_size):
        return sweep.paired_system(left, right, field, block_size=40)

    summarize = rebind(sweep.summarize_runs, paired_system=paired_blocks)
    result = summarize(results, {row['id']: row for row in demand}, FIXED)
    return dict(result, threshold_ns=cfg['threshold_ns'], schedule=cfg['schedule'], paired_block_size=40,
                historical_demand_reference_sha256=cfg['demand_reference_sha256'])


def run():
    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, path = configuration(), ROOT / 'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('The 1,600-question scored protocol changed')
        complete = ROOT / 'complete.json'
        if complete.is_file():
            checked_outputs(ROOT, read_json(complete)['files'])
            return
        budget(128 << 20)
        atomic_json(path, cfg)
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        shutil.copyfile(__file__, snapshot / Path(__file__).name)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        files = {}
        for arm, raw in cfg['arms'].items():
            folder = ROOT / arm
            folder.mkdir(exist_ok=True)
            source = folder / 'config.json'
            if source.exists() and read_json(source) != raw:
                raise ValueError('The scored arm configuration changed')
            atomic_json(source, raw)
            files[str(source.relative_to(ROOT))] = sha_file(source)
        peaks = Counter()
        try:
            for boundary, arm in PROTOCOL:
                label = stage_label(arm, boundary)
                proof = ROOT / arm / FORMAT / METHOD / proof_name(boundary)
                publish('waiting_for_idle_gpu', arm=arm, boundary=boundary, requests=TOTAL)
                measured = run_stage(label, proof, None, gpu=True, job=dict(stage=label, arm=METHOD,
                                     policy='lru', round=boundary // 400 - 1, trial=FORMAT, boundary=boundary,
                                     score_arm=arm, binding=digest(cfg['arms'][arm])))
                if measured['requests'] != boundary or measured['stream']['completed'] != boundary:
                    raise ValueError('A scored stage produced the wrong number of samples')
                peaks[arm] = max(peaks[arm], measured['peak_sample_bytes'])
                for record in (proof, ROOT / 'owners' / f'{label}.json'):
                    files[str(record.relative_to(ROOT))] = sha_file(record)
            summary = ROOT / 'summary.json'
            atomic_json(summary, report(cfg, peaks))
            files[summary.name] = sha_file(summary)
            atomic_json(complete, dict(passed=True, config_sha256=sha_file(path), files=files))
            publish('complete', requests=TOTAL)
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run', 'worker'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'run':
        run()
    else:
        run_worker(args.job)
