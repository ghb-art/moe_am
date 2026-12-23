"""Screen four rank-six thresholds, then compare on disjoint requests."""

import argparse
from collections import Counter
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import shifted_rank6_score_13g_80 as prior
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .paper1600_report import paired_system


ROOT = prior.ROOT.with_name('deepseek_shifted_rank6_threshold_sweep_13g_v2')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.shifted_rank6_threshold_sweep'
UNIT = 'moe-shifted-rank6-threshold-sweep-13g-v2'
BASELINE = prior.pair.BASELINE
FORMAT, METHOD = prior.pair.FORMAT, prior.pair.METHOD
FIXED = 'three_layers'
ORIGINAL = 'score200'
THRESHOLDS = {'score200': 200_000, 'score250': 250_000, 'score300': 300_000, 'score350': 350_000}
SCREEN_ORDER = ('score200', 'score300', 'score250', 'score350')
FIELDS = prior.pair.FIELDS
rebind = prior.rebind
budget = partial(prior.pair.previous.stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(prior.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def previous_config():
    path, receipt_path = prior.ROOT / 'config.json', prior.ROOT / 'complete.json'
    receipt = read_json(receipt_path)
    saved = read_json(path)
    if receipt['passed'] is not True or receipt['config_sha256'] != sha_file(path) or saved != prior.configuration():
        raise ValueError('Expected the sealed 80-request scored run')
    checked_outputs(prior.ROOT, receipt['files'])
    return saved, sha_file(receipt_path)


def configuration():
    prior_cfg, receipt = previous_config()
    fixed = prior_cfg['arms'][FIXED]
    case = fixed['cases'][FORMAT]
    archived = rebind(BASELINE.read_measurement, ROOT=prior.ROOT / FIXED)(FORMAT, fixed)[0]
    if ([r['id'] for r in archived] != case['ids'] or len(archived) != 80
            or Counter(r['category'] for r in archived[:16]) != {r['category']: 2 for r in archived}
            or Counter(r['category'] for r in archived[16:]) != {r['category']: 8 for r in archived}):
        raise ValueError('Expected balanced ordered partitions of the original stream')
    return dict(reference_receipt_sha256=receipt, screen_order=list(SCREEN_ORDER), thresholds_ns=THRESHOLDS,
                ids={'screen': case['ids'][:16], 'holdout': case['ids'][16:]})


def arm_config(phase, arm, cfg):
    original, _ = previous_config()
    source_arm = FIXED if arm == FIXED else 'scored_rank6'
    base = original['arms'][source_arm]
    ids = cfg['ids'][phase]
    case = dict(base['cases'][FORMAT], ids=ids, smoke_ids=ids[:2])
    policy = None if arm == FIXED else dict(base['rank6_score'], threshold_ns=cfg['thresholds_ns'][arm])
    return dict(base, cases={FORMAT: case}, rank6_score=policy,
                sources={**base['sources'], Path(__file__).name: sha_file(Path(__file__))})


def summarize_partition(row, result, method, predictor, index, smoke):
    from .shifted_compact_history import retained_digest

    # Each cohort has its own causal history. Compare those digests between
    # like-ordered arms after measurement rather than to the full 80-row history.
    item = BASELINE.handoff.summarize(row, result, method)
    item['retained_history_sha256'] = retained_digest(predictor.state)
    return item


summarize = rebind(prior.summarize, pair=SimpleNamespace(
    BASELINE=SimpleNamespace(summarize_case=summarize_partition)))


def run_worker(path):
    label = read_json(path)['stage']
    prefix, phase, arm = label.split('-', 2)
    if prefix != 'sweep' or phase not in ('screen', 'holdout') or arm not in (*THRESHOLDS, FIXED):
        raise ValueError('Unexpected rank-six sweep stage')
    rebind(prior.run_worker, ROOT=ROOT / phase, EXECUTION=EXECUTION, STAGES={arm: label},
           budget=budget, summarize=summarize)(path)


def run_arm(phase, arm, cfg, files):
    folder = ROOT / phase / arm
    folder.mkdir(parents=True, exist_ok=True)
    arm_cfg = arm_config(phase, arm, cfg)
    path = folder / 'config.json'
    if path.exists() and read_json(path) != arm_cfg:
        raise ValueError('Sweep arm identity changed')
    if not path.exists():
        atomic_json(path, arm_cfg)
    label = f'sweep-{phase}-{arm}'
    proof = folder / FORMAT / METHOD / 'measurement.json'
    publish('waiting_for_idle_gpu', cohort=phase, arm=arm, requests=len(cfg['ids'][phase]))
    run_stage(label, proof, None, gpu=True, job=dict(stage=label, arm=METHOD, policy='lru',
              round=0, trial=FORMAT, binding=digest(arm_cfg)))
    for record in (path, proof, ROOT / 'owners' / f'{label}.json'):
        files[str(record.relative_to(ROOT))] = sha_file(record)
    return rebind(BASELINE.read_measurement, ROOT=folder)(FORMAT, arm_cfg)


def summarize_runs(results, archived_by_id, control):
    fields = (*FIELDS, 'recall', 'exact')
    means, data = {}, {}
    anchor = results[control]
    for arm, (rows, smoke, _, peak) in results.items():
        for a, b in (*zip(anchor[0], rows, strict=True), *zip(anchor[1], smoke, strict=True)):
            verify_native(a, b)
            for field in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
                if a[field] != b[field]:
                    raise ValueError(f'Forecast or history changed for {a["id"]}: {field}')
        counts = Counter()
        for row in rows:
            verify_native(row, archived_by_id[row['id']])
            row['decode_total_copies'] = row['decode_demand_copies'] + row['decode_prefetch_copies']
            for layer in row['rank6_by_layer'].values():
                counts.update(layer)
        data[arm] = rows
        tokens = sum(row['decode_steps'] for row in rows)
        means[arm] = {field: fmean(row[field] for row in rows if row[field] is not None) for field in fields}
        means[arm].update(decode_tokens=tokens, decode_tokens_per_second=1000 * tokens / sum(r['decode_ms'] for r in rows),
                          rank6_counts=dict(counts), peak_sample_bytes=peak)
    paired = {arm: {f: paired_system(data[control], rows, f, block_size=1) for f in FIELDS}
              for arm, rows in data.items() if arm != control}
    return dict(requests=len(anchor[0]), baseline=control, top6_and_outputs_equal=True, means=means, paired=paired)


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == prior.ENTRY else arg
            for arg in prior.launch()]


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / 'config.json'
        cfg = configuration()
        if path.exists() and read_json(path) != cfg:
            raise ValueError('Threshold sweep configuration changed')
        final = ROOT / 'complete.json'
        if final.exists():
            checked_outputs(ROOT, read_json(final)['files'])
            return
        budget(128 << 20)
        atomic_json(path, cfg)
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        shutil.copyfile(__file__, snapshot / Path(__file__).name)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        source_cfg, _ = previous_config()
        archived = rebind(BASELINE.read_measurement, ROOT=prior.ROOT / FIXED)(
            FORMAT, source_cfg['arms'][FIXED])[0]
        archived_by_id = {row['id']: row for row in archived}
        files = {}
        try:
            screen = {arm: run_arm('screen', arm, cfg, files) for arm in cfg['screen_order']}
            ranking = summarize_runs(screen, archived_by_id, ORIGINAL)
            winner = min(THRESHOLDS, key=lambda name: ranking['means'][name]['decode_ms_per_token'])
            screen_path = ROOT / 'screen.json'
            atomic_json(screen_path, dict(ranking, selected=winner, order=cfg['screen_order']))
            files[screen_path.name] = sha_file(screen_path)
            holdout_order = list(dict.fromkeys((FIXED, winner, ORIGINAL)))
            holdout = {arm: run_arm('holdout', arm, cfg, files) for arm in holdout_order}
            received = summarize_runs(holdout, archived_by_id, FIXED)
            summary = ROOT / 'summary.json'
            atomic_json(summary, dict(selected=winner, thresholds_ns=THRESHOLDS,
                        screen=dict(ranking, order=cfg['screen_order']),
                        holdout=dict(received, order=holdout_order),
                        holdout_selected_minus_original={
                            f: paired_system(holdout[ORIGINAL][0], holdout[winner][0], f, block_size=1)
                            for f in FIELDS}))
            files[summary.name] = sha_file(summary)
            atomic_json(final, dict(passed=True, config_sha256=sha_file(path), files=files))
            publish('complete', selected=winner, requests=received['requests'])
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    else:
        run_worker(args.job)
