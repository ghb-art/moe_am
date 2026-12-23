"""Measure a single physical Top-5 change on the frozen 13 GB, 80-request stream."""

import argparse
from collections import Counter
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
from statistics import fmean
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import shifted_compact_13g as baseline
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .paper1600_report import paired_system
from .paper_wildchat_supervisor import budget as stream_budget


LAYERS = (13, 21, 17)
ROOT = baseline.ROOT.with_name('deepseek_shifted_top5_13_21_17_13g_80_v1')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.shifted_prefetch_cap_13g_80'
UNIT = 'moe-shifted-top5-13-21-17-13g-80-v1'
STAGE = 'shifted-top5-13-21-17'
METHOD = baseline.handoff.DEFAULT_PREFETCH
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
publish = baseline.handoff.prior.frozen.rebind(baseline.publish, ROOT=ROOT)
rebind = baseline.handoff.prior.frozen.rebind
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def lower_caps(caps):
    if len(caps) != 26 or any(caps[layer - 1] != 6 for layer in LAYERS):
        raise ValueError('Expected the original Top-6 copy cap on all three target layers')
    reduced = list(caps)
    for layer in LAYERS:
        reduced[layer - 1] = 5
    return reduced


def configuration():
    root = baseline.ROOT
    receipt = read_json(root / 'complete.json')
    cfg = read_json(root / 'config.json')
    if (receipt['passed'] is not True or sha_file(root / 'config.json') != receipt['config_sha256']
            or baseline.selected_format() != baseline.LEGACY):
        raise ValueError('Expected the accepted full-branch baseline')
    checked_outputs(root, receipt['files'])
    checked_outputs(Path(__file__).parent, cfg['sources'])
    trial = baseline.LEGACY
    case = cfg['cases'][trial]
    plan = baseline.handoff.prior.trial.shifted.PLAN
    if tuple(cfg['shifted_caps']) != plan.caps or len(case['ids']) != 80 or case['expert_slots'] != 256:
        raise ValueError('The frozen 80-request layout differs from the runtime')
    return dict(cfg, cases={trial: case}, order=[trial], shifted_caps=lower_caps(plan.caps),
                changed_layers=list(LAYERS), baseline_config_sha256=receipt['config_sha256'],
                baseline_receipt_sha256=sha_file(root / 'complete.json'),
                sources={**cfg['sources'], Path(__file__).name: sha_file(Path(__file__))})


def summarize_request(row, result, method, predictor, index, smoke):
    # The original summarizer verifies every offered prefix and every actual
    # speculative start against PLAN.width, independently of the Top-6 hash.
    item = baseline.summarize_case(row, result, method, predictor, index, smoke)
    copies = Counter(record['layer'] for record in result['transfers']
                     if record['phase'] == 'decode' and record['kind'] == 'prefetch')
    item['target_layer_prefetch_copies'] = {str(layer): copies[layer] for layer in LAYERS}
    return item


def run_worker(path):
    cfg = read_json(ROOT / 'config.json')
    plan = baseline.handoff.prior.trial.shifted.PLAN
    caps = tuple(cfg['shifted_caps'])
    if caps != tuple(lower_caps(plan.caps)):
        raise ValueError('Unexpected prefetch cap override')
    # Keep the same plan object for the prebound predictor, capture and audit.
    worker = rebind(baseline.worker_entry(), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget,
                    summarize_case=summarize_request)
    with patch.dict(plan.__dict__, caps=caps):
        worker(path)


def report(cfg):
    fmt = baseline.LEGACY
    original_cfg = read_json(baseline.ROOT / 'config.json')
    if sha_file(baseline.ROOT / 'complete.json') != cfg['baseline_receipt_sha256']:
        raise ValueError('The stored baseline changed')
    original, original_smoke, _, _ = baseline.read_measurement(fmt, original_cfg)
    measured, smoke, _, peak = rebind(baseline.read_measurement, ROOT=ROOT)(fmt, cfg)
    for left, right in (*zip(original_smoke, smoke, strict=True), *zip(original, measured, strict=True)):
        verify_native(left, right)
        for field in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
            if left[field] != right[field]:
                raise ValueError(f'Forecast or history changed for {right["id"]}: {field}')
    fields = ('decode_ms_per_token', 'request_ms', 'decode_demand_copies', 'decode_prefetch_copies')
    values = {name: {field: fmean(row[field] for row in data if row[field] is not None)
                     for field in fields} for name, data in (('original', original), ('top5', measured))}
    paired = {field: paired_system(original, measured, field, block_size=1) for field in fields}
    summary = dict(requests=len(measured), changed_layers=list(LAYERS), top6_and_outputs_equal=True,
                   peak_sample_bytes=peak, means=values, paired_against_archived_run=paired,
                   prefetch_copies_by_changed_layer={
                       str(layer): fmean(row['target_layer_prefetch_copies'][str(layer)] for row in measured)
                       for layer in LAYERS})
    atomic_json(ROOT / 'summary.json', summary)
    return summary


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == baseline.ENTRY else arg
            for arg in baseline.launch()]


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, path = configuration(), ROOT / 'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('The experiment configuration changed')
        if (ROOT / 'complete.json').is_file():
            checked_outputs(ROOT, read_json(ROOT / 'complete.json')['files'])
            return
        try:
            budget(128 << 20)
            atomic_json(path, cfg)
            snapshot = EXECUTION / 'source'
            snapshot.mkdir(exist_ok=True)
            shutil.copyfile(__file__, snapshot / Path(__file__).name)
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
            fmt = baseline.LEGACY
            proof = ROOT / fmt / METHOD / 'measurement.json'
            publish('waiting_for_idle_gpu', changed_layers=list(LAYERS), requests=80)
            run_stage(STAGE, proof, None, gpu=True, job=dict(stage=STAGE, arm=METHOD, policy='lru',
                       round=0, trial=fmt, binding=digest(cfg)))
            result = report(cfg)
            files = {str(p.relative_to(ROOT)): sha_file(p) for p in (ROOT / 'summary.json', proof)}
            atomic_json(ROOT / 'complete.json', dict(passed=True, config_sha256=sha_file(path), files=files))
            publish('complete', changed_layers=list(LAYERS), requests=result['requests'])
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
