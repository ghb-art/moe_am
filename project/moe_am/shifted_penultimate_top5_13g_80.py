"""Compare all eight penultimate copy caps against the three-layer change."""

import argparse
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
from statistics import fmean

from paper80_v2.resident import _derive

from . import shifted_prefetch_cap_13g_80 as previous
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .paper1600_report import paired_system


BASELINE = previous.baseline
PLAN = BASELINE.handoff.prior.trial.shifted.PLAN
LAYERS = tuple(targets[-2] for _, targets in PLAN.groups)
ARMS = {'eight_layers': LAYERS, 'three_layers': tuple(sorted(previous.LAYERS))}
ROOT = previous.ROOT.with_name('deepseek_shifted_penultimate_top5_13g_80_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.shifted_penultimate_top5_13g_80'
UNIT = 'moe-shifted-penultimate-top5-13g-80-v1'
STAGES = {'eight_layers': 'penultimate-top5-eight', 'three_layers': 'penultimate-top5-three'}
METHOD = previous.METHOD
FORMAT = BASELINE.LEGACY
FIELDS = ('decode_ms_per_token', 'request_ms', 'decode_demand_copies',
          'decode_prefetch_copies', 'decode_total_copies')
budget = partial(previous.stream_budget, root=ROOT, execution=EXECUTION)
rebind = previous.rebind
publish = rebind(previous.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def lower_caps(caps, layers):
    return rebind(previous.lower_caps, LAYERS=layers)(caps)


def configuration():
    source = previous.ROOT / 'config.json'
    receipt_path = previous.ROOT / 'complete.json'
    receipt = read_json(receipt_path)
    frozen = previous.configuration()
    if (receipt['passed'] is not True or receipt['config_sha256'] != sha_file(source)
            or read_json(source) != frozen):
        raise ValueError('The archived three-layer configuration differs from the runtime')
    checked_outputs(previous.ROOT, receipt['files'])
    if (len(LAYERS) != 8 or not set(previous.LAYERS).issubset(LAYERS)
            or lower_caps(PLAN.caps, ARMS['three_layers']) != frozen['shifted_caps']
            or any(PLAN.caps[targets[-1] - 1] != 5 for _, targets in PLAN.groups)):
        raise ValueError('Unexpected shifted group geometry or copy caps')
    return {'order': list(ARMS), 'reference_receipt_sha256': sha_file(receipt_path),
            'arms': {arm: dict(frozen, changed_layers=list(layers),
                               shifted_caps=lower_caps(PLAN.caps, layers),
                               sources={**frozen['sources'], Path(__file__).name: sha_file(Path(__file__))})
                     for arm, layers in ARMS.items()}}


def run_worker(path):
    job = read_json(path)
    arm, = (name for name, stage in STAGES.items() if stage == job['stage'])
    summarize = rebind(previous.summarize_request, LAYERS=LAYERS)
    worker = rebind(previous.run_worker, ROOT=ROOT / arm, EXECUTION=EXECUTION, budget=budget,
                    summarize_request=summarize, lower_caps=partial(lower_caps, layers=ARMS[arm]))
    worker(path)


def report(cfg):
    if sha_file(previous.ROOT / 'complete.json') != cfg['reference_receipt_sha256']:
        raise ValueError('The archived three-layer receipt changed')
    left, right = (rebind(BASELINE.read_measurement, ROOT=ROOT / arm)(FORMAT, cfg['arms'][arm])
                   for arm in ('three_layers', 'eight_layers'))
    archive = rebind(BASELINE.read_measurement, ROOT=previous.ROOT)(
        FORMAT, read_json(previous.ROOT / 'config.json'))
    for a, b, saved in (*zip(left[0], right[0], archive[0], strict=True),
                        *zip(left[1], right[1], archive[1], strict=True)):
        verify_native(a, b)
        verify_native(a, saved)
        for field in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
            if a[field] != b[field] or a[field] != saved[field]:
                raise ValueError(f'Forecast or history changed for {a["id"]}: {field}')
        for row in (a, b):
            row['decode_total_copies'] = row['decode_demand_copies'] + row['decode_prefetch_copies']
    means = {}
    for arm, data in (('three_layers', left), ('eight_layers', right)):
        rows, _, _, peak = data
        means[arm] = {key: fmean(row[key] for row in rows if row[key] is not None)
                      for key in (*FIELDS, 'recall', 'exact')}
        means[arm]['peak_sample_bytes'] = peak
        means[arm]['prefetch_copies_by_penultimate_layer'] = {
            str(layer): fmean(row['target_layer_prefetch_copies'][str(layer)] for row in rows)
            for layer in LAYERS}
    return dict(requests=len(left[0]), order=cfg['order'], top6_and_outputs_equal=True, means=means,
                changed_layers={arm: list(layers) for arm, layers in ARMS.items()},
                newly_capped_layers=sorted(set(LAYERS) - set(previous.LAYERS)),
                paired_eight_minus_three={key: paired_system(left[0], right[0], key, block_size=1)
                                           for key in FIELDS})


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == previous.ENTRY else arg
            for arg in previous.launch()]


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
            files = {}
            for arm in cfg['order']:
                directory, stage = ROOT / arm, STAGES[arm]
                directory.mkdir(exist_ok=True)
                arm_cfg = cfg['arms'][arm]
                atomic_json(directory / 'config.json', arm_cfg)
                proof = directory / FORMAT / METHOD / 'measurement.json'
                publish('waiting_for_idle_gpu', arm=arm, changed_layers=arm_cfg['changed_layers'], requests=80)
                run_stage(stage, proof, None, gpu=True, job=dict(stage=stage, arm=METHOD, policy='lru',
                          round=0, trial=FORMAT, binding=digest(arm_cfg)))
                for record in (proof, directory / 'config.json', ROOT / 'owners' / f'{stage}.json'):
                    files[str(record.relative_to(ROOT))] = sha_file(record)
            summary = ROOT / 'summary.json'
            result = report(cfg)
            atomic_json(summary, result)
            files[summary.name] = sha_file(summary)
            atomic_json(ROOT / 'complete.json', dict(passed=True, config_sha256=sha_file(path), files=files))
            publish('complete', requests=result['requests'])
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
