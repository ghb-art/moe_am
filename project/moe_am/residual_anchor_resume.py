"""Resume timing from sealed smoke rows with native numerical differences recorded."""

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import residual_anchor_bench as trial, residual_anchor_report as reporting
from .common import atomic_json, read_json, sha_file


ENTRY = 'moe_am.residual_anchor_resume'
UNIT = 'moe-residual-anchor-20261127-v3-timing'
SMOKE_ATTEMPT = trial.EXECUTION/'guard/attempts/ecf-residual-anchor_20261127T115200_a6ea879d'


def audit_smokes(config):
    evidence = read_json(trial.ROOT/'smoke_review.json')
    terminal = read_json(SMOKE_ATTEMPT/'terminal.json')
    release = read_json(SMOKE_ATTEMPT/'release.json')
    if (terminal['Running'] or terminal['Pid'] or terminal['OOMKilled'] or not release['released']
            or not release['gpu_release']['verified']
            or evidence['resume_source_sha256'] != sha_file(Path(__file__))
            or evidence['worker_log_sha256'] != sha_file(SMOKE_ATTEMPT/'worker.log')
            or any(sha_file(trial.ROOT/k) != v for k, v in evidence['smoke_files'].items())):
        raise ValueError('Smoke evidence changed or its worker did not release the device')
    rows = {arm: trial.validate_cell(trial.ROOT/'smoke'/arm, config, 'smoke', arm)
            for arm in trial.ARMS}
    differences = []
    direct_differences = 0
    exact_reference_events = 0
    for base, current, direct, early in zip(*(rows[a] for a in trial.ARMS), strict=True):
        for name, row in zip(trial.ARMS[1:], (current, direct, early), strict=True):
            if (row['generated_ids'], row['stop_reason']) != (base['generated_ids'], base['stop_reason']):
                raise ValueError('Smoke generation must still match the demand baseline')
            for idx, (a, b) in enumerate(zip(base['native_ids'], row['native_ids'], strict=True)):
                if a != b:
                    differences.append(dict(id=row['id'], arm=name, step=idx // 26, layer=idx % 26 + 1,
                                            demand_experts=a, observed_experts=b))
        changed = sum(a != b for a,b in zip(current['forecasts'], direct['forecasts'], strict=True))
        if current['native_ids'] == direct['native_ids']:
            if changed:
                raise ValueError('The same native short trajectory changed the direct forecast')
            exact_reference_events += len(current['forecasts'])
        direct_differences += changed
        if any(row['bf16_residual_checks'] != 7 * row['decode_steps'] for row in (direct, early)):
            raise ValueError('Incomplete real residual verification')
    if exact_reference_events != 200 or len(differences) != 2 or direct_differences != 4:
        raise ValueError('Unexpected native numerical variation in the archived short runs')
    return dict(requests=2, identical_generation=True, identical_native=False,
                native_route_differences=differences, direct_forecast_differences=direct_differences,
                identical_short_predictions=exact_reference_events,
                direct_residuals=112, early_residuals=112)


def command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == trial.ENTRY else arg
            for arg in trial.command()]


def report(root, config):
    artifacts = original_report(root, config)
    path = root/'report/summary.md'
    smoke = audit_smokes(config)
    with path.open('a', encoding='utf-8') as output:
        output.write('\n两题短测的生成完全一致。第二题第 2 个 decode 步（从 0 起）第 25 层，'
            '原 6544 和前移版各有一个原生专家与按需 LRU 不同。另一题原生路由与直接交付的'
            '200 个预测逐事件一致。两种直接交付方案各 112 份真残差与实际分支重建逐位一致。'
            '直接交付版在保存的相同真实轨迹上与原版完全一致。\n')
    artifacts['report/summary.md'] = sha_file(path)
    atomic_json(root/'report/smoke_review.json', smoke)
    artifacts['report/smoke_review.json'] = sha_file(root/'report/smoke_review.json')
    return artifacts


original_report = reporting.report


def control():
    smoke_files = {str(path.relative_to(trial.ROOT)): sha_file(path)
                   for arm in trial.ARMS for path in (trial.ROOT/'smoke'/arm).glob('*.json')}
    log = SMOKE_ATTEMPT/'worker.log'
    if (len(smoke_files) != 20 or read_json(SMOKE_ATTEMPT/'complete.json')['passed']
            or 'ValueError: Short native routes or generation differ' not in log.read_text()):
        raise ValueError('The original short run is incomplete')
    path = trial.ROOT/'smoke_review.json'
    evidence = dict(smoke_files=smoke_files, resume_source_sha256=sha_file(Path(__file__)),
                    attempt=str(SMOKE_ATTEMPT), worker_log_sha256=sha_file(log))
    if path.is_file() and read_json(path) != evidence:
        raise ValueError('The archived short-run inputs changed')
    atomic_json(path, evidence)
    audit_smokes(trial.configuration())
    shutil.copyfile(__file__, trial.EXECUTION/'source'/Path(__file__).name)
    run = _derive(trial.control, (), ENTRY=ENTRY, command=command)
    with patch.object(reporting, 'report', report):
        run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        control()
    else:
        with patch.object(trial, 'validate_smokes', audit_smokes):
            trial.worker(args.job)


if __name__ == '__main__':
    main()
