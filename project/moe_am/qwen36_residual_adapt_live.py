"""Run the independently selected Qwen residual adaptation on the sealed WildChat stream."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import qwen36_residual_adapt as pilot, qwen36_wildchat_24g as base
from .cache_followup_queue import stage_attempt
from .common import read_json, sha_file
from .deepseek_grouped_13g import rebind


ROOT, EXECUTION, budget = pilot.ROOT, pilot.EXECUTION, pilot.budget
METHOD = 'adapted'
ENTRY = 'moe_am.qwen36_residual_adapt_live'
UNIT = 'moe-qwen36-residual-adapt-24g-v1'
publish = rebind(base.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),
    ('from .paper1600_run_control import MODEL_PATH', 'from .qwen36_spec import MODEL_PATH')),
    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration(method):
    if method != METHOD:
        raise ValueError('Only the selected Qwen adaptation runs here')
    trial = read_json(ROOT/'pilot.json')
    choice = trial['chosen']
    if choice is None or trial['requests'] != list(base.REQUEST_IDS):
        raise ValueError('The independent Qwen pilot has not selected an adaptation')
    cfg = base.configuration('ours')
    previous = base.ROOT/'ours/config.json'
    if (cfg != read_json(previous) or trial['history_manifest_sha256'] != cfg['history_sha256']):
        raise ValueError('The Qwen comparison inputs or runtime differ from the accepted original')
    cfg.update(method=method, design=choice['design'], scale=choice['scale'],
               groups=[list(g) for g in pilot.DESIGNS[choice['design']]],
               prefetch_caps={str(layer): count for layer, count in pilot.native.CAPS.items()},
               pilot_sha256=sha_file(ROOT/'pilot.json'), original_sha256=sha_file(previous))
    cfg['source'].update({str(path): sha_file(path) for path in (Path(__file__), Path(pilot.__file__))})
    return cfg


def build_engine(model, modules, method, attempt, guard, history):
    cfg = read_json(ROOT/method/'config.json')
    adapted = pilot.implementation(cfg['design'], cfg['scale'])
    with patch.multiple(pilot.native, GraphEngine=adapted.Graph, Scorer=adapted.Scorer,
                        build_bank=adapted.build, FineHistory=adapted.History,
                        GROUPS=pilot.DESIGNS[cfg['design']]):
        engine, scorer, bank, setup = base.build_engine(model, modules, 'ours', attempt, guard, history)
    setup['residual_scale'] = cfg['scale']
    return engine, scorer, bank, setup


def launch(method=METHOD, smoke=False):
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == base.ENTRY else arg
            for arg in base.launch(method, smoke)]


worker = rebind(base.worker, ROOT=ROOT, budget=budget, configuration=configuration, build_engine=build_engine)
control = rebind(base.control, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, configuration=configuration,
                 publish=publish, launch=launch, run_stage=run_stage)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'report', 'status'))
    parser.add_argument('--method', choices=(METHOD,), default=METHOD)
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        configuration(METHOD)
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        control(METHOD, False)
        from .qwen36_residual_adapt_report import report
        print(report(), flush=True)
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'report':
        from .qwen36_residual_adapt_report import report
        print(report(), flush=True)
    else:
        for path in (ROOT/'status.json', ROOT/METHOD/'progress.json'):
            if path.is_file():
                print(read_json(path))


if __name__ == '__main__':
    main()
