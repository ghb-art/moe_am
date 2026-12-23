"""Resume the frozen comparison with room for all recorded timelines."""

import argparse
from pathlib import Path
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_13g as trial
from .cache_followup_queue import stage_attempt
from .common import sha_file
from .paper_wildchat_supervisor import budget as project_budget


ENTRY = 'moe_am.deepseek_shifted_13g_resume'
UNIT = 'moe-deepseek-shifted-groups-13g-80-v2'
LIMIT = 96 << 20


def budget(extra=0):
    used = project_budget(extra, root=trial.ROOT, execution=trial.EXECUTION)
    if used['new_bytes'] + extra > LIMIT:
        raise RuntimeError('Full layer and copy timelines exceeded their 96 MiB budget')
    return used


run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=trial.ROOT, EXECUTION=trial.EXECUTION, budget=budget, publish=trial.publish)
run_worker = trial.base.rebind(trial.run_worker, budget=budget)


def worker(job):
    with patch.object(trial.balance, 'measure_demand', trial.measure_demand):
        run_worker(job)


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == trial.ENTRY else arg
            for arg in trial.launch()]


def report(root, config):
    outputs = trial.report(root, config)
    note = root/'recovery'/'attempt1.json'
    path = root/'report'/'summary.md'
    with path.open('a', encoding='utf-8') as stream:
        stream.write('\n受旧实验单次记录额度影响，两组基线保留第一 worker 的完整 80 题，'
                     '新八组在第二 worker 从空缓存开始重新跑完整 80 题。'
                     '三组使用相同模型、时钟探针和请求顺序。\n')
    outputs['report/summary.md'] = sha_file(path)
    outputs[str(note.relative_to(root))] = sha_file(note)
    return outputs


run = trial.base.rebind(trial.run, budget=budget, run_stage=run_stage, launch=launch,
                        SOURCES=(*trial.SOURCES, Path(__file__)), report=report)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run', 'worker'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'run':
        run()
    else:
        worker(args.job)
