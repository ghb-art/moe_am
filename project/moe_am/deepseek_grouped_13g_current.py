"""Run the current 13 GB eight-group predictor with no estimated copy window."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import deepseek_grouped_13g_optimizations as previous
from . import prefetch_two_copy
from .cache_followup_queue import stage_attempt
from .common import sha_file


ROOT = previous.ROOT.with_name('deepseek_grouped_13g_no_window_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_grouped_13g_current'
UNIT = 'moe-deepseek-grouped-13g-current-v1'
METHODS = ('demand', 'group_heads')
ORDERS = (METHODS, METHODS[::-1])
READINESS_METHODS = METHODS[1:]
LABELS = dict(demand='按需 LRU', group_heads='八组预取，无窗口')

base = previous.baseline
policy = previous.residual_prefetch_fill_policy
SOURCES = (Path(__file__), Path(policy.__file__), Path(prefetch_two_copy.__file__))
budget = base.rebind(previous.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = base.rebind(previous.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)

scan = _derive(policy.scan, ((
    '                if reserve:\n'
    '                    window = opportunity(arbiter.gate_ns, key[0], key[1], now)\n'
    '                    if window is None:\n'
    '                        break\n'
    "                    row['extra_admission'] = (*window, event_count)\n", ''),))
process = base.rebind(policy.process, scan=scan)
run_scheduler = base.rebind(policy.run, _process=process)


@contextmanager
def installed():
    """Select the ranked scheduler and its existing demand/Gate submission checks."""
    with patch.object(batch, '_run', run_scheduler):
        yield


def measure(method, *args, **kwargs):
    if method not in READINESS_METHODS:
        raise ValueError(f'Unsupported current prediction method: {method}')
    with patch.object(policy, 'installed', installed):
        return previous.measure(method, *args, **kwargs)


def configuration():
    config = previous.configuration()
    return dict(config, methods=list(METHODS), orders=list(map(list, ORDERS)),
                readiness_methods=list(READINESS_METHODS), window=dict(enabled=False),
                sources={**config['sources'], **{p.name: sha_file(p) for p in SOURCES}},
                report_notes=['八组预取使用组头建键、384 条粗库、LRU64 细库和 256 个分层专家槽。',
                              '候选扫描和复制提交均关闭预计时间窗口。',
                              '按真实目标 Gate 截止、按需优先并限制一笔预取在途。'])


worker = base.rebind(previous.worker, ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS,
                     READINESS_METHODS=READINESS_METHODS, budget=budget, measure=measure)

timing_report = _derive(base.comparison.report, (
    ("if control != 'ours':", "if control != 'group_heads':"),
    ("averaged['ours', rid][field] - averaged[control, rid][field]",
     "averaged['group_heads', rid][field] - averaged[control, rid][field]"),
    ("for rid in ids if averaged['ours', rid][field] is not None",
     "for rid in ids if averaged['group_heads', rid][field] is not None"),
    ('Fate、DALI 同用本机缓存和执行引擎，采用 BF16 预测核心适配。', ''),
    ('本方法相对', '无窗口八组预取相对'),
), LABELS=LABELS, FIELDS=(*base.comparison.FIELDS, 'history_cpu_ms', 'fine_key_payload_bytes'))


def report(root, config):
    timing_report(root, config)
    previous.readiness.report(root, config, LABELS)
    return {str(path.relative_to(root)): sha_file(path) for path in (root/'report').iterdir()}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == previous.ENTRY else arg
            for arg in previous.launch()]


run = _derive(base.control, (
    ("arm='deepseek13g'", "arm='grouped_no_window_13g'"),
    ("run_stage('deepseek13g'", "run_stage('grouped-no-window-13g'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
