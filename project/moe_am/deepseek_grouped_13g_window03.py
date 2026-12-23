"""Measure the 0.3 ms speculative copy window against the 13 GB controls."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g_optimizations as previous
from .cache_followup_queue import stage_attempt
from .common import sha_file


ROOT = previous.ROOT.with_name('deepseek_grouped_13g_window03_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_grouped_13g_window03'
UNIT = 'moe-deepseek-grouped-13g-window03-v1'
SOURCES = (Path(__file__), *previous.SOURCES)
METHODS = ('demand', 'group_heads', 'group_heads_window')
ORDERS = (METHODS, METHODS[::-1])
READINESS_METHODS = METHODS[1:]
LABELS = dict(demand='按需 LRU', group_heads='八组预取，窗口关闭',
              group_heads_window='八组预取，0.3 ms 窗口')
MINIMUM_NS = 300_000

base = previous.baseline
window = previous.window
budget = base.rebind(previous.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = base.rebind(previous.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)

# These functions have separate global scopes because the frozen runner uses _derive.
copy_window = base.rebind(window.copy_window, COPY_WINDOW_NS=MINIMUM_NS,
                          opportunity=base.rebind(window.opportunity, COPY_WINDOW_NS=MINIMUM_NS))
scan = base.rebind(window.scan, copy_window=copy_window)
run_window = base.rebind(window.run, _process=base.rebind(window.process, scan=scan))
window_denied = base.rebind(window.window_denied, COPY_WINDOW_NS=MINIMUM_NS)
submit_reserved = base.rebind(window.submit_reserved, window_denied=window_denied)


def configuration():
    config = previous.configuration()
    return dict(config, methods=list(METHODS), orders=list(map(list, ORDERS)),
                readiness_methods=list(READINESS_METHODS),
                window=dict(config['window'], minimum_ns=MINIMUM_NS),
                sources={**config['sources'], Path(__file__).name: sha_file(Path(__file__))},
                report_notes=[*config['report_notes'],
                              '0.3 ms 组在扫描和提交时都采用 300,000 ns 下限。'
                              '提交时要求 H2D 空闲，使用最近三个 Token 的 CPU Gate 时序估计。',
                              '两组预取使用相同组头键、专家排序和单在途规则。'
                              '正式计时关闭就绪探针。'])


run_worker = base.rebind(previous.worker, ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS,
                         READINESS_METHODS=READINESS_METHODS, budget=budget)


def worker(job):
    with patch.multiple(window, run=run_window, submit_reserved=submit_reserved):
        run_worker(job)


timing_report = _derive(base.comparison.report, (
    ("        if control != 'ours':", "        if control != 'group_heads_window':"),
    ("averaged['ours', rid][field] - averaged[control, rid][field]",
     "averaged['group_heads_window', rid][field] - averaged[control, rid][field]"),
    ("for rid in ids if averaged['ours', rid][field] is not None and averaged[control, rid][field] is not None",
     "for rid in ids if averaged['group_heads_window', rid][field] is not None and averaged[control, rid][field] is not None"),
    ('ours_minus=effects', 'window03_minus=effects'),
    ('Fate、DALI 同用本机缓存和执行引擎，采用 BF16 预测核心适配。', ''),
    ('本方法相对', '0.3 ms 窗口相对'),
), LABELS=LABELS, FIELDS=(*base.comparison.FIELDS, 'history_cpu_ms', 'fine_key_payload_bytes'))


def report(root, config):
    timing_report(root, config)
    previous.readiness.report(root, config, LABELS)
    return {str(path.relative_to(root)): sha_file(path) for path in (root/'report').iterdir()}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == previous.ENTRY else arg
            for arg in previous.launch()]


run = _derive(base.control, (
    ("arm='deepseek13g'", "arm='grouped_window03_13g'"),
    ("run_stage('deepseek13g'", "run_stage('grouped-window03-13g'"),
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
