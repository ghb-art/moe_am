"""Independent 13 GB entry for compact fine keys and windowed expert prefetch."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_fine_keys_13g as reference
from . import deepseek_grouped_13g as baseline
from . import grouped_13g_readiness as readiness
from . import grouped_prefetch_window as window
from . import residual_prefetch_fill_policy
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import read_json, sha_file


ROOT = reference.ROOT.with_name('deepseek_grouped_13g_optimizations_v2')
EXECUTION = reference.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_grouped_13g_optimizations'
UNIT = 'moe-deepseek-grouped-13g-optimizations-v2'
SOURCES = (Path(__file__), Path(__file__).with_name('grouped_fine_history.py'), Path(window.__file__),
           Path(readiness.__file__))
METHODS = ('demand', 'ours', 'group_heads', 'window', 'group_heads_window')
ORDERS = (METHODS, METHODS[::-1])
READINESS_METHODS = METHODS[1:]
LABELS = dict(demand='按需 LRU', ours='现有批量建键', group_heads='仅组头建键',
              window='仅窗口预取', group_heads_window='组头建键与窗口预取')
HEAD_KEYS = frozenset(('group_heads', 'group_heads_window'))
WINDOWED = frozenset(('window', 'group_heads_window'))
budget = _derive(
    baseline.accepted.previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(baseline.accepted.previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    cfg = reference.configuration()
    checked_outputs(reference.ROOT, read_json(reference.ROOT/'complete.json')['files'])
    probe_paths = (Path(readiness.probe.__file__), Path(__file__).with_name('top4_readiness_probe.py'))
    return dict(cfg, methods=list(METHODS), orders=[list(order) for order in ORDERS],
                readiness_methods=list(READINESS_METHODS),
                key_layers=[group[0] for group in cfg['groups']],
                window=dict(previous_tokens=window.HISTORY, minimum_ns=window.COPY_WINDOW_NS,
                            warmup_copies=0, deadline='estimated next CPU Gate entry',
                            require_idle_h2d=True),
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in (*SOURCES, *probe_paths)}},
                report_notes=['256 槽分层 LRU、384 条粗库和 LRU64 细库容量沿用原配置。',
                              '组头版只对参与检索的键判有效，保留所有真实分支的有效性检查。',
                              '窗口预取只使用已观察到的 CPU Gate 时序和 H2D 状态。'])


def stream_predictor(banks, method, caps):
    plan = reference.accepted.RequestLayout(caps)
    parent = banks['fixed']
    if method in HEAD_KEYS:
        from .grouped_fine_history import compact_predictor

        return compact_predictor(parent, plan)
    from .residual_group_sweep_ours_runtime import fresh

    predictor = fresh(parent)
    predictor.plan = plan
    return predictor


def measure(method, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke, diagnose=False):
    from .grouped_fine_history import GroupHeadRequest

    pool, capture = buffers
    if not hasattr(pool, 'grouped_history_captures'):
        _, base = reference.keys.reuse.capture_types(capture, predictor.plan)

        class FullCapture(base):
            request_type = reference.keys.FineKeyRequest

        class HeadCapture(base):
            request_type = GroupHeadRequest

        pool.grouped_history_captures = (FullCapture, HeadCapture)

    selected = pool.grouped_history_captures[method in HEAD_KEYS]
    scheduling = (patch.object(residual_prefetch_fill_policy, 'installed', window.installed)
                  if method in WINDOWED else nullcontext())
    if diagnose:
        components = (*components[:-1], readiness.wrap(components[-1], record['id']))
    with patch.object(pool, 'early_history_types', {'reuse': selected}, create=True), scheduling:
        result = reference.accepted.measure(ctx, components, record, metadata, maximum=maximum,
                                            buffers=buffers, predictor=predictor, smoke=smoke, diagnose=False)
    return result


def summarize(row, result, method, predictor):
    item = reference.summarize(row, result, method, predictor)
    if predictor is None:
        return item
    fine = predictor.state.fine
    a, m = fine['keys_a'], fine['keys_m']
    item['fine_key_payload_bytes'] = a.nbytes + (0 if a is m else m.nbytes)
    if method in WINDOWED:
        item['window_last_decision'] = dict(Counter(event['budget_basis'] for event in result['gate_events']))
    if 'readiness' in result:
        item['readiness'] = result['readiness']
    return item


def verify_prediction(item, index, smoke):
    folder = 'smoke' if smoke else 'timing/0'
    expected = read_json(reference.ROOT/folder/'fine_keys'/f'{index:03d}.json')
    baseline.comparison.verify_native(item, expected)
    if (item['forecast_sha256'] != expected['forecast_sha256']
            or (smoke and item['match_sha256'] != expected['match_sha256'])):
        raise ValueError(f"The fixed-stream prediction changed for {item['id']}")


worker = _derive(baseline.worker, (
    ("loader = mixed.make_loader({'fixed': accepted.BankLayout([8]*len(TARGETS))})",
     "loader = trial_loader(accepted.RequestLayout(cfg['prefetch_caps']))"),
    ("            ctx.fate_gate = ScoredFateGate({l: ctx.modules[l][2].gate.weight.detach().to('cpu', torch.float32)\n"
     "                                           for l in range(1, 27)})\n", ''),
    ("                predictor = prepared = None\n"
     "                if method == 'ours':\n"
     "                    predictor = original.fresh(banks['fixed'])\n"
     "                    predictor.plan = accepted.RequestLayout(cfg['prefetch_caps'])\n"
     "                elif method != 'demand':\n"
     "                    prepared = paper_baselines_live.prepare(ctx, method)\n"
     "                    if prepared.targets != TARGETS:\n"
     "                        raise ValueError('The baseline target layers differ from the common grid')",
     "                predictor = None if method == 'demand' else stream_predictor(banks, method, cfg['prefetch_caps'])"),
    ("                    elif method == 'ours':\n"
     '                        result = accepted.measure(ctx, components, records[rid], metadata[rid], maximum=maximum,\n'
     '                                                  buffers=(pool, capture), predictor=predictor, smoke=smoke, diagnose=False)\n'
     '                    else:\n'
     '                        result = measure_baseline(ctx, components, records[rid], metadata[rid], method, prepared,\n'
     '                                                  maximum=maximum)',
     '                    else:\n'
     '                        result = measure(method, ctx, components, records[rid], metadata[rid], maximum=maximum,\n'
     '                                         buffers=(pool, capture), predictor=predictor, smoke=smoke,\n'
     "                                         diagnose=phase.startswith('readiness'))"),
    ("                    if method == 'ours':\n"
     "                        parent = accepted.ROOT/('smoke' if smoke else 'timing80')/'tail5'/f'{i:03d}.json'\n"
     '                        old = read_json(parent)\n'
     '                        comparison.verify_native(item, old)\n'
     "                        if (item['forecast_sha256'] != old['forecast_sha256']\n"
     "                                or item['history_sha256'] != old['history']['fine_sha256']\n"
     "                                or smoke and item['match_sha256'] != old['match_sha256']):\n"
     "                            raise ValueError(f'Accepted forecasts changed under 13 GB for {rid}')",
     '                    if predictor is not None:\n                        verify_prediction(item, i, smoke)'),
    ("            compare('smoke', METHODS, cfg['smoke_ids'], True)\n"
     '            for i, order in enumerate(ORDERS):\n'
     "                compare(f'timing/{i}', order, cfg['ids'])",
     "            compare('smoke', METHODS, cfg['smoke_ids'], True)\n"
     "            counts['readiness_smoke'] = sum(len(stream('readiness_smoke', arm, cfg['smoke_ids'][:1], True))\n"
     '                                            for arm in READINESS_METHODS)\n'
     '            for i, order in enumerate(ORDERS):\n'
     "                compare(f'timing/{i}', order, cfg['ids'])\n"
     "            counts['readiness'] = sum(len(stream('readiness', arm, cfg['ids'])) for arm in READINESS_METHODS)"),
    ("requests=sum(counts.values())-counts['smoke']",
     "requests=sum(count for phase, count in counts.items() if phase.startswith('timing/'))"),
), ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, READINESS_METHODS=READINESS_METHODS,
   budget=budget, trial_loader=reference.trial_loader,
   measure=measure, summarize=summarize, stream_predictor=stream_predictor, verify_prediction=verify_prediction)


timing_report = _derive(baseline.comparison.report, (
    ('Fate、DALI 同用本机缓存和执行引擎，采用 BF16 预测核心适配。', ''),
    ('本方法相对', '现有批量建键相对'),
), LABELS=LABELS, FIELDS=(*baseline.comparison.FIELDS, 'history_cpu_ms', 'fine_key_payload_bytes'))


def report(root, config):
    timing_report(root, config)
    readiness.report(root, config, LABELS)
    return {str(p.relative_to(root)): sha_file(p) for p in (root/'report').iterdir()}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == baseline.ENTRY else arg
            for arg in baseline.launch()]


run = _derive(baseline.control, (
    ("arm='deepseek13g'", "arm='grouped_optimizations_13g'"),
    ("run_stage('deepseek13g'", "run_stage('grouped-optimizations-13g'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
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
