"""Time mixed layer groups and optional tail copies on the native LRU engine."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import copy
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import residual_mixed_groups as mixed, residual_mixed_tail_schedule as tail
from . import residual_pair68 as prior, residual_prefetch_balance as balance
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, digest, read_json, sha_file
from .residual_anchor_report import paired
from .residual_group_sweep_core import PLANS
from .residual_group_sweep_ours_runtime import LocalRequest, capture_types, summarize as summarize_forecast


ROOT = prior.ROOT.with_name('deepseek_residual_mixed_groups_live_v1')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_mixed_groups_live'
UNIT = 'moe-residual-mixed-groups-live-20261127-v1'
METHODS = ('demand', '6544', 'mix8', 'mix8_extra')
ORDERS = (METHODS, METHODS[::-1])
DIAGNOSTIC = METHODS
SOURCES = (Path(__file__), Path(tail.__file__), Path(mixed.__file__))
LABELS = {'demand': '按需 LRU', '6544': '四层 6544',
          'mix8': '八组固定名额', 'mix8_extra': '八组组尾空档加一'}
budget = _derive(balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(balance.old_publish, (), ROOT=ROOT)
BASE = mixed.Layout((3, 3, 3, 3, 4, 4, 4, 1))


class ExtraLayout(mixed.Layout):
    def width(self, target):
        return super().width(target) + int(target in tail.TAIL_LAYERS)


PLANS_LIVE = {'6544': PLANS['6544'], 'mix8': BASE, 'mix8_extra': ExtraLayout(BASE.lengths)}


def layer_caps(plan):
    return [plan.width(layer) for layer in mixed.LAYERS]


def configuration():
    cfg = prior.configuration()
    seal, result, screened = [read_json(mixed.ROOT/f'{name}.json') for name in ('complete', 'result', 'config')]
    winner = result['quality']['mix8']
    if (not seal['passed'] or not result['passed'] or result['requests'] != 32
            or seal['sha256'] != sha_file(mixed.ROOT/'result.json')
            or result['binding'] != digest(screened) or not usable(Path(seal['attempt']), False)
            or cfg['predictor'] != screened['predictor']
            or screened['source_sha256'] != sha_file(Path(mixed.__file__))
            or tuple(winner['groups']) != BASE.lengths or tuple(winner['extra_layers']) != tail.TAIL_LAYERS
            or sum(layer_caps(BASE)) != winner['base_offers']
            or sum(layer_caps(PLANS_LIVE['mix8_extra'])) != winner['tail_offers']
            or winner['tail_offers'] > screened['offer_limit']):
        raise ValueError('The frozen mixed layout, predictor or opportunity budget differs')
    checked_outputs(mixed.ROOT, result['files'])
    return dict(cfg, order=[list(o) for o in ORDERS], diagnostic=list(DIAGNOSTIC),
        plan={name: layer_caps(plan) for name, plan in PLANS_LIVE.items()},
        groups={name: [list(plan.targets(a)) for a in plan.anchors] for name, plan in PLANS_LIVE.items()},
        anchor_sources={name: [plan.source(a) for a in plan.anchors] for name, plan in PLANS_LIVE.items()},
        selection={'directory': str(mixed.ROOT), 'sha256': seal['sha256'], 'quality': result['quality']},
        extra_policy=dict(layers=list(tail.TAIL_LAYERS), previous_tokens=tail.HISTORY,
            minimum_free_window_ns=tail.COPY_WINDOW_NS, default='skip', anchor='next Gate CPU progress'),
        sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}})


@contextmanager
def load_predictors(config, path, guard, budget, rows, methods):
    loader = mixed.make_loader(PLANS_LIVE)
    with loader(config, path, guard, budget, rows, ('6544', 'mix8'), check_rank=True) as models:
        extra = copy(models['mix8'])
        extra.plan = PLANS_LIVE['mix8_extra']
        prepared = dict(models, mix8_extra=extra)
        if set(prepared) != set(methods):
            raise ValueError('Expected the three frozen prediction layouts')
        yield prepared


class MixedLiveRequest(LocalRequest):
    _commit_delta = mixed.MixedRequest._commit_delta


mixed_capture = _derive(capture_types, (), LocalRequest=MixedLiveRequest)


def delivery_for(method, plan):
    return capture_types(plan) if method == '6544' else mixed_capture(plan)


def scheduling(method):
    return tail.installed() if method == 'mix8_extra' else nullcontext()


runtime = SimpleNamespace(scheduling=scheduling, measure_demand=balance.runtime.measure_demand,
                          measure_forecast=balance.runtime.measure_forecast)


def summarize(row, result, method):
    if method == 'demand':
        return balance.summarize(row, result, 'demand')
    plan = PLANS_LIVE[method]
    out = summarize_forecast(plan, row, result)
    if out['queue']['anchor_queries'] != out['decode_steps']*len(plan.anchors):
        raise ValueError('The live predictor performed the wrong number of searches')
    events = result['gate_events']
    out['forecast_sha256'] = digest([r['ranked_prediction_ids'] for r in events])
    if result['_matches']:
        out['source_match_sha256'] = digest(result['_matches'])
    if method == 'mix8_extra':
        actions, counts = Counter(), Counter()
        for event in events:
            offered = event['prefetch_ids']
            if not offered or event['target'] not in tail.TAIL_LAYERS:
                continue
            expert = offered[-1]
            action = event['actions'].get(expert)
            if action is None or (action == 'started') != (expert in event.get('started_generations', ())):
                raise ValueError('Missing copy accounting for the extra expert')
            native = result['native_actual_ids'][event['step']][event['target']-1]
            actions[action] += 1
            counts.update(offered=1, started=int(action == 'started'),
                          started_and_selected=int(action == 'started' and expert in native))
        out['extra'] = dict(counts, actions=dict(actions))
    return out


def compare(results, phase):
    for method, rows in results.items():
        for row, ref in zip(rows, results['demand'], strict=True):
            balance.validate_pair(row, ref, forecasts=False)
    for a, b in zip(results['mix8'], results['mix8_extra'], strict=True):
        balance.validate_pair(a, b, forecasts=True)
        if phase == 'smoke' and a['source_match_sha256'] != b['source_match_sha256']:
            raise ValueError('The extra expert changed a shared historical selection')


def verify_reference(item, reference, method):
    balance.validate_pair(item, reference, forecasts=method == '6544')


worker = _derive(balance.worker, (
    ('    from .residual_group_sweep_core import load_predictors\n', ''),
    ("cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('6544',)))",
     "cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, METHODS[1:]))"),
    ("        predictor = models['6544']\n", ''),
    ('            buffers, capture = live.capture_types(predictor.plan)\n'
     '            _, reused_capture = runtime.reusing_capture(predictor.plan)\n'
     '            pool = buffers(torch, False)\n'
     '            ctx.prediction_stream = pool.stream',
     '            deliveries = {m: delivery_for(m, p.plan) for m, p in models.items()}\n'
     '            pools = {}'),
    ("                active = live.fresh(predictor) if method != 'demand' else None\n"
     '                delivery = reused_capture if method in REUSES else capture',
     "                if method != 'demand':\n"
     '                    active = live.fresh(models[method])\n'
     '                    buffers, delivery = deliveries[method]\n'
     '                    sources = tuple(active.plan.inputs)\n'
     '                    if sources not in pools:\n'
     '                        pools[sources] = buffers(torch, False)\n'
     '                    pool = pools[sources]\n'
     '                    ctx.prediction_stream = pool.stream'),
    ("                        validate_pair(item, reference[i], forecasts=method != 'demand')",
     '                        verify_reference(item, reference[i], method)'),
    ("                base = results['full']\n"
     '                for method, actual in results.items():\n'
     '                    for row, ref in zip(actual, base, strict=True):\n'
     "                        validate_pair(row, ref, forecasts=method != 'demand')\n"
     "                        if phase == 'smoke' and method != 'demand':\n"
     "                            if row['source_match_sha256'] != ref['source_match_sha256']:\n"
     "                                raise ValueError('Selected source row or score changed in smoke')\n"
     "                if 'prediction_only' in results:\n"
     "                    for pred, lru in zip(results['prediction_only'], results['demand'], strict=True):\n"
     "                        if pred['demand_sequence_sha256'] != lru['demand_sequence_sha256']:\n"
     "                            raise ValueError('Prediction-only changed the physical LRU decode copy sequence')",
     '                compare(results, phase)'),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, DIAGNOSTIC=DIAGNOSTIC,
   runtime=runtime, load_predictors=load_predictors, delivery_for=delivery_for, summarize=summarize,
   compare=compare, verify_reference=verify_reference)


def timing_row(method, round_number, row):
    steps = row['decode_steps']
    fields = balance.TIMES + balance.COUNTS
    queue = row.get('queue', {})
    layers = [layer for layer in row.get('quality', ()) if layer['first'] == 0]
    extra = row.get('extra', {})
    return dict(id=row['id'], method=method, round=round_number, steps=steps,
        **{key: row[key] for key in fields},
        decode_total_copies=row['decode_demand_copies']+row['decode_prefetch_copies'],
        searches_per_token=queue.get('anchor_queries', 0)/steps,
        anchor_ms_per_token=queue.get('anchor_core_ns', 0)/steps/1e6,
        history_commit_ms_per_token=queue.get('history_commit_ns', 0)/steps/1e6,
        recall_at_6=100*fmean(l['hits']/(6*l['events']) for l in layers) if layers else None,
        exact_top6=100*fmean(l['exact']/l['events'] for l in layers) if layers else None,
        candidate_coverage=100*fmean(l['offer_hits']/(6*l['events']) for l in layers) if layers else None,
        extra_offered=extra.get('offered', 0), extra_started=extra.get('started', 0),
        extra_started_and_selected=extra.get('started_and_selected', 0))


def report(cfg):
    proof = read_json(ROOT/'measurement.json')
    if (not proof['passed'] or proof['binding'] != digest(cfg)
            or proof['requests'] != len(METHODS)*len(ORDERS)*cfg['timing_requests']):
        raise ValueError('The paired timing set is incomplete')
    checked_outputs(ROOT, proof['files'])
    rows, by_method, mean = [], {}, {}
    extra_actions = Counter()
    keys = ('id', 'method', 'round')
    for method in METHODS:
        by_method[method] = []
        for i in range(cfg['timing_requests']):
            rounds = []
            for j in range(len(ORDERS)):
                row = read_json(ROOT/f'timing{j}'/method/f'{i:03d}.json')
                extra_actions.update(row.get('extra', {}).get('actions', {}))
                data = timing_row(method, j+1, row)
                rows.append(data)
                rounds.append(data)
            fields = [key for key, value in rounds[0].items() if key not in keys and value is not None]
            by_method[method].append({key: fmean(r[key] for r in rounds) for key in fields})
        mean[method] = {key: fmean(r[key] for r in by_method[method]) for key in fields}
    pairs = (('6544', 'demand'), ('mix8', 'demand'), ('mix8_extra', 'demand'),
             ('mix8', '6544'), ('mix8_extra', '6544'), ('mix8_extra', 'mix8'))
    differences = {f'{a}-{b}': {key: paired([('all', x[key]-y[key]) for x, y in
        zip(by_method[a], by_method[b], strict=True)], stratified=False)
        for key in ('decode_ms_per_token', 'request_ms')} for a, b in pairs}
    diagnosis = {method: balance.diagnosis_summary([read_json(ROOT/'diagnosis'/method/f'{i:03d}.json')
                        for i in range(cfg['diagnostic_requests'])]) for method in DIAGNOSTIC}

    out = ROOT/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing_by_request.csv', rows)
    atomic_json(out/'metrics.json', dict(averages=mean, differences=differences, diagnosis=diagnosis,
        extra_actions=dict(extra_actions), gpu_peak_sample_bytes=proof['peak_sample_bytes'],
        worker_seconds=proof['seconds'], requests=proof['requests']))
    lines = ['# 八组混合长度预测预取计时', '',
        '8 道固定 WildChat 题，每个方案执行两轮，两轮的方法次序相反。每个方法流开始时清空缓存，流内跨请求保持状态。',
        '同一 DeepSeek-V2-Lite、真实模型和 895 槽分层 LRU，24 GB 显存采样目标。各方案逐题核验生成与真实专家路由。',
        '预测使用 384 条粗库、64 条 LRU 细库，检索权重为 attention 40%、MoE 60%。', '',
        '| 方案 | 完整请求 ms | Decode ms/Token | Recall@6 | 真实专家候选覆盖 | 按需／预取复制每题 | 组搜索次数/Token |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        r = mean[method]
        quality = f"{r['recall_at_6']:.2f}% | {r['candidate_coverage']:.2f}%" if method != 'demand' else '— | —'
        lines.append(f"| {LABELS[method]} | {r['request_ms']:.2f} | {r['decode_ms_per_token']:.3f} | {quality} | "
            f"{r['decode_demand_copies']:.1f}／{r['decode_prefetch_copies']:.1f} | {r['searches_per_token']:.0f} |")
    lines += ['', '| 配对差值 | Decode ms/Token [95% 区间] | 完整请求 ms [95% 区间] |', '|---|---:|---:|']
    for a, b in pairs:
        d = differences[f'{a}-{b}']
        t, r = d['decode_ms_per_token'], d['request_ms']
        lines.append(f"| {LABELS[a]} 减 {LABELS[b]} | {t['difference']:+.3f} [{t['low']:+.3f}, {t['high']:+.3f}] | "
                     f"{r['difference']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}] |")
    lines += ['', '| 方案 | 真实专家需求点就绪 | 物理预取完成且仍驻留 | 显式等权重 ms/Token |',
              '|---|---:|---:|---:|']
    for method, r in diagnosis.items():
        lines.append(f"| {LABELS[method]} | {r['native_ready_percent']:.2f}% | "
            f"{r.get('physical_ready', 0)}/{r.get('physical', 0)} | {r['explicit_weight_wait_ms_per_token']:.3f} |")
    lines += ['', '就绪探针另跑两题各八步，正式计时未启用探针。两轮先在题内平均，2,000 次整题配对 bootstrap。',
        '组尾加一仅在普通预取队列无待提交候选、H2D 空闲且估计距下一 Gate 至少 0.90 ms 时提交。'
        '估计使用前三个 Token 的同层间隔最小值。候选集合与实际提交、实际就绪分别计数。',
        f"两轮正式计时额外候选 {sum(extra_actions.values())} 次，其中实际复制 {extra_actions['started']} 次。", '']
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in out.iterdir() if p.is_file()}


control = _derive(balance.previous.control, (
    ("arm='ours_residual_group_sweep'", "arm='residual_mixed_groups_live'"),
    ("attempt('ours_residual_group_sweep',", "attempt('residual_mixed_groups_live',"),
), ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, UNIT=UNIT, SOURCES=SOURCES,
   configuration=configuration, report=report, budget=budget, publish=publish)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
