"""Compare two-layer shared-history 6/8 and 7/7 on the existing engine."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import residual_prefetch_balance as balance
from .cache_followup_live import fingerprint, write_csv
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, check_lease, digest, read_json, sha_file
from .residual_anchor_report import paired
from .residual_group_sweep_core import PLANS, Plan


ROOT = balance.ROOT.with_name('deepseek_residual_pair68_v1')
EXECUTION = balance.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_pair68'
UNIT = 'moe-residual-pair68-20261127-v1'
METHODS = ('demand', '6544', '77', '68')
ORDERS = (METHODS, METHODS[::-1])
DIAGNOSTIC = ('demand', '77', '68')
SOURCES = (Path(__file__),)
TEST_PLAN = Plan((6, 8))
REFERENCE = balance.previous.previous.ROOT
LABELS = {'demand': '按需 LRU', '6544': '四层 6544', '77': '两层 7/7', '68': '两层 6/8'}
budget = _derive(balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(balance.old_publish, (), ROOT=ROOT)


def configuration():
    parent = balance.ROOT
    cfg = read_json(parent/'config.json')
    seal, measurement = (read_json(parent/f'{name}.json') for name in ('complete', 'measurement'))
    owner = read_json(parent/'owners/residual_prefetch_balance.json')
    if (not seal['passed'] or seal['measurement_sha256'] != sha_file(parent/'measurement.json')
            or owner['sha256'] != seal['measurement_sha256'] or not usable(Path(owner['attempt']), True)):
        raise ValueError('The recent self-hosted comparison is incomplete')
    checked_outputs(parent, seal['files'])
    checked_outputs(parent, measurement['files'])
    checked_outputs(Path(__file__).parent, cfg['sources'])
    balance.previous.previous.replay_proof()
    plans = {m: TEST_PLAN if m == '68' else PLANS[m] for m in METHODS[1:]}
    return dict(cfg, order=[list(v) for v in ORDERS], diagnostic=list(DIAGNOSTIC),
                plan={m: list(p.caps) for m, p in plans.items()},
                anchor_sources={m: [p.source(a) for a in p.anchors] for m, p in plans.items()},
                input_experiment=str(parent), input_config_sha256=sha_file(parent/'config.json'),
                input_seal_sha256=sha_file(parent/'complete.json'),
                development_proofs_sha256=sha_file(REFERENCE/'replay/proofs.json'),
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}})


def cpu_replay(lease):
    import torch
    from .coarse1000_layer1_eval_worker import embedding_table
    from .history_bank_capacity import cohorts
    from .paired_residual_replay import audit_trace
    from .paper1600_run_control import MODEL_PATH
    from .residual_anchor_replay import branch_fields
    from .residual_group_sweep_core import Request, load_predictors
    from .residual_group_sweep_replay import summarize
    from .residual_increment_replay import request_input

    def guard():
        check_lease(lease)

    cfg = read_json(ROOT/'config.json')
    if cfg != configuration() or torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Unexpected CPU replay environment')
    torch.set_num_threads(1)
    rows = cohorts()['development']
    reference = read_json(REFERENCE/'replay_config.json')
    if [r['id'] for r in rows] != reference['development_ids'] or cfg['predictor'] != reference['predictor']:
        raise ValueError('Development stream or predictor changed')
    sealed = {r['id']: r for r in read_json(REFERENCE/'replay/proofs.json') if r['method'] == '77'}
    metrics = []
    model = Path(MODEL_PATH)
    with (torch.inference_mode(), patch.dict(PLANS, {'68': TEST_PLAN}),
          embedding_table(model, reference['model_receipt_sha256'], guard=guard) as (embedding, _),
          load_predictors(cfg['predictor'], model, guard, budget, rows, ('68',), check_rank=True) as predictors):
        for i, row in enumerate(rows):
            guard()
            trace, supplement = request_input('development', row, embedding, guard)
            audit_trace(row, trace, supplement)
            req = Request(predictors['68'], row, lambda *_: None, audit=True)
            for t, fields in enumerate(branch_fields(trace, supplement)):
                for source, heads in TEST_PLAN.inputs.items():
                    req.consume(t, heads[0], trace['router_residual'][t, source-1])
                req.consume(t, None, fields)
            req.close()
            expected = sealed[row['id']]
            if (fingerprint(req.matches) != expected['match_sha256']
                    or fingerprint(req.forecasts) != expected['forecast_sha256']):
                raise ValueError('The 6/8 offer changed a historical match, score, or Top-6')
            metrics.extend(summarize(row, req, trace['expert_ids'][:, 1:].tolist()))
            if (i+1) % 10 == 0:
                atomic_json(ROOT/'cpu_progress.json', dict(completed=i+1, total=len(rows)))
                print(f'CPU 6/8 {i+1}/{len(rows)} matched the 7/7 reference', flush=True)
    if torch.cuda.is_initialized():
        raise ValueError('Development replay initialized CUDA')
    guard()
    csv_path = ROOT/'cpu_by_request_layer.csv'
    write_csv(csv_path, metrics)
    atomic_json(ROOT/'cpu_complete.json', dict(passed=True, binding=digest(cfg), requests=len(rows),
                validated_top6=sum(r['events'] for r in metrics), files={csv_path.name: sha_file(csv_path)}))


def verify_cpu(cfg):
    from coarse1000_sampled_v1 import runtime

    proof = ROOT/'cpu_complete.json'
    path = ROOT/'cpu_owner.json'
    if not path.is_file():
        publish('cpu_top6_equivalence')
        with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget):
            attempt = runtime.run_cpu(lambda lease: [
                'env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                'OPENBLAS_NUM_THREADS=1', 'python3', '-B', '-m', ENTRY, 'cpu', '--job', str(lease),
            ], label='residual-pair68-cpu')
        atomic_json(path, dict(attempt=str(attempt), sha256=sha_file(proof)))
    owner, data = read_json(path), read_json(proof)
    if (data['passed'] is not True or data['binding'] != digest(cfg) or data['requests'] != 80
            or owner['sha256'] != sha_file(proof) or not usable(Path(owner['attempt']), False)):
        raise ValueError('The two-layer numeric equivalence check is incomplete')
    checked_outputs(ROOT, data['files'])


def summarize_result(row, result, method):
    if method == 'demand':
        return balance.summarize(row, result, 'demand')
    from .residual_group_sweep_ours_runtime import summarize

    summary = summarize(PLANS[method], row, result)
    summary['forecast_sha256'] = digest([r['ranked_prediction_ids'] for r in result['gate_events']])
    if result['_matches']:
        summary['source_match_sha256'] = digest(result['_matches'])
    transfers = defaultdict(Counter)
    for event in result['gate_events']:
        layer = event['target']
        true = set(result['native_actual_ids'][event['step']][layer-1])
        for rank, expert in enumerate(event['prefetch_ids'], 1):
            started = expert in event.get('started_generations', ())
            transfers[layer, rank].update(offers=1, correct=int(expert in true),
                physical=int(started), copied_and_selected=int(started and expert in true))
    summary['copy_by_layer_rank'] = [dict(layer=l, rank=r, **c) for (l, r), c in sorted(transfers.items())]
    return summary


def check_group(results, phase):
    for method, rows in results.items():
        for r, ref in zip(rows, results['demand'], strict=True):
            balance.validate_pair(r, ref, forecasts=False)
    for a, b in zip(results['68'], results['77'], strict=True):
        balance.validate_pair(a, b, forecasts=True)
        if phase == 'smoke' and a['source_match_sha256'] != b['source_match_sha256']:
            raise ValueError('The wider far layer changed the two-layer historical match')


real_worker = _derive(balance.worker, (
    ("reference = previous.cell(parent, 'timing', '6544')",
     "reference = {m: previous.cell(parent, 'timing', m) for m in ('6544', '77')}"),
    ("cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('6544',)))",
     "cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, METHODS[1:], check_rank=True))"),
    ("        predictor = models['6544']\n", ''),
    ('            buffers, capture = live.capture_types(predictor.plan)\n'
     '            _, reused_capture = runtime.reusing_capture(predictor.plan)\n'
     '            pool = buffers(torch, False)\n'
     '            ctx.prediction_stream = pool.stream',
     '            deliveries = {m: live.capture_types(p.plan) for m, p in models.items()}\n'
     '            pools = {}'),
    ("                active = live.fresh(predictor) if method != 'demand' else None\n"
     '                delivery = reused_capture if method in REUSES else capture',
     "                if method != 'demand':\n"
     '                    active = live.fresh(models[method])\n'
     '                    buffers, delivery = deliveries[method]\n'
     '                    width = len(active.plan.caps)\n'
     '                    if width not in pools:\n'
     '                        pools[width] = buffers(torch, False)\n'
     '                    pool = pools[width]\n'
     '                    ctx.prediction_stream = pool.stream'),
    ("                        validate_pair(item, reference[i], forecasts=method != 'demand')",
     "                        ref = reference['6544' if method in ('demand', '6544') else '77'][i]\n"
     "                        validate_pair(item, ref, forecasts=method != 'demand')"),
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
     '                check_group(results, phase)'),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, DIAGNOSTIC=DIAGNOSTIC,
   summarize=summarize_result, check_group=check_group)


def worker(job):
    with patch.dict(PLANS, {'68': TEST_PLAN}):
        real_worker(job)


def coverage(rows):
    totals = defaultdict(Counter)
    for row in rows:
        if row['phase'] != 'main':
            continue
        layer = int(row['target'])
        for scope in ('all', 'near' if (layer-2) % 2 == 0 else 'far'):
            totals[scope].update({k: int(row[k]) for k in ('events', 'hits', 'exact', 'offer_hits', 'offer_all')})
    return {scope: dict(events=c['events'], recall=100*c['hits']/(6*c['events']),
                        exact=100*c['exact']/c['events'], candidate_coverage=100*c['offer_hits']/(6*c['events']),
                        all_six_offered=100*c['offer_all']/c['events']) for scope, c in totals.items()}


def report(cfg):
    receipt = read_json(ROOT/'measurement.json')
    if receipt['binding'] != digest(cfg) or receipt['requests'] != len(METHODS)*len(ORDERS)*cfg['timing_requests']:
        raise ValueError('Incomplete 6/8 timing grid')
    checked_outputs(ROOT, receipt['files'])
    with (REFERENCE/'replay/request_layer.csv').open(newline='') as f:
        old = defaultdict(list)
        for row in csv.DictReader(f):
            if row['method'] in ('6544', '77'):
                old[row['method']].append(row)
    with (ROOT/'cpu_by_request_layer.csv').open(newline='') as f:
        quality = {m: coverage(rows) for m, rows in (*old.items(), ('68', list(csv.DictReader(f))))}
    fields = (*balance.TIMES, *balance.COUNTS)
    raw, rank_rows, requests = [], [], defaultdict(list)
    for m in METHODS:
        for i in range(cfg['timing_requests']):
            trials = []
            for j in range(len(ORDERS)):
                row = read_json(ROOT/f'timing{j}'/m/f'{i:03d}.json')
                detail = dict(id=row['id'], method=m, round=j+1, **{k: row[k] for k in fields})
                raw.append(detail)
                trials.append(detail)
                rank_rows.extend(dict(id=row['id'], method=m, round=j+1, **c) for c in row.get('copy_by_layer_rank', ()))
            requests[m].append({key: fmean(r[key] for r in trials) for key in fields})
    means = {m: {k: fmean(r[k] for r in values) for k in fields} for m, values in requests.items()}
    deltas = {ref: {field: paired([('knowledge', x[field]-y[field]) for x, y in
               zip(requests['68'], requests[ref], strict=True)], stratified=False)
               for field in ('request_ms', 'decode_ms_per_token')} for ref in METHODS[:-1]}
    diagnosis = {m: balance.diagnosis_summary([read_json(ROOT/'diagnosis'/m/f'{i:03d}.json')
                  for i in range(cfg['diagnostic_requests'])]) for m in DIAGNOSTIC}
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    write_csv(folder/'timing_by_request.csv', raw)
    write_csv(folder/'copy_by_layer_rank.csv', rank_rows)
    atomic_json(folder/'metrics.json', dict(development=quality, timing=means, differences68=deltas,
                diagnosis=diagnosis, peak_sample_bytes=receipt['peak_sample_bytes']))
    lines = ['# 两层共用历史的 6/8 对照', '',
        '同批 8 道 WildChat 题，同一自研引擎与 895 个分层 LRU 槽，24 GB 显存采样目标。四组各两轮，反向轮换。',
        '两层组只检索一次，两层共用命中历史。物理第 26 层是最后一个单层组，6/8 用 Top-6，7/7 用 Top-7。',
        '80 条保存轨迹核对了两层方法的选行、分数和 Top-6。候选覆盖率按原生专家数计算。', '',
        '| 方案 | 80 题 Recall@6 | 80 题候选覆盖 | Decode ms/Token | 请求 ms | 按需／预取复制每题 |',
        '|---|---:|---:|---:|---:|---:|']
    for m, s in means.items():
        q = quality.get(m, {}).get('all')
        acc, offers = (f"{q['recall']:.2f}%", f"{q['candidate_coverage']:.2f}%") if q else ('—', '—')
        lines.append(f"| {LABELS[m]} | {acc} | {offers} | {s['decode_ms_per_token']:.3f} | {s['request_ms']:.2f} | "
                     f"{s['decode_demand_copies']:.1f}／{s['decode_prefetch_copies']:.1f} |")
    lines += ['', '| 两层预取方案 | 近层候选覆盖 | 远层候选覆盖 |', '|---|---:|---:|']
    for m in ('77', '68'):
        lines.append(f"| {LABELS[m]} | {quality[m]['near']['candidate_coverage']:.2f}% | "
                     f"{quality[m]['far']['candidate_coverage']:.2f}% |")
    lines += ['', '| 6/8 减对照 | Decode 差值 [95% 区间] |', '|---|---:|']
    for m, values in deltas.items():
        d = values['decode_ms_per_token']
        lines.append(f"| {LABELS[m]} | {d['difference']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] |")
    lines += ['', '| 方案 | 真专家需求点就绪 | 物理预取完成且仍驻留 | 显式权重等待 ms/Token |',
              '|---|---:|---:|---:|']
    for m, s in diagnosis.items():
        lines.append(f"| {LABELS[m]} | {s['native_ready_percent']:.2f}% | "
                     f"{s.get('physical_ready', 0)}/{s.get('physical', 0)} | {s['explicit_weight_wait_ms_per_token']:.3f} |")
    lines += ['', '就绪诊断另跑两道题各八步。两轮先在题内平均，配对区间使用整题 bootstrap 2,000 次。']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir() if p.is_file()}


control = _derive(balance.previous.control, (
    ("arm='ours_residual_group_sweep'", "arm='residual_pair68'"),
    ("attempt('ours_residual_group_sweep',", "attempt('residual_pair68',"),
    ("            publish('waiting_for_idle_gpu')", "            verify_cpu(cfg)\n            publish('waiting_for_idle_gpu')"),
), ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, UNIT=UNIT, SOURCES=SOURCES,
   configuration=configuration, report=report, budget=budget, publish=publish, verify_cpu=verify_cpu)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run', 'cpu', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'run':
        control()
    elif args.action == 'cpu':
        cpu_replay(args.job)
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'cpu_progress.json', 'progress.json'):
            p = ROOT/name
            if p.is_file():
                print(p.read_text())
