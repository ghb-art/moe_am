"""Validate the two paired-residual changes on saved DeepSeek traces."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .history_bank_capacity import TIMING
from .history_bank_grid40 import ROOT as GRID
from .paper_wildchat_supervisor import budget as project_budget

NAME = 'deepseek_paired_residual_validation_v1'
ROOT = GRID.with_name(NAME)
EXECUTION = ROOT.parents[1] / 'execution' / NAME
LABEL = 'wildchat-paired-residual'
ARM = 'c384-f64-lru-s1'
TITLES = {'dual': '双键 40:60，完整补偿', 'residual_key': '单键 z，完整补偿',
          'scaled_increments': '双键 40:60，按相似度缩放'}


def budget(extra=0):
    return project_budget(extra, root=ROOT, execution=EXECUTION)


def publish(phase, **details):
    atomic_json(ROOT/'status.json', dict(phase=phase, time=now(), **details))
    print(phase, details, flush=True)


def configuration():
    from . import history_bank_capacity as capacity
    from .coarse1000_layer1_eval import REVISION
    from .grid40_weight_choice import read_weight
    from .residual_increment_study import ROOT as PRIOR, TEST

    choice_path = GRID/'choice.json'
    choice = read_json(choice_path)
    if (sha_file(choice_path) != read_json(GRID/'complete.json')['choice_sha256']
            or (choice['coarse'], choice['fine'], choice['attention_percent']) != (384, 64, 40)
            or read_weight(GRID)['attention_percent'] != 40):
        raise ValueError('The selected 384+64 bank or 40:60 weight changed')
    orders = capacity.cohorts()
    dev, test = orders['development'], orders['17']
    if len(dev) != 80 or len(test) != 200 or any(
            {r[field] for r in dev} & {r[field] for r in test}
            for field in ('id', 'document_group')):
        raise ValueError('Development and verification streams must be disjoint')
    source = Path(__file__).parent
    bound = [
        Path(__file__), source/'paired_residual_replay.py', source/'coarse1000_layer1_eval.py',
        source/'fine_sim_lru_state.py', source/'fine_replacement_policy.py',
        source/'history_evaluation.py', source/'cache_followup_history.py',
        source/'paper1600_local.py', source/'prefetch_net_match.py',
        source/'wildchat_ready_cpu.cpp', source/'history_bitwidth_kernel.cpp',
        source.parent/'paper80_v2/matcher.py', source.parent/'paper80_v2/resident.py',
        capacity.previous.SELECTION, choice_path, GRID/'weight_choice.json',
        GRID/'development/complete.json', GRID/'17/complete.json',
        PRIOR/'capture.json', TEST, TIMING]
    config = dict(model_revision=REVISION, coarse=384, fine=64, fine_policy='LRU',
                  attention_weight=.4, moe_weight=.6, targets=list(range(2, 27)),
                  first_decode='reported separately, always full correction',
                  calibration=dict(cohort='development', quantile=.25, scales=[1, .5, 0],
                                   objective='request and category equal Recall@6, retain full scale on ties'),
                  confirmation_order=17, bootstrap_seed=17, bootstrap_draws=2000,
                  timing=dict(**read_json(TIMING), endpoint='ranked expert IDs available in CPU replay'),
                  sources={str(p): sha_file(p) for p in bound},
                  development=[{k:r[k] for k in capacity.AUDIT_FIELDS} for r in dev],
                  confirmation=[{k:r[k] for k in capacity.AUDIT_FIELDS} for r in test])
    return config, dev, test


def audit_reference(scope, rows, counts):
    """Require the baseline's Layer 2–26 aggregate to reproduce the sealed grid."""
    import numpy as np
    from .history_bank_capacity import PHASES

    cell = GRID / scope
    complete = read_json(cell/'complete.json')
    file = cell/ARM/'counts.npz'
    reference = complete['arms'][ARM]['counts.npz']
    if sha_file(file) != reference:
        raise ValueError('Archived reference array changed')
    with np.load(file, allow_pickle=False) as archive:
        expected = archive['counts'][:, [PHASES.index('t0'), PHASES.index('main')], 1:, :4]
    if expected.shape != counts[..., :4].shape or not np.array_equal(expected, counts[..., :4]):
        differences = np.argwhere(expected != counts[..., :4])
        raise ValueError(f'Baseline differs from {scope} grid counts at {differences[:5].tolist()}')
    return dict(scope=scope, requests=len(rows), events=int(counts[..., 0].sum()),
                array_sha256=reference, request_layer_counts_exact=True)


def timing(rows, cfg, load, banks, params, scales, guard):
    import numpy as np
    from . import paired_residual_replay as replay

    chosen = set(cfg['timing']['request_ids'])
    subset = [row for row in rows if row['id'] in chosen]
    if len(subset) != 5:
        raise ValueError('The five sealed timing requests are unavailable')
    traces = [load('development', row) for row in subset]
    warm_steps = cfg['timing']['warmup_tokens']
    output, samples = [], {arm: [] for arm in replay.ARMS}
    for round_no in range(cfg['timing']['rounds']):
        predictors = {}
        for arm in replay.ARMS:
            guard()
            warm = replay.predictor_for(arm, banks[arm], params, calibration=scales)
            row = dict(subset[0], n_decode=warm_steps)
            if subset[0]['n_decode'] < warm_steps:
                raise ValueError('Warm-up trace is shorter than expected')
            replay.replay(warm, row, *traces[0])
            del warm
            predictors[arm] = replay.predictor_for(arm, banks[arm], params, calibration=scales)
        for i, (row, trace) in enumerate(zip(subset, traces, strict=True)):
            offset = (round_no + i) % len(replay.ARMS)
            order = replay.ARMS[offset:] + replay.ARMS[:offset]
            for arm in order:
                guard()
                timers = replay.replay(predictors[arm], row, *trace, timing=True)
                output.append(replay.timing_row(arm, row, round_no+1, timers))
                samples[arm].extend(timers['prediction_ns'])
        publish('timing', completed_rounds=round_no+1, total=cfg['timing']['rounds'])
    quantiles = {arm: (np.quantile(values, (.5, .95))/1e3).tolist() for arm, values in samples.items()}
    return output, quantiles


def folded_rates(counts):
    import numpy as np

    events, hits, exact, fallback, fine, scaled, eligible, missing, hit_missing, wrong = counts.T
    numerators = np.stack((hits, exact, fallback, fine, scaled, hit_missing, hit_missing, wrong))
    denominators = np.stack((6*events, events, events, events, events, missing,
                             hit_missing+wrong, eligible))
    return np.divide(numerators, denominators, out=np.full(numerators.shape, np.nan),
                     where=denominators != 0).T


RATES = ('recall_at_6', 'exact_top6', 'fallback_rate', 'fine_rate', 'scaled_rate',
         'logical_missing_recall', 'logical_missing_precision', 'wrong_missing_predictions_per_event')


def stats(rows, counts, timing_rows, quantiles, scales):
    from statistics import fmean
    import numpy as np
    from . import paired_residual_replay as replay

    by_layer, by_request, panels, contrasts = [], [], [], []
    cats = np.asarray([row['category'] for row in rows])

    def coordinates(valid):
        return [np.flatnonzero(valid & (cats == cat)) for cat in sorted(set(cats))
                if np.any(valid & (cats == cat))]

    def mean(values):
        return fmean(values[group].mean() for group in coordinates(np.isfinite(values))) if np.isfinite(values).any() else None

    for s, scope in enumerate(('first_decode', 'main')):
        summed = counts[:, :, s].sum(axis=2)
        values = {arm: folded_rates(summed[:, j]) for j, arm in enumerate(replay.ARMS)}
        for j, arm in enumerate(replay.ARMS):
            total = summed[:, j].sum(axis=0)
            panels.append(dict(scope=scope, arm=arm, **dict(zip(replay.FIELDS, map(int,total), strict=True)),
                          **{name: mean(values[arm][:, k]) for k, name in enumerate(RATES)}))
            for i, row in enumerate(rows):
                by_request.append(dict(scope=scope, arm=arm, request_id=row['id'], category=row['category'],
                    **dict(zip(replay.FIELDS, map(int,summed[i, j]), strict=True)),
                    **{name: float(value) if np.isfinite(value) else None
                       for name, value in zip(RATES, values[arm][i], strict=True)}))
            for li, layer in enumerate(replay.LAYERS):
                data = counts[:, j, s, li]
                rates = folded_rates(data)
                by_layer.append(dict(scope=scope, layer=layer, arm=arm, events=int(data[:,0].sum()),
                     **{name: mean(rates[:, k]) for k,name in enumerate(RATES)}))
        for arm in replay.ARMS[1:]:
            for k, metric in enumerate(RATES):
                delta = values[arm][:, k] - values['dual'][:, k]
                groups = coordinates(np.isfinite(delta))
                if not groups:
                    continue
                rng = np.random.default_rng(17)
                samples = np.mean([delta[rng.choice(group, size=(2000, len(group)), replace=True)].mean(axis=1)
                                   for group in groups], axis=0)
                contrasts.append(dict(scope=scope, arm=arm, metric=metric, delta=mean(delta),
                                      low=float(np.quantile(samples, .025)), high=float(np.quantile(samples, .975)),
                                      paired_requests=sum(map(len, groups))))
    time_summary, timing_pairs = {}, {}
    for arm in replay.ARMS:
        selection = [row for row in timing_rows if row['arm'] == arm]
        ids = sorted({r['request_id'] for r in selection})
        metrics = ('mean_prediction_us', 'token_ms', 'commit_us', 'request_ms')
        timing_pairs[arm] = {k: np.asarray([fmean(r[k] for r in selection if r['request_id'] == rid)
                                            for rid in ids]) for k in metrics}
        time_summary[arm] = {k: float(np.mean(value)) for k,value in timing_pairs[arm].items()}
        time_summary[arm].update(p50_prediction_us=quantiles[arm][0], p95_prediction_us=quantiles[arm][1])
    for arm in replay.ARMS[1:]:
        rng = np.random.default_rng(17)
        sample = rng.integers(0, 5, (2000, 5))
        for key, values in timing_pairs[arm].items():
            delta = values - timing_pairs['dual'][key]
            ci = np.quantile(delta[sample].mean(axis=1), (.025, .975))
            time_summary[arm]['delta_'+key] = [float(delta.mean()), float(ci[0]), float(ci[1])]

    return dict(panels=panels, contrasts=contrasts, timing=time_summary,
                scaled_layers=[int(layer) for layer, rule in scales.items() if rule['scale'] < 1.]), (
                    by_layer, by_request, contrasts, timing_rows)


def render(result):
    panels = {r['arm']:r for r in result['panels'] if r['scope']=='main'}
    table = [
        '# DeepSeek 成对残差预测的两项离线验证',
        '',
        '固定 384 条粗库、64 条细库及 Top-6，使用八类 WildChat 的 80 道开发题和 200 道复核题。'
        '主表覆盖物理第 2–26 层的非首 decode，首步另列。两种改动各自维护实际细库 LRU。'
        '物理第 1 层按原设置只更新细库命中和键。',
        '',
        '| 方法 | Recall@6 | 完整 Top-6 命中率 | 模拟缺失召回率 | 模拟缺失预测精确率 | 单层预测均值 μs | CPU 每 Token ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm, values in panels.items():
        tm = result['timing'][arm]
        table.append(f"| {TITLES[arm]} | {values['recall_at_6']:.4%} | {values['exact_top6']:.4%} | "
                     f"{values['logical_missing_recall']:.4%} | {values['logical_missing_precision']:.4%} | "
                     f"{tm['mean_prediction_us']:.2f} | {tm['token_ms']:.3f} |")
    table.extend(['', '| 方法 | 相对双键 Recall 变化，百分点 | 完整命中变化，百分点 |',
                  '|---|---:|---:|'])
    for arm in tuple(TITLES)[1:]:
        m = {r['metric']:r for r in result['contrasts'] if r['arm']==arm and r['scope']=='main'}
        values = [f"{100*m[k]['delta']:+.3f} [{100*m[k]['low']:+.3f}, {100*m[k]['high']:+.3f}]"
                  for k in ('recall_at_6','exact_top6')]
        table.append(f"| {TITLES[arm]} | {values[0]} | {values[1]} |")
    table.extend([
        '', '置信区间采用类别分层的 2,000 次请求级配对重采样。200 题曾用于细库策略研究，未参与本次缩放校准。',
        '',
        '单键组用真实源残差的目标 Gate 投影计算余弦，仍使用同一获选历史行的 (m,a) 原值。'
        '它在共用的历史结构中保留了两个键数组的布局，物理第 2–26 层只算一个键和一次每库打分。',
        '',
        '缩放组每层用 80 题开发集的有效得分下四分位作阈值，在低分档比较 1、0.5、0 三档共同系数。'
        f"有 {len(result['scaled_layers'])} 层选了小于 1 的系数，复核时使用冻结规则。"
        'BF16 的两次相加顺序与 gamma-only 路由沿用原实现。',
        '',
        '缺失指标来自同一真实路由序列的分层按需 LRU 模拟。只计各层 decode 前缀已经填满该层槽位的事件，指标不需要推测 prefill 初始槽位。'
        '实际 GPU 驻留、复制完成时点及等待耗时需通过后端计时验证。',
        '',
        'CPU 计时固定 5 题，各 3 轮，轮换组别顺序。计时从已知分支在 CPU 可用到排好序的预测 ID 可用，'
        'Token 总耗时还包含真实残差重建和细库提交。保存的 CPU 轨迹已预加载。'
        '这次回放不计 GPU、D2H 或预取调度，完整 decode 耗时尚待验证。',
        '',
        '[逐层指标](by_layer.csv) · [配对区间](contrasts.csv) · [逐题 CPU 计时](timing.csv) · [冻结缩放规则](scales.json)',
        ''])
    return '\n'.join(table)


def worker(lease):
    import numpy as np
    import torch
    from paper80_v2 import matcher
    from . import history_bank_capacity as capacity, paired_residual_replay as replay
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context
    from .history_bank_capacity_report import table
    from .paper1600_sealed_bank import load_banks
    from .residual_increment_replay import request_input
    from .wildchat_ready_cpu import load as scored_load

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError('Expected a CPU-only replay')
    torch.set_num_threads(1)
    cfg, dev, test = configuration()
    if cfg != read_json(ROOT/'config.json'):
        raise ValueError('Worker inputs changed')

    def guard():
        check_lease(lease)

    def load(scope, row):
        trace, supp = request_input(scope, row, embedding, guard)
        replay.audit_trace(row, trace, supp)
        return trace, supp

    started = time.monotonic()
    guard()
    publish('loading_bank')
    with torch.inference_mode(), matcher.installed(), load_banks(guard=guard, budget=budget) as (
            loaded, build, _, _, embedding):
        arrays, coords, audit = loaded['candidate']
        ranked = read_json(capacity.previous.SELECTION)['representatives']
        bank = capacity.prefix(arrays, coords, ranked, 384)
        if any({c['request_id'] for c in bank[1]} & {r['id'] for r in rows}
               or {c['document_group'] for c in bank[1]} & {r['document_group'] for r in rows}
               for rows in (dev, test)):
            raise ValueError('Coarse bank overlaps the evaluation')
        if audit['selection_sha256'] != cfg['sources'][str(capacity.previous.SELECTION)]:
            raise ValueError('Current coarse selection identity differs')
        params = (*context(str(MODEL)), scored_load())
        key_start = time.monotonic()
        single = replay.residual_bank(bank, build['traces'], embedding, params[0], guard)
        key_seconds = time.monotonic() - key_start
        banks = {arm: single if arm == 'residual_key' else bank for arm in replay.ARMS}
        reference = replay.predictor_for('reference', bank, params)
        dev_predictor = replay.predictor_for('dual', bank, params, collect_calibration=True)
        dev_counts, observations = [], []
        compared = 0
        for i, row in enumerate(dev, 1):
            guard()
            trace, supp = load('development', row)
            ids = trace['expert_ids'][:, 1:].tolist()
            result = replay.replay(dev_predictor, row, trace, supp, audit=True)
            current = result['events']
            if i <= 2:
                original = replay.replay(reference, row, trace, supp, audit=True)['events']
                for left, right in zip(current, original, strict=True):
                    keys = ('ids','schedule_ids','prediction_scores','candidate','source','score','publish_seq',
                            'fallback_reason','legal_publish_cutoff')
                    if (any(left[key] != right[key] for key in keys)
                            or not replay.bitwise_equal(left['state'], right['state'])):
                        raise ValueError('Native dual-key event equivalence failed')
                compared += len(original)
            dev_counts.append(replay.score_request(current, ids, replay.decode_lru(ids)))
            observations.append(replay.calibration_observations(current, ids))
            if i % 8 == 0:
                publish('development', completed=i, total=len(dev))
        del reference, dev_predictor
        validate_dev = audit_reference('development', dev, np.stack(dev_counts))
        scales = replay.fit_scales(observations, dev)
        atomic_json(ROOT/'scales.json', dict(development_requests=len(dev), rules=scales))
        scales_sha = sha_file(ROOT/'scales.json')
        del observations

        predictors = {arm: replay.predictor_for(arm, banks[arm], params, calibration=scales) for arm in replay.ARMS}
        counts = []
        for i, row in enumerate(test, 1):
            guard()
            trace, supp = load('confirmation', row)
            ids = trace['expert_ids'][:, 1:].tolist()
            ready = replay.decode_lru(ids)
            out = {arm: replay.replay(predictor, row, trace, supp, audit=True)['events']
                   for arm, predictor in predictors.items()}
            fields = ('candidate','source','score','publish_seq','fallback_reason','legal_publish_cutoff')
            for left, right in zip(out['dual'], out['scaled_increments'], strict=True):
                if any(left[k] != right[k] for k in fields):
                    raise ValueError('Increment scaling changed the selected history')
                if right['scale'] == 1. and (
                        right['ids'] != left['ids'] or not replay.bitwise_equal(right['state'], left['state'])):
                    raise ValueError('Unscaled prediction changed')
            counts.append(np.stack([replay.score_request(out[arm], ids, ready) for arm in replay.ARMS]))
            if i % 10 == 0:
                publish('confirmation', completed=i, total=len(test))
        counts = np.stack(counts)
        validate_test = audit_reference('17', test, counts[:, 0])
        if sha_file(ROOT/'scales.json') != scales_sha:
            raise ValueError('Frozen calibration changed during confirmation')
        del predictors
        with (ROOT/'counts.npz').open('wb') as stream:
            np.savez_compressed(stream, counts=counts, fields=replay.FIELDS, arms=replay.ARMS)

        timing_rows, quantiles = timing(dev, cfg, load, banks, params, scales, guard)
        result, outputs = stats(test, counts, timing_rows, quantiles, scales)
        result.update(model_revision=cfg['model_revision'], confirmations=len(test), development=len(dev),
                      baseline_audit=[validate_dev, validate_test], exact_trace_rebuilt=True,
                      production_event_checks=compared, residual_bank_build_seconds=key_seconds,
                      runtime_seconds=time.monotonic()-started,
                      torch=torch.__version__, numpy=np.__version__, cuda_initialized=torch.cuda.is_initialized())
        if result['cuda_initialized']:
            raise ValueError('Replay initialized CUDA')
        budget(4<<20)
        names = ('by_layer.csv','by_request.csv','contrasts.csv','timing.csv')
        for name, content in zip(names, outputs, strict=True):
            table(ROOT/name, content)
        atomic_json(ROOT/'summary.json', result)
        (ROOT/'summary.md').write_text(render(result), encoding='utf-8')
        guard()
    atomic_json(ROOT/'worker_complete.json', dict(passed=True,
        config_sha256=sha_file(ROOT/'config.json'), files={name:sha_file(ROOT/name) for name in (
            *names, 'scales.json', 'counts.npz', 'summary.json', 'summary.md')}))


def run():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        cfg, _, _ = configuration()
        path = ROOT/'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('Previously frozen replay inputs changed')
        budget(16<<20)
        atomic_json(path, cfg)
        for name in ('paired_residual_validation.py', 'paired_residual_replay.py'):
            target = EXECUTION/'source'/name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(Path(__file__).with_name(name), target)
        try:
            publish('waiting_for_cpu_admission')
            with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget):
                attempt = runtime.run_cpu(lambda lease: [
                    'env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',
                    'python3','-B','-m','moe_am.paired_residual_validation','worker','--lease',lease], label=LABEL)
            stamp = ROOT/'worker_complete.json'
            result = read_json(stamp)
            if (result['passed'] is not True or result['config_sha256'] != sha_file(path)
                    or any(sha_file(ROOT/name) != value for name, value in result['files'].items())):
                raise ValueError('Worker outputs failed readback')
            atomic_json(ROOT/'complete.json', dict(passed=True, worker_sha256=sha_file(stamp), attempt=str(attempt)))
            publish('complete', report=str(ROOT/'summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run','worker','status'))
    parser.add_argument('--lease')
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.lease)
    else:
        status = ROOT/'status.json'
        print(status.read_text() if status.exists() else 'not started')


if __name__ == '__main__':
    main()
