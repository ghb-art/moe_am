"""Compare early fine-history preparation with end-of-Token preparation."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from paper80_v2.resident import _derive

from . import residual_history_early_runtime as runtime
from . import residual_history_overlap as diagnosis
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .residual_anchor_report import paired


previous = diagnosis.previous
ROOT = diagnosis.ROOT.with_name('deepseek_residual_history_early_v1')
EXECUTION = diagnosis.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_history_early'
UNIT = 'moe-residual-history-early-20261127-v1'
SOURCES = (Path(__file__), Path(runtime.__file__))
METHODS = ('normal', 'early')
ORDERS = (METHODS, METHODS[::-1])
SIX = diagnosis.SIX
CappedLayout = diagnosis.CappedLayout
budget = _derive(previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    folder = diagnosis.ROOT
    cfg = diagnosis.configuration()
    seal, measured = (read_json(folder/f'{name}.json') for name in ('complete', 'measurement'))
    owner = read_json(folder/'owners/residual_history_overlap.json')
    if (not seal['passed'] or not measured['passed'] or measured['binding'] != digest(cfg)
            or not usable(Path(owner['attempt']), True)
            or seal['measurement_sha256'] != owner['sha256']
            or sha_file(folder/'measurement.json') != owner['sha256']):
        raise ValueError('Expected the accepted history-overlap measurement')
    checked_outputs(folder, seal['files'])
    checked_outputs(folder, measured['files'])
    dependencies = (runtime.Request26.finish_token, runtime.DirectRequest.consume,
                    runtime.Capture.__init__, runtime.Request._commit_delta)
    paths = (*SOURCES, *(Path(fn.__code__.co_filename) for fn in dependencies))
    return dict(cfg, methods=list(METHODS), orders=[list(order) for order in ORDERS],
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in paths}},
                overlap_receipt_sha256=owner['sha256'], prepare_at='physical_layer26_attention_output',
                publish_after='complete_forward_cuda_event')


def fine_digest(state):
    from hashlib import sha256
    from .fine_sim_lru_state import payload_sha

    rows = [(int(slot), state.coordinates[slot], int(state._published[slot]), int(state._generation[slot]),
             int(state._prediction_uses[slot]), payload_sha(state._slot_record(slot)),
             sha256(state.fine_delta[:, slot].tobytes()).hexdigest()) for slot in state._lru]
    return digest((state.sequence, state._last_seen, state.counters, rows))


def measure(arm, ctx, components, row, metadata, truth, *, maximum, buffers, predictor, smoke):
    pool, normal = buffers
    if not hasattr(pool, 'early_history_types'):
        pool.early_history_types = dict(zip(METHODS, runtime.capture_types(normal, predictor.plan), strict=True))
    if arm == 'early' and not hasattr(pool, 'history_completion'):
        pool.history_completion = [ctx.torch.cuda.Event(blocking=True) for _ in range(64)]
        for finished in pool.history_completion:
            finished.record(ctx.model_stream)
        ctx.model_stream.synchronize()
    baseline = diagnosis.baseline
    with baseline.scheduling('scan6'):
        result = baseline.diagnosis.prior.measure_forecast(ctx, components, row, metadata, truth,
            maximum=maximum, buffers=(pool, pool.early_history_types[arm]), predictor=predictor,
            smoke=smoke, method='scan6')

    actor = ctx.last_gpu_actor
    steps = result['decode_steps']
    layer2 = [e for e in result['gate_events'] if e['target'] == 2]
    if ([e['step'] for e in layer2] != list(range(steps)) or actor.request.commits != steps
            or actor.request.request.state is not predictor.state):
        raise ValueError('Incomplete layer-2 or fine-history receipt')
    rows = []
    for t, e in enumerate(layer2):
        released, ready, gate = actor.layer2_release_ns[t], e['cpu_ready_ns'], e['native_gate_cpu_ns']
        if not (0 < released <= ready and released <= gate):
            raise ValueError('Invalid layer-2 handoff timeline')
        rows.append(dict(step=t, release_cpu_ns=released, id_ready_cpu_ns=ready, gate_pre_cpu_ns=gate,
                         schedule_size=len(e['ranked_prediction_ids'])))
    early_stats = None
    if arm == 'early':
        staged = actor.request
        done, submitted = staged.prepare_done_ns[:steps], actor.forward_submitted_ns[:steps]
        if (staged.prepared is not None or not all(done) or not all(submitted)
                or any(ns <= start for ns, start in zip(done, actor.layer2_release_ns[:steps], strict=True))):
            raise ValueError('Fine-history preparation and completion must pair once per Token')
        early_stats = dict(prepare_done_before_forward_post=sum(d < c for d, c in zip(done, submitted, strict=True)),
                           commit_only_ns=staged.commit_only_ns, delta_scratch_bytes=staged.delta.nbytes,
                           retained_completion_events=len(pool.history_completion))
    result['_early_history'] = dict(layer2=rows, fine_sha256=fine_digest(predictor.state),
                                    steps_committed=steps, early=early_stats)
    return result


def verify(streams, *, smoke=False):
    previous.verify_streams(streams, smoke=smoke)
    for a, b in zip(streams['normal'], streams['early'], strict=True):
        if a['history']['fine_sha256'] != b['history']['fine_sha256']:
            raise ValueError(f"Fine-history records or LRU order changed for {a['id']}")
    if not smoke:
        diagnosis.verify_reference(streams)


worker = _derive(previous.worker, (
    ("'layer_topk_'+job['attempt_nonce'][:12]", "'history_early_'+job['attempt_nonce'][:12]"),
    ("loader = mixed.make_loader({'fixed': BASE})", "loader = mixed.make_loader({'fixed': CappedLayout([8]*len(LAYERS))})"),
    ("loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',)) as models):",
     "loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',), check_rank=True) as models):"),
    ('''                            result = measure_forecast(ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke else 65, buffers=(pool, capture),
                                predictor=predictor, smoke=smoke, method=arm)''',
     '''                            result = measure(arm, ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke else 65, buffers=(pool, capture),
                                predictor=predictor, smoke=smoke)'''),
    ("                    save(result_path, item)",
     "                    item['history'] = result['_early_history']\n"
     "                    save(result_path, item)"),
    ('''            smoke = {'fixed': stream('smoke', 'fixed', fit_ids[:2], list(BASE.caps), smoke=True),
                     'small': stream('smoke', 'small', fit_ids[:2], [0]+[1]*(len(LAYERS)-1), smoke=True)}
            verify_streams(smoke, smoke=True)
            profile = stream('profile', 'shadow', fit_ids, [6]*len(LAYERS), diagnose=True)
            counts['profile'] = len(profile)
            proposal = calibration.allocations([r['calibration'] for r in profile], BASE.caps)
            save(ROOT/'allocations.json', proposal)
            tuning = {m: stream('tuning', m, fit_ids, proposal['caps'][m]) for m in cfg['tuning_order']}
            verify_streams(tuning)
            verify_streams(dict(shadow=profile, fixed=tuning['fixed']))
            tune_ms = {m: fmean(r['request_ms'] for r in results) for m, results in tuning.items()}
            best = min(TUNING[1:], key=lambda m: tune_ms[m])
            counts['tuning'] = sum(map(len, tuning.values()))
            arms = ('demand', 'fixed', best)
            save(ROOT/'selection.json', dict(method=best, request_ms=tune_ms, criterion='minimum mean complete request',
                 holdout_order=[list(arms[i:]+arms[:i]) for i in range(ROUNDS)]))
            for i in range(ROUNDS):
                order = arms[i:]+arms[:i]
                holdout_arms = {m: stream(f'confirm{i}', m, heldout_ids, proposal['caps'].get(m)) for m in order}
                verify_streams(holdout_arms)
                counts[f'confirm{i}'] = sum(map(len, holdout_arms.values()))''',
     '''            smoke = {m: stream('smoke', m, fit_ids[:2], SIX, smoke=True) for m in METHODS}
            verify(smoke, smoke=True)
            counts['smoke'] = sum(map(len, smoke.values()))
            for i, order in enumerate(ORDERS):
                arms = {m: stream(f'timing{i}', m, heldout_ids, SIX) for m in order}
                verify(arms)
                counts[f'timing{i}'] = sum(map(len, arms.values()))'''),
    ("requests=sum(counts.values())-counts['profile']", "requests=sum(counts[f'timing{i}'] for i in range(len(ORDERS)))"),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, SIX=SIX, CappedLayout=CappedLayout,
   measure=measure, verify=verify)


METRICS = (
    ('release_to_id_ms', '第 2 层预测交接至 ID 到达，ms'),
    ('id_lead_ms', '第 2 层 ID 到真实 Gate 的提前量，ms'),
    ('release_to_gate_ms', '第 2 层预测交接至真实 Gate，ms'),
    ('decode_ms_per_token', '完整 decode，ms/Token'),
    ('request_ms', '完整请求，ms'),
    ('history_cpu_ms', '细库 CPU 处理，ms/Token'),
    ('tail_ms', '请求尾排空，ms'),
    ('decode_demand_copies', '按需物理复制，次/请求'),
    ('decode_prefetch_copies', '预取物理复制，次/请求'),
)


def report(cfg):
    measured = read_json(ROOT/'measurement.json')
    n = len(ORDERS) * len(cfg['heldout_ids'])
    if not measured['passed'] or measured['binding'] != digest(cfg) or measured['requests'] != 2*n:
        raise ValueError('Incomplete paired early-history timing')
    checked_outputs(ROOT, measured['files'])
    timings, events = [], []
    samples, gate = defaultdict(list), defaultdict(list)
    prepared, commit_ns, early_steps = 0, 0, 0
    for j in range(len(ORDERS)):
        for i, rid in enumerate(cfg['heldout_ids']):
            for arm in METHODS:
                raw = read_json(ROOT/f'timing{j}'/arm/f'{i:03d}.json')
                if raw['id'] != rid or raw['decode_steps'] != raw['history']['steps_committed']:
                    raise ValueError('Unexpected fine-history publication count or timing order')
                prefix = dict(id=rid, category=raw['category'], method=arm, round=j+1)
                rows = []
                for e in raw['history']['layer2']:
                    r = dict(prefix, **e, release_to_id_ms=(e['id_ready_cpu_ns']-e['release_cpu_ns'])/1e6,
                             id_lead_ms=(e['gate_pre_cpu_ns']-e['id_ready_cpu_ns'])/1e6,
                             release_to_gate_ms=(e['gate_pre_cpu_ns']-e['release_cpu_ns'])/1e6)
                    rows.append(r)
                    if e['step'] > 0:
                        gate[arm].append(r)
                if len(rows) != raw['decode_steps'] or any(e['schedule_size'] != 6 for e in rows):
                    raise ValueError('The layer-2 CPU-ready series must contain real Top-6 predictions')
                events.extend(rows)
                row = dict(prefix, steps=raw['decode_steps'],
                    history_cpu_ms=raw['queue']['history_commit_ns']/raw['decode_steps']/1e6,
                    **{k: fmean(e[k] for e in rows[1:]) for k, _ in METRICS[:3]},
                    **{k: raw[k] for k, _ in METRICS[3:] if k != 'history_cpu_ms'})
                timings.append(row)
                samples[rid, arm].append(row)
                if arm == 'early':
                    early = raw['history']['early']
                    prepared += early['prepare_done_before_forward_post']
                    commit_ns += early['commit_only_ns']
                    early_steps += raw['decode_steps']
    by_request = {arm: {rid: {k: fmean(r[k] for r in samples[rid, arm]) for k, _ in METRICS}
                        for rid in cfg['heldout_ids']} for arm in METHODS}
    means = {arm: {k: fmean(r[k] for r in by_request[arm].values()) for k, _ in METRICS} for arm in METHODS}
    effects = {k: paired([('all', by_request['early'][rid][k]-by_request['normal'][rid][k])
                          for rid in cfg['heldout_ids']], stratified=False) for k, _ in METRICS}
    counts = {arm: dict(events=len(rows), late=sum(r['id_lead_ms'] < 0 for r in rows)) for arm, rows in gate.items()}
    stats = dict(finished_before_forward_post=prepared, steps=early_steps,
                 commit_only_ms_per_token=commit_ns/early_steps/1e6)
    out = ROOT/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing_by_request.csv', timings)
    write_csv(out/'layer2_by_token.csv', events)
    atomic_json(out/'metrics.json', dict(means=means, early_minus_normal=effects, gate=counts, early=stats,
                peak_gpu_sample_bytes=measured['peak_sample_bytes'], worker_seconds=measured['seconds']))
    lines = ['# 提前准备细库记录的配对实验', '',
             f'WildChat 八类各一题，两轮反向执行，共 {2*n} 次完整请求。层 2 统计排除首个 decode Token。',
             '八组 Top-6，384 条粗库，64 条 LRU 细库，895 个专家槽。CPU 在第 26 层 attention 后准备，当完整 forward 的 CUDA 事件结束才提交。',
             '逐事件预测 Top-6、生成、原生路由及逐请求细库实际值、检索键、Gate 增量和 LRU 顺序一致。', '',
             '| 指标 | 原版 | 提前准备 | 提前准备减原版 [95% 区间] |', '|---|---:|---:|---:|']
    for name, label in METRICS:
        diff = effects[name]
        lines.append(f"| {label} | {means['normal'][name]:.3f} | {means['early'][name]:.3f} | "
                     f"{diff['difference']:+.3f} [{diff['low']:+.3f}, {diff['high']:+.3f}] |")
    lines += ['', f"第 2 层 CPU ID 在真实 Gate 入口后才到达的次数为原版 {counts['normal']['late']}/{counts['normal']['events']}，"
              f"提前准备 {counts['early']['late']}/{counts['early']['events']}。",
              f"{prepared}/{early_steps} 条记录在模型线程发出 forward 结束通知前已准备好。"
              f"完成事件之后的 CPU 入库平均 {stats['commit_only_ms_per_token']:.3f} ms/Token。",
              '预测交接以模型线程开始发布第 2 层合法输入为起点，包含事件提交、输入回传及线程排队。'
              'ID 交付与 Gate 入口均使用已有 CPU 单调时钟。主计时使用每步一次轻量时标，不添加 GPU 计时探针。',
              '先在同一请求内平均两轮，再按请求等权做 2,000 次配对 bootstrap。', '']
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in out.iterdir() if p.is_file()}


control = _derive(previous.control, (("arm='residual_layer_topk'", "arm='residual_history_early'"),
                                     ("run_stage('residual_layer_topk',", "run_stage('residual_history_early',")),
                  ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
                  budget=budget, publish=publish, run_stage=run_stage, report=report, launch=lambda: launch())


def launch():
    return previous.existing.balance.previous.previous.launch(ENTRY, UNIT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        print(configuration())
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
