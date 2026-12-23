"""Select per-layer expert prefetch caps for the fixed eight-group predictor."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
from random import Random
import shlex
import shutil
from statistics import fmean
import sys
from time import monotonic

from paper80_v2.resident import _derive

from . import residual_mixed_groups as mixed, residual_layer_topk_profile as calibration
from . import residual_mixed_groups_live as existing
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .paper1600_run_control import ROOT as PAPER_ROOT
from .residual_anchor_report import paired


ROOT = existing.ROOT.with_name('deepseek_residual_layer_topk_v3')
EXECUTION = existing.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_layer_topk'
UNIT = 'moe-residual-layer-topk-20261127-v3'
SOURCES = (Path(__file__), Path(calibration.__file__))
LAYERS = calibration.LAYERS
BASE = existing.BASE
TUNING = ('fixed', 'uniform2', 'layer25', 'layer50', 'layer75')
ROUNDS = 3
FIELDS = ('request_ms', 'decode_ms_per_token', 'prefill_ms', 'tail_ms',
          'decode_demand_copies', 'decode_prefetch_copies', 'total_copies',
          'recall_at_6', 'candidate_coverage')
budget = _derive(existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


class CappedLayout(mixed.Layout):
    def __init__(self, caps):
        super().__init__(BASE.lengths)
        if len(caps) != len(LAYERS) or any(type(k) is not int or not 0 <= k <= 6 for k in caps):
            raise ValueError('Expected one Top-k cap in [0, 6] per target layer')
        object.__setattr__(self, 'caps', tuple(caps))


def configuration():
    from .paper1600_reference import request_folder
    p = existing.ROOT
    old, seal, measure = [read_json(p/f'{name}.json') for name in ('config', 'complete', 'measurement')]
    owner = read_json(p/'owners/residual_mixed_groups_live.json')
    if (not seal['passed'] or not measure['passed'] or measure['binding'] != digest(old)
            or seal['measurement_sha256'] != sha_file(p/'measurement.json')
            or owner['sha256'] != seal['measurement_sha256'] or not usable(Path(owner['attempt']), True)
            or tuple(old['plan']['mix8']) != BASE.caps
            or old['groups']['mix8'] != [list(BASE.targets(a)) for a in BASE.anchors]):
        raise ValueError('The sealed eight-group parent differs')
    fixed = ['timing0/mix8/', 'timing1/mix8/']
    checked_outputs(p, {name: sha for name, sha in measure['files'].items() if any(name.startswith(s) for s in fixed)})
    inputs = PAPER_ROOT/'inputs/repeat80.jsonl'
    rows = [json.loads(line) for line in inputs.read_text().splitlines()]
    if [row['id'] for row in rows] != old['full_ids'] or sha_file(inputs) != old['input_sha256']:
        raise ValueError('The reviewed WildChat input set differs')
    eligible = defaultdict(list)
    reference = PAPER_ROOT/'accuracy/repeat80'
    for i, row in enumerate(rows):
        path = request_folder(reference, row['id'], i, len(rows))/'metadata.json'
        saved = read_json(path)
        if saved['id'] != row['id']:
            raise ValueError('Wrong native reference identity')
        if len(saved['generated_token_ids']) >= 2:
            eligible[row['category']].append(row)
    rng = Random(17)
    samples = [rng.sample(sorted(v, key=lambda row: row['id']), 2) for v in eligible.values()]
    if len(samples) != 8 or len({row['document_group'] for pair in samples for row in pair}) != 16:
        raise ValueError('Expected 16 distinct source groups from all eight categories')
    order = list(TUNING)
    rng.shuffle(order)
    settings = ('engine', 'predictor', 'model_revision', 'input_sha256', 'full_ids', 'expert_slots',
                'expert_quota_bytes', 'expert_slot_counts', 'gpu_sample_bytes', 'allocator_bytes',
                'new_prefetch_copies_inflight')
    dependencies = (Path(mixed.__file__), Path(existing.__file__),
                    Path(existing.balance.runtime.__file__), Path(existing.balance.__file__))
    return dict(**{name: old[name] for name in settings}, groups=old['groups']['mix8'],
        fixed_caps=list(BASE.caps), fit_ids=[pair[0]['id'] for pair in samples],
        heldout_ids=[pair[1]['id'] for pair in samples], tuning_order=order, confirm_rounds=ROUNDS,
        native_reference_sha256=sha_file(reference/'complete.json'), parent_sha256=sha_file(p/'measurement.json'),
        sources={path.name: sha_file(path) for path in (*SOURCES, *dependencies)})


def summarize(row, result, plan):
    if plan is None:
        out = existing.balance.summarize(row, result, 'demand')
        out['recall_at_6'] = out['candidate_coverage'] = None
    else:
        from .residual_group_sweep_ours_runtime import summarize as forecast_summary
        out = forecast_summary(plan, row, result)
        if out['queue']['anchor_queries'] != out['decode_steps']*len(BASE.anchors):
            raise ValueError('The eight-group search count changed')
        main = [r for r in out.pop('quality') if not r['first']]
        out['recall_at_6'] = 100*fmean(r['hits']/(6*r['events']) for r in main) if main else None
        out['candidate_coverage'] = 100*fmean(r['offer_hits']/(6*r['events']) for r in main) if main else None
        out['forecast_sha256'] = digest([r['ranked_prediction_ids'] for r in result['gate_events']])
        if result['_matches']:
            out['match_sha256'] = digest(result['_matches'])
    copy_stats = defaultdict(Counter)
    for rec in result['transfers']:
        if rec['phase'] == 'decode':
            copy_stats[rec['layer']][rec['kind']] += 1
    out['layer_copies'] = [dict(layer=layer, demand=copy_stats[layer]['demand'],
                               prefetch=copy_stats[layer]['prefetch']) for layer in range(1, 27)]
    out['total_copies'] = out['decode_demand_copies']+out['decode_prefetch_copies']
    return out


def verify_streams(streams, *, smoke=False):
    expected = next(iter(streams.values()))
    with_forecasts = next(rows for rows in streams.values() if 'forecast_sha256' in rows[0])
    for arm, rows in streams.items():
        for row, ref, forecast in zip(rows, expected, with_forecasts, strict=True):
            existing.balance.validate_pair(row, ref, forecasts=False)
            if arm != 'demand':
                existing.balance.validate_pair(row, forecast, forecasts=True)
                if smoke and row['match_sha256'] != forecast['match_sha256']:
                    raise ValueError('The Top-k cap changed selected history or score')


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    from . import cache_transfer_probe as probe, paper1600_model, paper1600_system_worker as system
    from . import prefetch_native_h2d, prefetch_p75_cache, residual_group_sweep_ours_runtime as live
    from .residual_prefetch_balance_runtime import measure_demand, measure_forecast
    from .cache_ablation_gpu import _apply_precision
    from .cache_followup_live import original_inputs
    from .collector import json_native_info
    from .cpu_shared_completion import installed as shared
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_cleanup import close_resources
    from .paper1600_run_control import MODEL_PATH
    from .shared_during_copy import cache_binding, SharedDuringCopies
    from .wildchat_oneahead_metadata import canonicalize_setup_keys

    cfg, job = read_json(ROOT/'config.json'), read_json(path)
    if job['binding'] != digest(cfg) or torch.__version__ != '2.11.0+cu130':
        raise ValueError('The worker configuration or software differs')
    checked_outputs(Path(__file__).parent, cfg['sources'])
    lease = job['lease_path']

    def guard():
        check_lease(lease)

    guard()
    torch.set_num_threads(1)
    _apply_precision(torch)
    started = monotonic()
    model_job, (rows, metadata, refroot, _) = original_inputs('local', 'layer_topk_'+job['attempt_nonce'][:12], lease)
    if [row['id'] for row in rows] != cfg['full_ids'] or sha_file(refroot/'complete.json') != cfg['native_reference_sha256']:
        raise ValueError('Request stream or generation labels differ')
    all_rows = {row['id']: row for row in rows}
    fit_ids, heldout_ids = cfg['fit_ids'], cfg['heldout_ids']
    records = {rid: system._reference_for(all_rows[rid], metadata[rid], refroot, 'demand', torch)[0]
               for rid in (*fit_ids, *heldout_ids)}
    files, counts = {}, {}

    def save(target, value, space=128 << 10):
        budget(space)
        atomic_json(target, value)
        files[str(target.relative_to(ROOT))] = sha_file(target)

    loader = mixed.make_loader({'fixed': BASE})
    with (prefetch_p75_cache.memory_target(), live.layout_scope(), cache_binding(),
          loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',)) as models):
        base = models['fixed']
        sampler = SampledMemoryGuard(probe.nvml_snapshot, probe.enforce_device_limit, lease,
            interval=.5, stale_after=3., fault_path=ROOT/'memory_fault.json').start()
        ctx = None
        try:
            with execution('l1', torch), shared():
                ctx, layout, plan, cap, move, _, _, setup = paper1600_model.build(
                    model_job, sampler, arm='demand', records=records,
                    metadata={rid: metadata[rid] for rid in records})
            if (plan.cache_payload_bytes != cfg['expert_quota_bytes'] or cap.total_process_target_bytes != cfg['gpu_sample_bytes']
                    or cap.allocator_limit_bytes != cfg['allocator_bytes']
                    or ctx.expert_slot_engine.slot_count != cfg['expert_slots']
                    or setup['allocation']['resident_layers'] or ctx.resident_initialization['experts']):
                raise ValueError('Expected the fixed 895-slot cache layout')
            compute = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)
            components = sampler, layout, plan, cap, move, compute, prefetch_native_h2d.load(), live.request_runner()
            buffers, capture = existing.mixed_capture(BASE)
            pool = buffers(torch, False)
            ctx.prediction_stream = pool.stream
            save(ROOT/'attempts'/job['attempt_nonce']/'setup.json', json_native_info(canonicalize_setup_keys(setup)))

            def stream(phase, arm, ids, widths=None, *, smoke=False, diagnose=False):
                folder = ROOT/phase/arm
                paths = [folder/f'{i:03d}.json' for i in range(len(ids))]
                state_path = folder/'complete.json'
                binding = digest((job['binding'], phase, arm, ids, widths, smoke, diagnose))
                if state_path.is_file():
                    state = read_json(state_path)
                    if state['binding'] != binding or state['passed'] is not True or state['requests'] != len(ids):
                        raise ValueError('Completed stream identity differs')
                    checked_outputs(ROOT, state['files'])
                    files.update(state['files'])
                    files[str(state_path.relative_to(ROOT))] = sha_file(state_path)
                    return [read_json(p) for p in paths]

                ctx.expert_slot_engine.reset_stream()
                predictor = None if arm == 'demand' else live.fresh(base)
                if predictor is not None:
                    predictor.plan = CappedLayout(widths)
                output = []
                for i, (rid, result_path) in enumerate(zip(ids, paths, strict=True)):
                    guard()
                    atomic_json(ROOT/'progress.json', dict(phase=phase, method=arm, completed=i,
                                                          total=len(ids), updated=now()))
                    if predictor is None:
                        result = measure_demand(ctx, components, records[rid], metadata[rid], maximum=65)
                        result['_paper_cpu_memory'] = system._cpu_memory()
                    else:
                        if diagnose:
                            result = calibration.measure_shadow(ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=65, buffers=(pool, capture),
                                predictor=predictor, smoke=False)
                        else:
                            result = measure_forecast(ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke else 65, buffers=(pool, capture),
                                predictor=predictor, smoke=smoke, method=arm)
                    item = summarize(all_rows[rid], result, None if predictor is None else predictor.plan)
                    if diagnose:
                        item['calibration'] = calibration.profile(result)
                    if i == 0 and not any(r['phase'] == 'prefill' and r['layer'] == 1 for r in result['transfers']):
                        raise ValueError('Missing initial cold weight load')
                    save(result_path, item)
                    output.append(item)
                    print(f'{phase} {arm} {i+1}/{len(ids)}', flush=True)
                saved = {str(p.relative_to(ROOT)): files[str(p.relative_to(ROOT))] for p in paths}
                save(state_path, dict(passed=True, binding=binding, requests=len(ids), files=saved))
                return output

            smoke = {'fixed': stream('smoke', 'fixed', fit_ids[:2], list(BASE.caps), smoke=True),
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
                counts[f'confirm{i}'] = sum(map(len, holdout_arms.values()))
            peak = sampler.max_device_used_bytes
        finally:
            close_resources(ctx, sampler, sys.exception(), close_slots=close_persistent_slots)
    guard()
    identity = {name: job[name] for name in ('stage', 'arm', 'policy', 'round', 'binding')}
    atomic_json(ROOT/'measurement.json', dict(**identity, passed=True, files=files, counts=counts,
                requests=sum(counts.values())-counts['profile'], peak_sample_bytes=peak, seconds=monotonic()-started))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=sum(counts.values()), at=now()))


def report(cfg):
    measured = read_json(ROOT/'measurement.json')
    expected = len(TUNING)*len(cfg['fit_ids']) + cfg['confirm_rounds']*3*len(cfg['heldout_ids'])
    if not measured['passed'] or measured['binding'] != digest(cfg) or measured['requests'] != expected:
        raise ValueError('The tuning and validation requests are incomplete')
    checked_outputs(ROOT, measured['files'])
    alloc, choice = read_json(ROOT/'allocations.json'), read_json(ROOT/'selection.json')
    caps, winner = alloc['caps'], choice['method']
    output = ROOT/'report'
    output.mkdir(exist_ok=True)
    rows, layer_rows, trials = [], [], defaultdict(list)
    for phase, names in [('tuning', cfg['tuning_order']), *((f'confirm{i}', order) for i, order in enumerate(choice['holdout_order']))]:
        for arm in names:
            for i, rid in enumerate(cfg['fit_ids' if phase == 'tuning' else 'heldout_ids']):
                raw = read_json(ROOT/phase/arm/f'{i:03d}.json')
                if raw['id'] != rid:
                    raise ValueError('Raw timing row does not match the fixed request order')
                row = dict(phase=phase, method=arm, id=raw['id'], category=raw['category'], steps=raw['decode_steps'],
                           **{name: raw[name] for name in FIELDS})
                rows.append(row)
                layer_rows.extend(dict(phase=phase, method=arm, id=raw['id'], **r) for r in raw['layer_copies'])
                trials[phase == 'tuning', arm, raw['id']].append(row)

    def averages(group, names, ids):
        return {m: [{field: fmean(r[field] for r in trials[group, m, rid] if r[field] is not None)
                            if any(r[field] is not None for r in trials[group, m, rid]) else None for field in FIELDS}
                    for rid in ids] for m in names}

    def means(arms):
        return {m: {f: fmean(s[f] for s in data if s[f] is not None)
                        if any(s[f] is not None for s in data) else None for f in FIELDS} for m, data in arms.items()}

    fit = means(averages(True, TUNING, cfg['fit_ids']))
    compared = averages(False, ('demand', 'fixed', winner), cfg['heldout_ids'])
    heldout = means(compared)
    intervals = {base: {k: paired([('all', x[k]-y[k]) for x, y in zip(compared[winner], compared[base], strict=True)],
                                  stratified=False) for k in ('request_ms', 'decode_ms_per_token')}
                 for base in ('fixed', 'demand')}
    write_csv(output/'timing_by_request.csv', rows)
    write_csv(output/'copy_by_layer.csv', layer_rows)
    write_csv(output/'rank_calibration.csv', alloc['calibration'])
    write_csv(output/'caps_by_layer.csv', [dict(layer=l, **{m: caps[m][l-2] for m in TUNING}) for l in LAYERS])
    atomic_json(output/'metrics.json', dict(tuning=fit, heldout=heldout, paired=intervals, selected=winner,
        caps=caps, counts=measured['counts'], seconds=measured['seconds'], peak_sample_bytes=measured['peak_sample_bytes']))
    labels = {'demand': '按需 LRU', 'fixed': '八组原名额', 'uniform2': '每层 Top-2',
              'layer25': '逐层分配 25', 'layer50': '逐层分配 50', 'layer75': '逐层分配 75'}
    lines = ['# 八组固定预测的逐层 Top-k', '',
        'WildChat 八类各取一道标定与筛选、一道独立验证。验证流运行三轮，每个方法各占一次执行位置。',
        '保持八组锚点、CPU 排名前六、384＋LRU64 历史、24 GB 采样目标和 895 槽分层专家缓存。',
        '逐层名额优先分给模型实际需要、当时缺失且估计能及时复制的候选。离线估计用于筛选，保留完整请求实测作为选择依据。', '',
        '| 阶段 | 方法 | 总名额/Token | 请求 ms | Decode ms/Token | 按需／预取复制/题 |',
        '|---|---|---:|---:|---:|---:|']
    for phase, table in [('筛选', fit), ('独立验证', heldout)]:
        for arm, x in table.items():
            lines.append(f"| {phase} | {labels[arm]} | {sum(caps.get(arm, []))} | {x['request_ms']:.2f} | "
                         f"{x['decode_ms_per_token']:.3f} | {x['decode_demand_copies']:.1f}／{x['decode_prefetch_copies']:.1f} |")
    lines += ['', f'入选配额为 {labels[winner]}。', '', '| 物理层组 | 原名额 | 入选名额 |', '|---|---|---|']
    for group in cfg['groups']:
        stringify = lambda w: '/'.join(str(caps[w][l-2]) for l in group)
        lines.append(f'| {group[0]}–{group[-1]} | {stringify("fixed")} | {stringify(winner)} |')
    lines += ['', '| 入选方案的配对差值 | 请求 ms [95% 区间] | Decode ms/Token [95% 区间] |', '|---|---:|---:|']
    for base, values in intervals.items():
        interval = lambda v: f"{v['difference']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]"
        lines.append(f"| 减{labels[base]} | {interval(values['request_ms'])} | {interval(values['decode_ms_per_token'])} |")
    lines += ['', '区间按整请求做 2,000 次配对重采样，每题先平均三轮。逐层名额为本轮筛选结果。',
        '真实生成 Token、停止原因和原生专家在同题逐事件核对。预取方案的预测 Top-6 同题一致。', '']
    (output/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in output.iterdir() if p.is_file()}


def control():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        done = ROOT/'complete.json'
        if done.is_file():
            checked_outputs(ROOT, read_json(done)['files'])
            return
        cfg = configuration()
        path = ROOT/'config.json'
        if path.is_file() and read_json(path) != cfg:
            raise ValueError('The frozen configuration changed')
        budget(8 << 20)
        atomic_json(path, cfg)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            shutil.copyfile(source, snapshot/source.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf-8')
        try:
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='residual_layer_topk', policy='lru', round=0, binding=digest(cfg))
            run_stage('residual_layer_topk', ROOT/'measurement.json', None, gpu=True, job=job)
            files = report(cfg)
            atomic_json(done, dict(passed=True, files=files, measurement_sha256=sha_file(ROOT/'measurement.json')))
            checked_outputs(ROOT, files)
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


def launch():
    return existing.balance.previous.previous.launch(ENTRY, UNIT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
