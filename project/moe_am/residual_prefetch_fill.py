"""Time a six-candidate floor and idle-window reserves on the fixed eight groups."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
from random import Random
from statistics import fmean

from paper80_v2.resident import _derive

from . import residual_layer_topk as previous, residual_prefetch_fill_diagnosis as diagnosis
from . import residual_prefetch_fill_policy as policy
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .residual_anchor_report import paired


PROFILE_PARENT = previous.ROOT.with_name('deepseek_residual_prefetch_fill_v1')
ROOT = previous.ROOT.with_name('deepseek_residual_prefetch_fill_v2')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_prefetch_fill'
UNIT = 'moe-residual-prefetch-fill-20261127-v2'
SOURCES = (Path(__file__), Path(policy.__file__), Path(diagnosis.__file__))
METHODS = ('demand', 'six', 'scan6', 'reserve')
ORDERS = (METHODS, METHODS[::-1])
BASE = previous.BASE
LAYERS = previous.LAYERS
SIX = diagnosis.SIX
FIELDS = previous.FIELDS
LABELS = dict(demand='按需 LRU', six='每层 Top-6', scan6='Top-6 可用候选调度', reserve='Top-6 加空档备选')
budget = _derive(previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


class CappedLayout(previous.mixed.Layout):
    def __init__(self, widths):
        super().__init__(BASE.lengths)
        if len(widths) != len(LAYERS) or any(type(k) is not int or not 6 <= k <= 8 for k in widths):
            raise ValueError('Each of the 25 forecast layers must offer six to eight candidates')
        object.__setattr__(self, 'caps', tuple(widths))


def configuration():
    from .paper1600_reference import request_folder
    folder = previous.ROOT
    cfg, seal, measured = [read_json(folder/f'{n}.json') for n in ('config', 'complete', 'measurement')]
    owner = read_json(folder/'owners/residual_layer_topk.json')
    if (not seal['passed'] or not measured['passed'] or measured['binding'] != digest(cfg)
            or owner['sha256'] != seal['measurement_sha256'] or sha_file(folder/'measurement.json') != owner['sha256']
            or not usable(Path(owner['attempt']), True)):
        raise ValueError('Eight-group settings must come from the accepted experiment')
    checked_outputs(folder, seal['files'])
    inputs = previous.PAPER_ROOT/'inputs/repeat80.jsonl'
    if sha_file(inputs) != cfg['input_sha256']:
        raise ValueError('The admitted WildChat request inputs changed')
    rows = [json.loads(line) for line in inputs.read_text().splitlines()]
    fit = set(cfg['fit_ids'])
    consumed = fit | set(cfg['heldout_ids'])
    categories = defaultdict(list)
    native = previous.PAPER_ROOT/'accuracy/repeat80'
    for i, row in enumerate(rows):
        if row['id'] in consumed:
            continue
        reference = request_folder(native, row['id'], i, len(rows))/'metadata.json'
        if len(read_json(reference)['generated_token_ids']) >= 2:
            categories[row['category']].append(row)
    rng = Random(17)
    batches = [rng.sample(sorted(v, key=lambda row: row['id']), 2) for v in categories.values()]
    validation = [batch[j] for j in (0, 1) for batch in batches]
    if (len(validation) != 16 or len({row['document_group'] for row in validation}) != 16
            or len({row['document_group'] for row in rows if row['id'] in fit or row in validation}) != 24):
        raise ValueError('Expected disjoint sources across eight calibration and 16 validation requests')
    sources = {**cfg['sources'], Path(previous.__file__).name: sha_file(Path(previous.__file__)),
               **{p.name: sha_file(p) for p in SOURCES}}
    return dict(cfg, heldout_ids=[r['id'] for r in validation], methods=list(METHODS),
        confirm_rounds=len(ORDERS), orders=[list(o) for o in ORDERS], sources=sources,
        reserve_budget=diagnosis.MAX_EXTRA, reserve_window_ns=policy.COPY_WINDOW_NS,
        profile_sha256=sha_file(PROFILE_PARENT/'profile/shadow/complete.json'),
        topk_parent_sha256=owner['sha256'])


def load_profile(cfg):
    old = read_json(PROFILE_PARENT/'config.json')
    root = PROFILE_PARENT/'profile/shadow'
    completed = read_json(root/'complete.json')
    width = [8]*len(LAYERS)
    signature = digest((digest(old), 'profile', 'shadow', cfg['fit_ids'], width, False, True))
    common = ('model_revision', 'predictor', 'input_sha256', 'native_reference_sha256', 'groups', 'expert_slots')
    if (not completed['passed'] or completed['requests'] != len(cfg['fit_ids'])
            or completed['binding'] != signature or sha_file(root/'complete.json') != cfg['profile_sha256']
            or any(old[k] != cfg[k] for k in common)):
        raise ValueError('Prior completed rank observations differ from the current configuration')
    checked_outputs(PROFILE_PARENT, completed['files'])
    rows = [read_json(root/f'{i:03d}.json') for i in range(len(cfg['fit_ids']))]
    if [row['id'] for row in rows] != cfg['fit_ids'] or any(r['decode_prefetch_copies'] for r in rows):
        raise ValueError('Prior rank observations contain the wrong requests or speculative transfers')
    return rows


def scheduling(arm):
    return policy.installed() if arm in ('scan6', 'reserve') else nullcontext()


def measure(arm, phase, rid, *args, **kwargs):
    with scheduling(arm):
        if phase == 'gaps':
            return diagnosis.measure_gaps(rid, *args, method=arm, **kwargs)
        return diagnosis.prior.measure_forecast(*args, method=arm, **kwargs)


worker = _derive(previous.worker, (
    ('    from .residual_prefetch_balance_runtime import measure_demand, measure_forecast',
     '    from .residual_prefetch_balance_runtime import measure_demand'),
    ("loader = mixed.make_loader({'fixed': BASE})",
     "loader = mixed.make_loader({'fixed': CappedLayout([8]*len(LAYERS))})"),
    ("loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',)) as models):",
     "loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',), check_rank=True) as models):"),
    ('result = calibration.measure_shadow(', 'result = diagnosis.measure_shadow('),
    ('''                            result = measure_forecast(ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke else 65, buffers=(pool, capture),
                                predictor=predictor, smoke=smoke, method=arm)''',
     '''                            result = measure(arm, phase, rid, ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke or phase == 'gaps' else 65,
                                buffers=(pool, capture), predictor=predictor, smoke=smoke)'''),
    ("item['calibration'] = calibration.profile(result)",
     "item['calibration'] = diagnosis.profile(result)\n                    if phase == 'gaps':\n                        item['gaps'] = result['_diagnosis']"),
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
     '''            profile = load_profile(cfg)
            save(ROOT/'profile_reference.json', dict(directory=str(PROFILE_PARENT/'profile/shadow'),
                requests=len(profile), sha256=cfg['profile_sha256']))
            allocation = diagnosis.allocate([r['calibration'] for r in profile])
            save(ROOT/'allocation.json', allocation)
            caps = dict(six=SIX, scan6=SIX, reserve=allocation['widths'])
            smoke = {m: stream('smoke', m, fit_ids[:2], caps[m], smoke=True) for m in METHODS[1:]}
            verify_streams(smoke, smoke=True)
            gaps = {m: stream('gaps', m, fit_ids[:2], caps[m]) for m in METHODS[1:]}
            verify_streams(gaps)
            counts['gaps'] = sum(map(len, gaps.values()))
            for i, order in enumerate(ORDERS):
                rounds = {m: stream(f'timing{i}', m, heldout_ids, caps.get(m)) for m in order}
                verify_streams(rounds)
                counts[f'timing{i}'] = sum(map(len, rounds.values()))'''),
    ("requests=sum(counts.values())-counts['profile']", "requests=sum(counts[f'timing{i}'] for i in range(len(ORDERS)))"),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, SIX=SIX, diagnosis=diagnosis,
   CappedLayout=CappedLayout, measure=measure, load_profile=load_profile, PROFILE_PARENT=PROFILE_PARENT)


def report(cfg):
    measured = read_json(ROOT/'measurement.json')
    if (not measured['passed'] or measured['binding'] != digest(cfg)
            or measured['requests'] != len(ORDERS)*len(METHODS)*len(cfg['heldout_ids'])):
        raise ValueError('Incomplete same-round fit of the six-candidate floor')
    checked_outputs(ROOT, measured['files'])
    allocation = read_json(ROOT/'allocation.json')
    rows, by_method, means = [], {}, {}
    for arm in METHODS:
        by_method[arm] = []
        for i, rid in enumerate(cfg['heldout_ids']):
            trials = []
            for j in range(len(ORDERS)):
                raw = read_json(ROOT/f'timing{j}'/arm/f'{i:03d}.json')
                if raw['id'] != rid:
                    raise ValueError('Unexpected timing order')
                detail = dict(id=rid, category=raw['category'], method=arm, round=j+1, steps=raw['decode_steps'],
                              **{k: raw[k] for k in FIELDS})
                trials.append(detail)
                rows.append(detail)
            fields = [k for k in FIELDS if trials[0][k] is not None]
            by_method[arm].append({k: fmean(row[k] for row in trials) for k in fields})
        means[arm] = {key: fmean(row[key] for row in by_method[arm] if key in row)
                      for key in FIELDS if any(key in row for row in by_method[arm])}
    pairs = (('six', 'demand'), ('scan6', 'six'), ('reserve', 'six'), ('reserve', 'scan6'), ('reserve', 'demand'))
    differences = {f'{a}-{b}': {k: paired([('all', x[k]-y[k]) for x, y in zip(by_method[a], by_method[b], strict=True)],
                                             stratified=False) for k in ('request_ms', 'decode_ms_per_token')} for a, b in pairs}
    gap_summary, layer_gaps = {}, []
    for arm in METHODS[1:]:
        total, spans = Counter(), Counter()
        for i in range(2):
            raw = read_json(ROOT/'gaps'/arm/f'{i:03d}.json')
            gap = raw['gaps']
            total['clock_valid_requests'] += gap['clock_valid']
            spans.update({k: gap['occupancy'][k] for k in ('span_ns', 'idle_ns', 'gaps_p50')})
            for row in gap['layers']:
                counts = {k: v for k, v in row.items() if k != 'layer'}
                total.update(counts)
                layer_gaps.append(dict(method=arm, request=raw['id'], layer=row['layer'], counts=counts))
        gap_summary[arm] = dict(total, idle_ms=spans['idle_ns']/1e6, span_ms=spans['span_ns']/1e6,
                                gaps_copy_p75=spans['gaps_p50'])

    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    write_csv(folder/'timing_by_request.csv', rows)
    write_csv(folder/'rank_calibration.csv', allocation['ranks'])
    write_csv(folder/'widths_by_layer.csv', [dict(layer=k, base=6, reserve=allocation['widths'][k-2]) for k in LAYERS])
    atomic_json(folder/'gaps_by_layer.json', layer_gaps)
    atomic_json(folder/'metrics.json', dict(means=means, paired=differences, gap_summary=gap_summary,
                widths=allocation['widths'], seconds=measured['seconds'], peak_sample_bytes=measured['peak_sample_bytes']))
    lines = ['# 八组每层至少六个候选的预取对照', '',
        'WildChat 八类各两个独立验证请求，每方法两轮、共 128 次完整请求，次序反向。八组检索、Top-6 预测和真实生成均核验一致。',
        '24 GB 采样目标、895 槽分层 LRU、单 H2D 流和一笔推测复制在途。第 2–26 层都提供至少六个候选。', '',
        '| 方法 | 完整请求 ms | Decode ms/Token | 按需／预取复制/题 | 候选覆盖率 |',
        '|---|---:|---:|---:|---:|']
    for arm, row in means.items():
        coverage = f"{row['candidate_coverage']:.2f}%" if 'candidate_coverage' in row else '—'
        lines.append(f"| {LABELS[arm]} | {row['request_ms']:.2f} | {row['decode_ms_per_token']:.3f} | "
                     f"{row['decode_demand_copies']:.1f}／{row['decode_prefetch_copies']:.1f} | {coverage} |")
    lines += ['', '| 配对差值 | 请求 ms [95% 区间] | Decode ms/Token [95% 区间] |', '|---|---:|---:|']
    for a, b in pairs:
        d = differences[f'{a}-{b}']
        cells = [f"{v['difference']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]" for v in d.values()]
        lines.append(f"| {LABELS[a]} 减 {LABELS[b]} | {' | '.join(cells)} |")
    lines += ['', '| 诊断方案 | H2D 空闲 / 有界观察区间 ms | 仍有观察缺失的潜在空档层步 | 备选复制／已就绪且被选中 |',
              '|---|---:|---:|---:|']
    for arm, row in gap_summary.items():
        possible = str(row.get('potential_gap_unstarted_miss', 0)) if row['clock_valid_requests'] == 2 else '时钟不确定'
        lines.append(f"| {LABELS[arm]} | {row['idle_ms']:.2f} / {row['span_ms']:.2f} | {possible} | "
                     f"{row.get('reserve_copies', 0)}／{row.get('reserve_ready_and_selected', 0)} |")
    lines += ['', '空档诊断另跑两题各八步。观察区间从首个 decode 复制开始到最后一个复制完成。潜在空档按层步计数，'
              '依据 CPU 与 GPU 时钟界、已观察到的候选缺失和连续空档长度。多个候选可能共享同一空档。',
              f"每 Token 共 {sum(allocation['widths'])} 个候选。备选在普通候选均暂不可发、复制流物理空闲并且估计距下一次 Gate 至少 0.90 ms 时才可提交。",
              '先对同一请求的两轮平均，再进行整请求配对，区间使用 2,000 次重采样。', '']
    (folder/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir() if p.is_file()}


control = _derive(previous.control, (("arm='residual_layer_topk'", "arm='residual_prefetch_fill'"),
                                     ("run_stage('residual_layer_topk',", "run_stage('residual_prefetch_fill',")),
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
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
