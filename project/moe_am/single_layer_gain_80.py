"""Run the existing Top8 gain scheduler on the full frozen 80-request stream."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from inspect import getsource
from pathlib import Path
from shutil import disk_usage
from statistics import fmean, median, quantiles
import shlex

from paper80_v2.resident import _derive

from . import deepseek_shifted_handoff as handoff
from . import single_layer_gain_factors_trial as harness
from . import single_layer_gain_width_trial as small
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .native_baselines_report import csv_table
from .shifted_rank6_cost import rebind
from .single_layer_gain_calibration import DATA as CALIBRATION


ENTRY = 'moe_am.single_layer_gain_80'
UNIT = 'moe-single-layer-gain-top8-13g-80-v2'
BASE = Path('/opt/moe/project/data/single_layer_gain_top8_80_v2')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
FORMAT, ARM = harness.FORMAT, harness.ARM
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'single-layer-gain-top8-80'
SCORE = harness.base.original.sealed
RANK6_ROOT = SCORE.short.ROOT
LRU_ROOT = Path('/opt/moe/data/results/deepseek_shifted_readback_packed_13g_80_v1')
RANK6_DIRECTORY = RANK6_ROOT/'scored_rank6'/FORMAT/ARM


root_budget = rebind(harness.budget, BASE=BASE)


def budget(additional=0):
    # The worker binds the workspace rather than the entire /data directory.
    if disk_usage('/opt/moe/data').free < (41 << 29):
        raise RuntimeError('The existing 20.5 GiB /data reserve is unavailable')
    return root_budget(additional)


def configuration():
    cfg = small.configuration()
    small_seal = small.ROOT/'complete.json'
    checked_outputs(small.ROOT, read_json(small_seal)['files'])
    original = SCORE.scored_config(RANK6_ROOT)
    case = original['cases'][FORMAT]
    limited = cfg['cases'][FORMAT]
    if any(case[key] != limited[key] for key in case if key not in ('ids', 'smoke_ids')):
        raise ValueError('The full stream changed the accepted 13 GB runtime layout')
    for key in ('model_revision', 'predictor', 'shifted_groups', 'shifted_caps'):
        if original[key] != cfg[key]:
            raise ValueError(f'The full stream changed the original {key}')
    ids = case['ids']
    if (len(ids) != 80 or len(set(ids)) != 80 or not set(limited['ids']) <= set(ids)
            or case['scope'] != 'repeat80'):
        raise ValueError('Expected the full repeat80 order containing the original eight requests')

    demand = read_json(LRU_ROOT/'config.json')
    demand_seal = read_json(LRU_ROOT/'complete.json')
    demand_proof = LRU_ROOT/'measurement.json'
    if (demand_seal['passed'] is not True or demand_seal['measurement_sha256'] != sha_file(demand_proof)
            or demand['ids'] != ids or demand['model_revision'] != cfg['model_revision']
            or any(demand[key] != case[key] for key in ('gpu_sample_bytes', 'allocator_bytes', 'expert_slots'))):
        raise ValueError('The archived LRU is from a different workload or memory budget')
    checked_outputs(LRU_ROOT, demand_seal['files'])
    checked_outputs(LRU_ROOT, read_json(demand_proof)['files'])
    rank6_proof = RANK6_DIRECTORY/'measurement.json'
    calibration = read_json(CALIBRATION)
    sources = {**cfg['sources'], Path(__file__).name: sha_file(Path(__file__)),
               'paper1600_stream.py': sha_file(Path(handoff.stream.__file__))}
    frozen = {**cfg['frozen_references'], **{str(p): sha_file(p) for p in (
        small_seal, rank6_proof, LRU_ROOT/'config.json', LRU_ROOT/'complete.json', demand_proof)}}
    return dict(cfg, cases={FORMAT: dict(case, smoke_ids=limited['smoke_ids'])}, requests=len(ids),
                timing_runs=len(ids), orders=[['top8']], candidate_width=8, methods=[ARM],
                method_labels={ARM: '当前 Top8'}, sources=sources, frozen_references=frozen,
                admission_policy=dict(zero_window_probability=.5, copy_ns=700_000, lookback=3,
                                      nearest_layer_first=True, max_speculative_inflight=1,
                                      demand_priority=True, separate_demand_tail_wait=False,
                                      speculative_insertion='regular_lru'),
                calibration_overlap=dict(probability=len(set(ids) & set(calibration['calibration_ids'])),
                                         initial_window=len(set(ids) & set(calibration['window_calibration_ids']))))


original_source = getsource(handoff.worker)
measure_start = original_source.index('            def measure(row, predictor, *, smoke=False):')
measure_end = original_source.index('            smoke_receipt =', measure_start)
worker = _derive(handoff.worker, (
    ("read_json(ROOT/'config.json')", "read_json(DIRECTORY/'config.json')"),
    ('    input_loader = original_inputs if is_24g else main_inputs',
     '    input_loader = original_inputs'),
    ("    checked_outputs(Path(__file__).parent, cfg['sources'])",
     "    checked_outputs(Path(__file__).parent, cfg['sources'])\n"
     "    checked_outputs(Path('/'), {k.lstrip('/'): v for k, v in cfg['frozen_references'].items()})"),
    (original_source[measure_start:measure_end],
     '            from . import single_layer_gain_schedule_factors as scheduling\n'
     '            pool, _ = buffers\n'
     '            capture_base(pool)\n'
     '            pool.history_completion = [ctx.torch.cuda.Event(blocking=True) for _ in range(64)]\n'
     '            for event in pool.history_completion:\n'
     '                event.record(ctx.model_stream)\n'
     '            ctx.model_stream.synchronize()\n\n'
     '            def measure(row, predictor, *, smoke=False):\n'
     "                rid = row['id']\n"
     "                record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', torch)\n"
     "                with patch.object(SharedDuringCopies, '_decode', common_decode):\n"
     "                    item = scheduling.measure_case('no_extra_drain', ctx, components, record, metadata[rid],\n"
     '                                                   buffers=buffers, predictor=predictor, smoke=smoke)\n'
     "                if item['scheduling'].get('demand_completion_waits', 0):\n"
     "                    raise ValueError('The Top8 reference started waiting for the demand copy tail')\n"
     "                return dict(item, method=method)\n\n"),
), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, budget=budget,
   capture_base=harness.base.original.cost.runtime.capture_base)


def summarize(rows):
    positive = [r for r in rows if r['decode_steps'] > 0]
    steps = sum(r['decode_steps'] for r in positive)
    speed = [r['decode_ms_per_token'] for r in positive]
    demand = sum(r['decode_demand_copies'] for r in rows)
    speculation = sum(r['decode_prefetch_copies'] for r in rows)
    return dict(requests=len(rows), decode_steps=steps, decode_ms_per_token=fmean(speed),
                median_decode_ms_per_token=median(speed), p95_decode_ms_per_token=quantiles(speed, n=100, method='inclusive')[94],
                decode_tokens_per_second=1000*steps/sum(r['decode_ms_per_token']*r['decode_steps'] for r in positive),
                request_ms=fmean(r['request_ms'] for r in rows), demand_copies=demand,
                prefetch_copies=speculation, demand_per_token=demand/steps,
                prefetch_per_token=speculation/steps, total_per_token=(demand+speculation)/steps)


def report(cfg):
    case = cfg['cases'][FORMAT]
    current, proof = rebind(handoff.compiled_rows, ROOT=ROOT)(FORMAT, case, ARM)
    previous, _ = rebind(handoff.compiled_rows, ROOT=RANK6_ROOT/'scored_rank6')(FORMAT, case, ARM)
    archived = [read_json(LRU_ROOT/f'timing/0/demand/{i:03d}.json') for i in range(len(current))]
    if proof['binding'] != digest(cfg) or proof['peak_sample_bytes'] > case['gpu_sample_bytes']:
        raise ValueError('Unverified Top8 receipt or sampled GPU limit violation')
    verify_fields = ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes')
    same = Counter()
    starts, hits = Counter(), Counter()
    coverage, matched = 0, 0
    by_request = []
    for live, lru, old in zip(current, archived, previous, strict=True):
        verify_native(live, old)
        verify_native(live, lru)
        same.update({k: live[k] == old[k] for k in verify_fields})
        stats = live['scheduling']
        starts.update(stats['starts_by_rank'])
        hits.update(stats['hits_by_rank'])
        coverage += stats['top8_actual']
        matched += stats['top8_hits']
        by_request.append(dict(id=live['id'], category=live['category'], decode_steps=live['decode_steps'],
            top8_ms_per_token=live['decode_ms_per_token'], archived_lru_ms_per_token=lru['decode_ms_per_token'],
            archived_rank6_ms_per_token=old['decode_ms_per_token'], request_ms=live['request_ms'],
            demand_copies=live['decode_demand_copies'], prefetch_copies=live['decode_prefetch_copies'],
            recall_at_6_percent=live['recall'], top8_covered_experts=stats['top8_hits'], top8_actual_experts=stats['top8_actual']))
    counts = summarize(current)
    if sum(starts.values()) != counts['prefetch_copies'] or any(hits[k] > starts[k] for k in hits):
        raise ValueError('The aggregate speculative transfer counts differ')
    quality = dict(top6_recall_percent=fmean(r['recall'] for r in current if r['recall'] is not None),
                   top8_coverage_percent=100*matched/coverage, same_token_copy_hit_percent=100*sum(hits.values())/sum(starts.values()),
                   starts_by_rank=starts, hits_by_rank=hits)
    context = dict(lru=summarize(archived), rank6=summarize(previous))
    categories = {cat: summarize([r for r in current if r['category'] == cat])
                  for cat in sorted({r['category'] for r in current})}
    if len(categories) != 8 or any(r['requests'] != 10 for r in categories.values()):
        raise ValueError('Unexpected eight-category workload coverage')
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    metrics, summary, requests = folder/'metrics.json', folder/'summary.md', folder/'by_request.csv'
    atomic_json(metrics, dict(top8=counts, quality=quality, by_category=categories, archived=context,
                historical_forecast_identity_counts=same, native_matches=len(current),
                overlap=cfg['calibration_overlap'], peak_sample_bytes=proof['peak_sample_bytes'], stream=proof['stream']))
    csv_table(requests, by_request)
    labels = ('当前 Top8', '历史按需 LRU', '历史 0.20 ms 动态第六名')
    lines = ['# 当前 Top8 的 13 GB、80 题测试', '',
             '沿用冻结的 80 题顺序，逻辑缓存从空状态起步，跨请求保留缓存和细库。'
             '每题最多解码 64 步。13 GB 为 GPU 采样上限，分层缓存共 256 槽。', '',
             '| 方法 | Decode ms/token | 按需复制/token | 预取复制/token | 完整请求均值 ms |',
             '|---|---:|---:|---:|---:|']
    for label, values in zip(labels, (counts, context['lru'], context['rank6']), strict=True):
        lines.append(f"| {label} | {values['decode_ms_per_token']:.3f} | {values['demand_per_token']:.2f} | "
                     f"{values['prefetch_per_token']:.2f} | {values['request_ms']:.2f} |")
    lines.extend(['', '两个历史对照来自不同批次。三组逐题核对了请求、解码长度、生成 token、真实路由和停止原因。',
                  f"本轮共解码 {counts['decode_steps']:,} 个 token。"
                  f"请求的 decode 均值中位数为 {counts['median_decode_ms_per_token']:.3f}，"
                  f"P95 为 {counts['p95_decode_ms_per_token']:.3f} ms/token。",
                  f"预测 Top6 召回率为 {quality['top6_recall_percent']:.2f}%，"
                  f"Top8 候选覆盖真实 Top6 的比例为 {quality['top8_coverage_percent']:.2f}%。候选覆盖率跳过首步。",
                  f"命中概率校准与本批重合 {cfg['calibration_overlap']['probability']} 题，"
                  f"首步时间窗口校准与本批重合 {cfg['calibration_overlap']['initial_window']} 题。"])
    summary.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(path.relative_to(ROOT)): sha_file(path) for path in (
        metrics, summary, requests, DIRECTORY/'config.json', DIRECTORY/'measurement.json')}


publish = rebind(harness.publish, ROOT=ROOT)
launch = rebind(harness.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = rebind(harness.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
             configuration=configuration, budget=budget, launch=launch, run_stage=run_stage,
             publish=publish, report=report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'audit'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        cfg = configuration()
        print(digest(cfg), cfg['requests'], cfg['calibration_overlap'], budget(64 << 20))
    elif args.action == 'worker':
        worker(args.job)
    else:
        run()
