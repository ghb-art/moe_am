"""Compare layer-local top-eight admission with the paired demand and rank-six controls."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
import shlex
from shutil import disk_usage
from statistics import fmean

from paper80_v2.resident import _derive

from . import shifted_rank6_cost as original
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .gamma_gc_budget_guard_v1 import tree_bytes
from .grouped_budget_compare import verify_native
from .residual_anchor_report import paired

ENTRY = 'moe_am.single_layer_gain_trial'
UNIT = 'moe-single-layer-gain-13g-8-v1'
BASE = Path('/opt/moe/project/data/single_layer_gain_8_v1')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
ARM, FORMAT = original.ARM, original.FORMAT
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'single-layer-gain'
GAIN = 'gain'
METHODS = (original.cost.CACHE, original.cost.FULL, GAIN)
ORDERS = (METHODS, METHODS[::-1])
LABELS = {'cache': '并发缓存按需 LRU', 'rank6': '原 0.20 ms 动态预取', 'gain': '单层 Top8 打分预取'}
SOURCES = ('single_layer_gain_trial.py', 'single_layer_gain_policy.py', 'single_layer_gain_wide.py',
           'single_layer_gain_calibration.py', 'single_layer_gain_calibration_data.json')


def budget(additional=0):
    # The worker and controller write only under the standard writable root-volume Docker mount.
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid disk reservation')
    disk = Path('/opt/moe/project/data')
    if disk.stat().st_dev == Path('/opt/moe/data').stat().st_dev:
        raise RuntimeError('The selected output mount would consume the data reserve')
    used = tree_bytes(BASE)
    free = disk_usage(disk).free
    if used + additional > 1 << 30 or free - additional < 1 << 30:
        raise RuntimeError('Experiment storage or root disk reserve exceeded')
    return dict(new_bytes=used, reserved_bytes=additional, free_bytes=free)


def configuration():
    cfg_path = original.DIRECTORY/'config.json'
    proof_path = original.DIRECTORY/'measurement.json'
    owner_path = original.ROOT/'owners'/(original.STAGE+'.json')
    cfg, proof, owner = read_json(cfg_path), read_json(proof_path), read_json(owner_path)
    if (proof['binding'] != digest(cfg) or owner['sha256'] != sha_file(proof_path) or not proof['passed']
            or not read_json(original.ROOT/'complete.json')['passed'] or cfg['requests'] != 8
            or cfg['rank6_score']['threshold_ns'] != 200000 or cfg['cases'][FORMAT]['expert_slots'] != 256):
        raise ValueError('The sealed eight-request control identity changed')
    package = Path(__file__).parent
    sources = {**cfg['sources'], **{name: sha_file(package/name) for name in SOURCES}}
    checked_outputs(package, sources)
    frozen = {**cfg['frozen_references'], **{str(p): sha_file(p) for p in (cfg_path, proof_path, owner_path)}}
    return dict(cfg, sources=sources, frozen_references=frozen, timing_runs=8*len(METHODS)*len(ORDERS),
                orders=[list(order) for order in ORDERS], wait_methods=[], method_labels=LABELS)


def check_pair(runs):
    cache, rank6, gain = (runs[method] for method in METHODS)
    for control, baseline, trial in zip(cache, rank6, gain, strict=True):
        verify_native(control, baseline)
        verify_native(control, trial)
        for field in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
            if baseline[field] != trial[field]:
                raise ValueError(f"The original forecast or retained history changed for {trial['id']} / {field}")
        if trial['decode_prefetch_copies'] and not trial['scheduling']['starts_by_rank']:
            raise ValueError('Speculative transfers are missing their admission counters')


def experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, files, folder, guard, sampler):
    from . import paper1600_system_worker, single_layer_gain_policy

    pool, _ = buffers
    original.cost.runtime.capture_base(pool)
    pool.history_completion = [ctx.torch.cuda.Event(blocking=True) for _ in range(64)]
    for event in pool.history_completion:
        event.record(ctx.model_stream)
    ctx.model_stream.synchronize()
    counts = Counter()

    def one_round(phase, order, rows, smoke=False):
        runs = {}
        for method in order:
            predictor, _ = fresh()
            model = original.cost.score.RankSix(cfg['rank6_score'], {}) if method == original.cost.FULL else None
            runs[method] = []
            for index, row in enumerate(rows):
                guard()
                sampler()
                rid = row['id']
                record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', ctx.torch)
                arguments = dict(buffers=buffers, predictor=predictor, smoke=smoke)
                if method == GAIN:
                    item = single_layer_gain_policy.measure_case(ctx, components, record, metadata[rid], **arguments)
                else:
                    item = original.cost.collect(method, ctx, components, record, metadata[rid], **arguments,
                                                 model=model, diagnose=False)
                target = folder/phase/method/f'{index:03d}.json'
                atomic_json(target, item)
                files[str(target.relative_to(folder))] = sha_file(target)
                runs[method].append(item)
                counts[phase] += 1
                atomic_json(ROOT/'progress.json', dict(phase=phase, method=method, request=index+1,
                            requests_in_pass=len(rows), counts=dict(counts), at=now()))
            print(phase, method, len(rows), flush=True)
        check_pair(runs)

    one_round('smoke', METHODS, [by_id[rid] for rid in cfg['cases'][FORMAT]['smoke_ids']], smoke=True)
    for index, order in enumerate(ORDERS):
        one_round(f'timing/{index}', order, chosen)
    return dict(counts=dict(counts))


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    checked_outputs(DIRECTORY, proof['files'])
    if proof['binding'] != digest(cfg) or proof['requests'] != cfg['requests'] or not proof['passed']:
        raise ValueError('Incomplete eight-request measurement')
    ids = cfg['cases'][FORMAT]['ids']

    def load_round(phase, expected):
        runs = {method: [read_json(DIRECTORY/phase/method/f'{i:03d}.json') for i in range(len(expected))]
                for method in METHODS}
        if any([r['id'] for r in rows] != expected for rows in runs.values()):
            raise ValueError('The saved request order changed')
        check_pair(runs)
        return runs

    load_round('smoke', cfg['cases'][FORMAT]['smoke_ids'])
    rounds = [load_round(f'timing/{i}', ids) for i in range(len(ORDERS))]
    mean_by_request = []
    for i, rid in enumerate(ids):
        row = dict(id=rid, category=rounds[0]['cache'][i]['category'])
        for method in METHODS:
            samples = [r[method][i] for r in rounds]
            row[method] = dict(decode_ms_per_token=fmean(s['decode_ms_per_token'] for s in samples),
                demand_copies_per_token=fmean(s['decode_demand_copies']/s['decode_steps'] for s in samples),
                prefetch_copies_per_token=fmean(s['decode_prefetch_copies']/s['decode_steps'] for s in samples))
        mean_by_request.append(row)
    means = {m: {k: fmean(row[m][k] for row in mean_by_request) for k in mean_by_request[0][m]} for m in METHODS}
    comparisons = {m: paired([(row['category'], row[GAIN]['decode_ms_per_token'] - row[m]['decode_ms_per_token'])
                       for row in mean_by_request], stratified=False) for m in METHODS if m != GAIN}
    starts, hits, totals = Counter(), Counter(), Counter()
    for batch in rounds:
        for item in batch[GAIN]:
            stats = item['scheduling']
            starts.update(stats['starts_by_rank'])
            hits.update(stats['hits_by_rank'])
            totals.update({k: v for k, v in stats.items() if type(v) is int})
    per_round = [{m: fmean(r['decode_ms_per_token'] for r in batch[m]) for m in METHODS} for batch in rounds]
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    atomic_json(folder/'metrics.json', dict(requests=len(ids), orders=ORDERS, per_round=per_round,
                means=means, gain_minus_control=comparisons, by_request=mean_by_request,
                peak_sample_bytes=proof['peak_sample_bytes'], scheduling_totals=totals,
                starts_by_rank=starts, hits_by_rank=hits, native_and_original_top6_verified=True))
    lines = ['# 单层 Top8 按需优先调度', '', '八类各一题，同一块 GPU 上按正序及反序各跑一轮。每个策略每轮开始时清空缓存和细库，八题顺序固定。每题先对两轮取均值，再对八题等权平均。', '',
             '| 策略 | 解码 ms/token | 按需复制数/token | 预取复制数/token |', '|---|---:|---:|---:|']
    for m, v in means.items():
        lines.append(f"| {LABELS[m]} | {v['decode_ms_per_token']:.3f} | {v['demand_copies_per_token']:.2f} | {v['prefetch_copies_per_token']:.2f} |")
    lines.extend(['', '| 新策略减去对照 | 差值 ms/token | 八题配对 bootstrap 95% 区间 |', '|---|---:|---:|'])
    for m, v in comparisons.items():
        lines.append(f"| {LABELS[m]} | {v['difference']:+.3f} | [{v['low']:+.3f}, {v['high']:+.3f}] |")
    lines.extend(['', '并发缓存按需 LRU 关闭预测及预取。三组生成 token、停止原因、原生专家路由一致，两组预取的原始 Top6 预测序列和细库状态一致。'])
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in (folder/'metrics.json', folder/'summary.md',
            DIRECTORY/'config.json', DIRECTORY/'measurement.json')}


publish = original.rebind(original.controller.publish, ROOT=ROOT)
launch = original.rebind(original.controller.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = _derive(original.controller.run, (
    ("policy='author_runtime_residual'", "policy='single_layer_gain', trial=FORMAT"),
    ("for name in cfg['source_sha256']:", "for name in cfg['sources']:"),
    ('requests=80, formal_completed=80', "requests=cfg['requests'], formal_completed=cfg['timing_runs']"),
    ("'waiting_for_gpu', requests=80", "'waiting_for_gpu', requests=cfg['requests']"),
    ('passed=True, requests=80, files=files', "passed=True, requests=cfg['requests'], files=files"),
), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE, ARM=ARM, FORMAT=FORMAT,
   configuration=configuration, budget=budget, launch=launch, run_stage=run_stage, publish=publish, report=report)


def worker(job):
    original.rebind(original.worker_factory(), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
                    budget=budget, experiment=experiment)(job)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'report', 'audit'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'report':
        report(read_json(DIRECTORY/'config.json'))
    elif args.action == 'audit':
        print(digest(configuration()), budget(64 << 20))
    else:
        run()
