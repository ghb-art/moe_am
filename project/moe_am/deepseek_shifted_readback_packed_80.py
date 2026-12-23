"""Run the fastest 13 GB prefetch variant and demand LRU on the frozen 80 requests."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from paper80_v2.resident import _derive

from . import deepseek_shifted_readback_packed as latest
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import digest, read_json, sha_file
from .grouped_budget_compare import verify_native


trial = latest.phase.trial
ROOT = latest.ROOT.with_name('deepseek_shifted_readback_packed_13g_80_v1')
EXECUTION = latest.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_readback_packed_80'
UNIT = 'moe-deepseek-shifted-readback-packed-13g-80-v1'
METHODS = ('demand', latest.runtime.READBACK_PACKED)
ORDERS = (METHODS,)
SOURCES = (*latest.SOURCES, Path(__file__))
rebind = latest.rebind
budget = rebind(latest.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(latest.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def accepted(root, stage):
    cfg = read_json(root/'config.json')
    proof = read_json(root/'measurement.json')
    complete = read_json(root/'complete.json')
    owner = read_json(root/'owners'/f'{stage}.json')
    result_sha = sha_file(root/'measurement.json')
    if (not proof['passed'] or not complete['passed'] or proof['binding'] != digest(cfg)
            or complete['measurement_sha256'] != result_sha or owner['sha256'] != result_sha
            or not usable(Path(owner['attempt']), True)):
        raise ValueError(f'Experiment reference has an unverified result: {root}')
    checked_outputs(root, proof['files'])
    checked_outputs(root, complete['files'])
    return cfg, result_sha


def configuration():
    current, runtime_sha = accepted(latest.ROOT, 'shifted-readback-packed')
    frozen, cohort_sha = accepted(trial.ROOT, 'shifted-groups-13g-80')
    ids = frozen['ids']
    if len(ids) != 80 or len(set(ids)) != 80 or ids[:len(current['ids'])] != current['ids']:
        raise ValueError('The 80-request stream or four-request prefix changed')
    for key in ('expert_slots', 'gpu_sample_bytes', 'allocator_bytes', 'smoke_ids', 'native_sha256',
                'predictor', 'shifted_groups', 'shifted_caps', 'full_ids'):
        if current[key] != frozen[key]:
            raise ValueError(f'Incompatible reference configuration for {key}')
    for path in SOURCES[:-1]:
        if sha_file(path) != current['sources'][path.name]:
            raise ValueError(f'The previously measured runtime changed: {path.name}')
    return dict(current, ids=ids, methods=list(METHODS), orders=[list(METHODS)],
                sources={**current['sources'], Path(__file__).name: sha_file(Path(__file__))},
                runtime_measurement_sha256=runtime_sha, cohort_measurement_sha256=cohort_sha,
                measurement_notes=[
                    'Compare the two arms sequentially in one worker on the same 80-request order.',
                    'Both streams reset before their first request and reuse their own cache state across requests.',
                    'Formal timing is unprobed. Two eight-step smoke requests per arm use the previous diagnostic.',
                    'Frozen reference data validates outputs and forecasts, and contributes no times.',
                ])


def verify_reference(item, part, index):
    if part == 'smoke' or index < 4:
        latest.verify_reference(item, part, index)
    if part == 'smoke':
        return
    label = 'demand' if item['method'] == 'demand' else 'shifted'
    archived = read_json(trial.ROOT/'timing/0'/label/f'{index:03d}.json')
    verify_native(item, archived)
    if item['method'] != 'demand':
        expected_bytes = item['decode_steps'] * (8+54) * 4096
        if item['layers'] != archived['layers'] or item['input_d2h_bytes'] != expected_bytes:
            raise ValueError(f'The predicted coverage or D2H payload changed for {item["id"]}')


def worker(job):
    make_worker = rebind(latest.phase.worker_source, ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, budget=budget,
                         verify_reference=verify_reference)
    make_worker()(job)


read_streams = rebind(latest.read_streams, METHODS=METHODS)
report_totals = _derive(latest.report, (
    ('for method, reference in ((METHODS[1], \'demand\'), (METHODS[2], \'demand\'), (METHODS[2], METHODS[1])):',
     "for method, reference in ((METHODS[1], 'demand'),):"),
    ("row = dict(id=item['id'], method=item['method'], round=part,",
     "row = dict(id=item['id'], category=item['category'], decode_steps=item['decode_steps'],\n"
     "                           method=item['method'], round=part,"),
    ("**paired([('all', v) for v in differences], stratified=False)))",
     "**paired([(by_request[0, rid, method]['category'], v)\n"
     "                                              for rid, v in zip(cfg['ids'], differences, strict=True)])))"),
    ("同一 worker，用原四题各跑三轮，每轮轮换三组的方法顺序。完整 decode 关闭逐层探针。",
     "同一 worker，先跑按需 LRU，再跑最新版预取。每组各跑同一批 80 题一次，正式计时关闭逐层探针。"),
    ("原生路由、生成、预测排序、细库摘要及输入回传字节均通过校验。",
     "原生路由、生成、逐层命中计数和回传字节均通过校验，原四题还逐题核对了预测排序及细库摘要。"),
    ("配对区间在每题内平均三轮后按四道题重采样。",
     "配对区间在八个类别内分别按整题重采样，共 2,000 次。"),
), METHODS=METHODS, ORDERS=ORDERS, read_streams=read_streams)


def report(root, cfg):
    outputs = report_totals(root, cfg)
    categories = defaultdict(list)
    for before, after in read_streams(root, 'timing/0', cfg['ids']):
        categories[before['category']].append((before, after))
    rows = []
    for category, pairs in categories.items():
        base = fmean(a['decode_ms_per_token'] for a, _ in pairs)
        combined = fmean(b['decode_ms_per_token'] for _, b in pairs)
        rows.append(dict(category=category, requests=len(pairs), lru_decode_ms_per_token=base,
                         prefetch_decode_ms_per_token=combined, difference_ms_per_token=combined-base,
                         faster_requests=sum(b['decode_ms_per_token'] < a['decode_ms_per_token'] for a, b in pairs)))
    folder = root/'report'
    latest.write_csv(folder/'by_category.csv', rows)
    outputs['report/by_category.csv'] = sha_file(folder/'by_category.csv')
    return outputs


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == latest.ENTRY else arg
            for arg in latest.launch()]


run = _derive(trial.base.control, (
    ("arm='deepseek13g'", "arm='shifted_readback_packed_80'"),
    ("run_stage('deepseek13g'", "run_stage('shifted-readback-packed-80'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
