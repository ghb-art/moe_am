"""Four paired arms comparing the two single-layer gain definitions on eight requests."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import shlex

from paper80_v2.resident import _derive

from . import single_layer_gain_trial as previous
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.single_layer_gain_majority_trial'
UNIT = 'moe-single-layer-gain-majority-13g-8-v1'
BASE = Path('/opt/moe/project/data/single_layer_gain_majority_8_v1')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
ARM, FORMAT = previous.ARM, previous.FORMAT
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'single-layer-gain-majority'
MAJORITY = 'gain50'
METHODS = (*previous.METHODS, MAJORITY)
ORDERS = (METHODS, METHODS[::-1])
LABELS = {**previous.LABELS, 'gain': '保守收益 Top8', MAJORITY: '命中计完整收益 Top8'}
SOURCES = (*previous.SOURCES, 'single_layer_gain_majority.py', 'single_layer_gain_majority_trial.py')

budget = rebind(previous.budget, BASE=BASE)
_configuration = rebind(previous.configuration, METHODS=METHODS, ORDERS=ORDERS, LABELS=LABELS, SOURCES=SOURCES)


def configuration():
    cfg = _configuration()
    completed = previous.ROOT/'complete.json'
    if completed.exists():
        if not read_json(completed)['passed']:
            raise ValueError('The preceding paired run failed its output check')
        checked_outputs(previous.ROOT, read_json(completed)['files'])
        reference = {str(completed): sha_file(completed)}
    else:
        # A completed and archived first round retains all 24 paired requests,
        # even when the second round gave the GPU back to another workload.
        archive = previous.BASE/'archived/ecf-single-layer-gain_20261201T172913_30ab3af1'
        manifest = read_json(archive/'manifest.json')
        checked_outputs(archive, manifest['files'])
        archive_data = archive/'results'/FORMAT/ARM
        ids = cfg['cases'][FORMAT]['ids']
        runs, reference = {}, {str(archive/'manifest.json'): sha_file(archive/'manifest.json')}
        for arm in previous.METHODS:
            paths = [archive_data/'timing/0'/arm/f'{i:03d}.json' for i in range(len(ids))]
            runs[arm] = [read_json(path) for path in paths]
            if [row['id'] for row in runs[arm]] != ids:
                raise ValueError('Archived round differs from the paired eight requests')
            for path in paths:
                reference[str(path)] = manifest['files'][str(path.relative_to(archive))]
        previous.check_pair(runs)
    return dict(cfg, frozen_references={**cfg['frozen_references'], **reference},
                gain_formulas={'gain': 'p*min(R,C)-(1-p)*max(0,C-R)',
                               MAJORITY: 'p*C-(1-p)*max(0,C-R)'},
                model_copy_ns=700_000)


def check_pair(runs):
    previous.check_pair(runs)
    previous.check_pair(dict(runs, gain=runs[MAJORITY]))
    for conservative, majority in zip(runs['gain'], runs[MAJORITY], strict=True):
        for key in ('top8_hits', 'top8_actual'):
            if conservative['scheduling'][key] != majority['scheduling'][key]:
                raise ValueError('Top-eight forecast coverage changed across scoring rules')


def pass_receipt(folder, phase, method):
    return folder/'passes'/phase/(method+'.json')


def load_pass(folder, phase, method, rows, binding, files):
    receipt = pass_receipt(folder, phase, method)
    if not receipt.exists():
        return None
    saved = read_json(receipt)
    ids = [row['id'] for row in rows]
    paths = [f'{phase}/{method}/{i:03d}.json' for i in range(len(ids))]
    if (saved['binding'] != binding or saved['phase'] != phase or saved['method'] != method
            or saved['ids'] != ids or set(saved['files']) != set(paths) or len(ids) != 8):
        raise ValueError('Cannot restore a pass with different data or bindings')
    checked_outputs(folder, saved['files'])
    records = [read_json(folder/p) for p in paths]
    if [r['id'] for r in records] != ids or any(r['method'] != method for r in records):
        raise ValueError('The scheduled eight requests differ from the recorded pass')
    files.update(saved['files'])
    files[str(receipt.relative_to(folder))] = sha_file(receipt)
    return records


def save_pass(folder, phase, method, rows, binding, files, attempt, sampler):
    receipt = pass_receipt(folder, phase, method)
    paths = [f'{phase}/{method}/{i:03d}.json' for i in range(len(rows))]
    records = {p: files[p] for p in paths}
    checked_outputs(folder, records)
    atomic_json(receipt, dict(binding=binding, phase=phase, method=method,
                             ids=[row['id'] for row in rows], files=records,
                             attempt=attempt, peak_sample_bytes=sampler.max_device_used_bytes, at=now()))
    files[str(receipt.relative_to(folder))] = sha_file(receipt)


experiment = _derive(previous.experiment, (
    ('fresh, files, folder, guard, sampler):', 'fresh, files, folder, guard, sampler, *, attempt):'),
    ('from . import paper1600_system_worker, single_layer_gain_policy',
     'from . import paper1600_system_worker, single_layer_gain_policy, single_layer_gain_majority'),
    ('    counts = Counter()', '    counts = Counter()\n    binding = digest(cfg)'),
    ('        for method in order:\n            predictor, _ = fresh()',
     '        for method in order:\n'
     '            resumed = None if smoke else load_pass(folder, phase, method, rows, binding, files)\n'
     '            if resumed is not None:\n'
     '                runs[method] = resumed\n'
     '                counts[phase] += len(resumed)\n'
     '                print(phase, method, "verified complete pass", flush=True)\n'
     '                continue\n'
     '            predictor, _ = fresh()'),
    ('if method == GAIN:\n                    item = single_layer_gain_policy.measure_case(',
     'if method in (GAIN, MAJORITY):\n'
     '                    use = single_layer_gain_majority if method == MAJORITY else single_layer_gain_policy\n'
     '                    item = use.measure_case('),
    ('            print(phase, method, len(rows), flush=True)',
     '            if not smoke:\n'
     '                guard()\n'
     '                sampler()\n'
     '                save_pass(folder, phase, method, rows, binding, files, attempt, sampler)\n'
     '            print(phase, method, len(rows), flush=True)'),
), ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, MAJORITY=MAJORITY, check_pair=check_pair,
   load_pass=load_pass, save_pass=save_pass)

ALGORITHM = [
    '每个分组预测一次，为每个目标层保留同一专家分数向量的前八名。调度器先处理最近的待预取层，将尚缺的专家按校准后的命中概率 p 排序。每次只提交一名专家，按需搬运优先，按需完成后重新评估后续候选。已提交的整笔 DMA 会传完。',
    'R 是该层预计剩余时间，最低取零。时间窗口取此前最多三个 token 的真实 ID 到达时间减去预测发布时间的中位数，再扣掉本次预测发布后已用时间。没有历史时使用该层的冷启动窗口。C = 0.70 ms 是复制耗时的建模参数。',
    '保守收益使用 G = p·min(R,C) − (1−p)·max(0,C−R)。完整收益使用 G = p·C − (1−p)·max(0,C−R)。两组均要求 G > 0，首次不满足即停掉该层后续候选。完整收益组在 p > 0.5 时可继续尝试直至真实 gate 截止，p = 0.5 且 R = 0 时停下。',
]

_report = _derive(previous.report, (
    ("row['category'], row[GAIN]['decode_ms_per_token']", "row['category'], row[MAJORITY]['decode_ms_per_token']"),
    ('for m in METHODS if m != GAIN', 'for m in METHODS if m != MAJORITY'),
    ('for item in batch[GAIN]:', 'for item in batch[MAJORITY]:'),
    ("lines = ['# 单层 Top8 按需优先调度', '',", "lines = ['# 单层 Top8 两种收益公式的八题对照', '', *ALGORITHM, '',"),
    ("'| 新策略减去对照 |", "'| 完整收益 Top8 减去对照 |"),
    ('三组生成 token、停止原因、原生专家路由一致，两组预取的原始 Top6 预测序列和细库状态一致。',
     '四组生成 token、停止原因、原生专家路由一致。三组预取的原始 Top6 预测序列和细库状态一致，两种 Top8 策略的候选覆盖率也一致。'),
), DIRECTORY=DIRECTORY, ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, LABELS=LABELS,
   MAJORITY=MAJORITY, ALGORITHM=ALGORITHM, check_pair=check_pair)


def report(cfg):
    files = _report(cfg)
    passes = [read_json(pass_receipt(DIRECTORY, f'timing/{index}', method))
              for index, order in enumerate(ORDERS) for method in order]
    attempts = {p['attempt'] for p in passes}
    summary = ROOT/'report/summary.md'
    with summary.open('a', encoding='utf-8') as output:
        output.write(f'\n8 个正式计时批次共来自 {len(attempts)} 次 GPU 执行。遇到资源抢占时，'
                     '每个有 8 条完整记录且通过 SHA256 校验的批次可单独恢复。\n')
    metrics_path = ROOT/'report/metrics.json'
    metrics = read_json(metrics_path)
    metrics.update(pass_attempts=[{key: item[key] for key in ('phase', 'method', 'attempt', 'peak_sample_bytes')}
                                  for item in passes],
                   peak_sample_bytes=max(metrics['peak_sample_bytes'], *(p['peak_sample_bytes'] for p in passes)))
    atomic_json(metrics_path, metrics)
    files.update({str(path.relative_to(ROOT)): sha_file(path) for path in (metrics_path, summary)})
    return files

publish = rebind(previous.publish, ROOT=ROOT)
launch = rebind(previous.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = rebind(previous.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
             configuration=configuration, budget=budget, launch=launch, run_stage=run_stage,
             publish=publish, report=report)


def worker(job):
    nonce = read_json(job)['attempt_nonce']
    previous.original.rebind(previous.original.worker_factory(), ROOT=ROOT, DIRECTORY=DIRECTORY,
                             EXECUTION=EXECUTION, budget=budget,
                             experiment=partial(experiment, attempt=nonce))(job)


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
