"""Run the CPU history-bank studies after the frozen 1,600-prompt weight trial."""
from __future__ import annotations

import argparse
import csv
import fcntl
import importlib
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

from .common import atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as project_budget

PROJECT = Path(__file__).resolve().parents[1]
DATA = Path('/opt/moe/data')
NAME = 'deepseek_history_bank_design_v1'
ROOT = DATA/'results'/NAME
EXECUTION = DATA/'execution'/NAME
UPSTREAM = DATA/'results/deepseek_wildchat1600_weight_pair_v1'
PROTOCOL = PROJECT/'docs/history_bank_validation.md'
STAGES = {
    'attribution': 'history_bank_attribution',
    'development': 'history_bank_dev_ablation',
    'random_selection': 'history_bank_random',
}


def budget(extra=0):
    result = project_budget(extra, root=ROOT, execution=EXECUTION)
    if result['new_bytes'] + extra > 64 << 20:
        raise RuntimeError('History-bank review exceeds its 64 MiB output allowance')
    return result


def completed_weight_report(directory):
    owner = directory/'report_owner.json'
    if not owner.exists():
        return None
    report = directory/'report.json'
    digest = read_json(owner)['report_sha256']
    if sha_file(report) != digest:
        raise ValueError('Weight report differs from the controller receipt')
    record = read_json(report)
    for key in ('quality.csv', 'paired.json', 'summary.md'):
        if sha_file(directory/key) != record['files'][key]:
            raise ValueError(f'Weight report file changed: {key}')
    return digest


def code_identity():
    paths = [PROTOCOL, Path(__file__)]
    paths.extend(PROJECT/'moe_am'/f'{module}.py' for module in STAGES.values())
    return {str(path.relative_to(PROJECT)): sha_file(path) for path in paths}


def file_list(directory):
    return {str(path.relative_to(directory)): sha_file(path)
            for path in sorted(directory.rglob('*')) if path.is_file()}


def verify(directory, stage, binding):
    receipt = read_json(directory/'receipt.json')
    if receipt['stage'] != stage or receipt['binding'] != binding:
        raise ValueError(f'{stage} receipt belongs to another study')
    for name, digest in receipt['files'].items():
        if sha_file(directory/name) != digest:
            raise ValueError(f'{stage} output changed: {name}')
    if 'RESULTS.zh.md' not in receipt['files']:
        raise ValueError(f'{stage} did not return its results')


def worker(stage, lease):
    if not lease or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('A CPU-only worker and an active lease are required')
    binding = read_json(ROOT/'config.json')
    if (completed_weight_report(UPSTREAM) != binding['weight_report_sha256']
            or code_identity() != binding['source_sha256']):
        raise ValueError('A bound input or source file changed')
    path = ROOT/stage
    if path.exists():
        verify(path, stage, binding)
        return
    # Throttle expensive filesystem accounting, retaining revocation checks in
    # the tight traversal loops. CPU container admission also watches the lease.
    next_lease, next_budget = 0., 0.
    def guard():
        nonlocal next_lease, next_budget
        moment = time.monotonic()
        if moment >= next_lease:
            check_lease(lease)
            next_lease = moment + .25
        if moment >= next_budget:
            budget(2 << 20)
            next_budget = moment + 60.

    guard()
    module = importlib.import_module('.' + STAGES[stage], __package__)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f'.{stage}-', dir=ROOT) as tmp:
        output = Path(tmp)/'output'
        output.mkdir()
        module.run(output, guard)
        guard()
        files = file_list(output)
        if 'RESULTS.zh.md' not in files:
            raise ValueError(f'Missing {stage} report')
        atomic_json(output/'receipt.json', dict(stage=stage, binding=binding,
                    files=files, wall_seconds=time.monotonic()-started))
        output.rename(path)


def assemble():
    dev = read_json(ROOT/'development/summary.json')
    random_arms = read_json(ROOT/'random_selection/complete.json')['contrasts']
    with (ROOT/'attribution/request_equal_sources.csv').open() as stream:
        shares = {r['source']: float(r['source_share']) for r in csv.DictReader(stream)
                  if r['scope']=='main' and r['layers']=='layers2_26'}
    with (UPSTREAM/'quality.csv').open() as stream:
        baseline = next(r for r in csv.DictReader(stream) if r['scope']=='main'
                        and r['span']=='layers2_26' and r['method']=='50:50')
    with (ROOT/'attribution/request_equal_sources.csv').open() as stream:
        actual = [r for r in csv.DictReader(stream) if r['scope']=='main' and r['layers']=='layers2_26']
    for metric,field in [('recall','contribution_to_observed_recall'),('exact','contribution_to_observed_exact_match')]:
        if abs(sum(float(r[field]) for r in actual) - float(baseline[metric])) > 1e-12:
            raise ValueError('Winner attribution did not reconcile to the paired trial')
    text = ['# DeepSeek 固定粗库与近期细库验证', '',
            '三项验证使用冻结的 50:50 检索权重。1,600 题用于描述原系统如何选行，'
            '80 道开发题用于实际改变库内容、比较同一预测事件的结果。主表取第 2–26 层、排除第一个 decode。', '',
            '## 每个设计带来的实测差值', '',
            '| 开发集的配对比较 | Recall@6 差值，百分点 [95% 区间] | 完整 Top-6 差值，百分点 [95% 区间] |',
            '|---|---:|---:|']
    def effect(value, lower, upper):
        return f'{value*100:+.3f} [{lower*100:+.3f}, {upper*100:+.3f}]'
    labels = {'coarse1000': '在粗库上加入细库', 'fine64':'在细库上加入粗库',
              'reset_each_request':'跨请求保留细库', 'coarse936_fine64':'同预算用 64 个动态记录替换 64 个固定代表'}
    for before, after in [('coarse1000','combined'), ('fine64','combined'),
                          ('reset_each_request','combined'), ('coarse1000','coarse936_fine64')]:
        pairs = {r['metric']:r for r in dev['primary_contrasts']
                 if r['candidate']==after and r['baseline']==before}
        cells = [labels[after if after=='coarse936_fine64' else before]]
        for metric in ('recall_at_6','exact_match'):
            r = pairs[metric]
            cells.append(effect(r['delta'],r['lo'],r['hi']))
        text.append('| ' + ' | '.join(cells) + ' |')
    for arm in sorted({r['method'] for r in random_arms}):
        pairs = {r['metric']: r for r in random_arms if r['scope']=='main' and r['method']==arm}
        cells = [f"覆盖增益选点减分层随机，种子 {arm.split('_')[-1]}"]
        for metric in ('recall_at_6','exact_match'):
            r = pairs[metric]
            cells.append(effect(r['difference'], *r['ci95']))
        text.append('| ' + ' | '.join(cells) + ' |')
    text.extend(['',f"1,600 题原系统的固定代表获选比例为 {shares['coarse']:.2%}，"
                 f"同题历史为 {shares['same_request']:.2%}，同类前题为 {shares['previous_same_category']:.2%}，"
                 f"异类前题为 {shares['previous_other_category']:.2%}，整体回退为 {shares['fallback']:.2%}。"
                 '该分解与原始系统的请求等权 Recall 和完整命中已对账。', '',
                 '## 数据表和阶段结果', ''])
    for stage in STAGES:
        path = ROOT/stage/'RESULTS.zh.md'
        # Preserve working links from each subreport at its original location.
        text.extend([f'[{path.read_text().splitlines()[0].lstrip("# ")}]({stage}/RESULTS.zh.md)', ''])
    text.extend(['## 解释范围', '',
                 '细库贡献看双库减仅粗库；粗库贡献看双库减仅细库；跨请求贡献看双库减每题重置细库。'
                 '来源统计给出这些机制出现的阶段与频率。开发题上各对照的质量差值与区间见分项报告。',
                 '', '随机粗库对照固定来源池、类别计数和条数，只在共同具有原始值的物理第 2–26 层比较。'
                 '三个固定种子反映抽样波动，各种子共享同一组验证题。',
                 '', '真实模型的耗时仍以已有同轮系统测量为准。'
                 '[1,600 题与重复流的端到端对照](../deepseek_paper_wildchat1600_v1/system/main_repeat_summary/summary.md)', ''])
    (ROOT/'summary.md').write_text('\n'.join(text))


def run():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        sources = code_identity()
        def state(phase, **more):
            atomic_json(ROOT/'status.json', dict(phase=phase, updated=now(), **more))
        try:
            state('waiting_for_weight_report', prerequisite=str(UPSTREAM/'report_owner.json'))
            weight = completed_weight_report(UPSTREAM)
            while weight is None:
                time.sleep(45)
                weight = completed_weight_report(UPSTREAM)
            binding = dict(weight_report_sha256=weight, source_sha256=sources,
                           attention_weight=0.5, coarse_capacity=1000, fine_capacity=64)
            cfg = ROOT/'config.json'
            if cfg.exists() and read_json(cfg) != binding:
                raise ValueError('A previous run used a different configuration')
            budget(16 << 20)
            atomic_json(cfg, binding)
            with patch.object(runtime,'ROOT',ROOT), patch.object(runtime,'EXECUTION',EXECUTION), patch.object(runtime,'budget',budget):
                for stage in STAGES:
                    state(stage)
                    owner = ROOT/f'{stage}_owner.json'
                    if not owner.exists():
                        def command(lease):
                            return ['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                                    'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-B',
                                    '-m','moe_am.history_bank_review','worker','--stage',stage,'--lease',lease]
                        attempt = runtime.run_cpu(command, label='history-bank-'+stage.replace('_','-'))
                        verify(ROOT/stage, stage, binding)
                        atomic_json(owner, dict(attempt=str(attempt),sha256=sha_file(ROOT/stage/'receipt.json')))
                    else:
                        if sha_file(ROOT/stage/'receipt.json') != read_json(owner)['sha256']:
                            raise ValueError(f'{stage} owner receipt changed')
                        verify(ROOT/stage, stage, binding)
            assemble()
            atomic_json(ROOT/'complete.json', dict(stages={k:sha_file(ROOT/k/'receipt.json') for k in STAGES},
                        summary_sha256=sha_file(ROOT/'summary.md'), completed_at=now()))
            state('complete')
        except Exception as exc:
            state('interrupted', detail=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run','worker','status'))
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--lease')
    args = parser.parse_args()
    if args.mode == 'run':
        run()
    elif args.mode == 'worker':
        worker(args.stage, args.lease)
    else:
        path = ROOT/'status.json'
        print(read_json(path) if path.exists() else 'unstarted')


if __name__ == '__main__':
    main()
