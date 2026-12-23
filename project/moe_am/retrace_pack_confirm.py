"""Confirm the frozen packed-history path on independent WildChat prompts."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
import fcntl
from pathlib import Path
import shlex
import shutil
from statistics import quantiles
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import retrace_review_80 as review
from . import retrace_review_report as results
from .common import atomic_json, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper1600_report import paired_system
from .wildchat_oneahead_data import read_rows


PREVIOUS = review.ROOT
ROOT = PREVIOUS.with_name('deepseek_retrace_pack_holdout80_v1')
EXECUTION = review.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-retrace-pack-holdout80-20261213-v1'
ENTRY = 'moe_am.retrace_pack_confirm'
ARMS = ('demand', 'probability', 'packed')
SOURCES = (*review.SOURCES, 'retrace_pack_holdout.py', Path(__file__).name)
launch = rebind(review.launch, ENTRY=ENTRY, UNIT=UNIT)


def cohort(policy):
    if policy != 'timing':
        raise ValueError('This confirmation uses only formal timing runs')
    proof = read_json(ROOT / 'inputs/cohort.json')
    inputs = ROOT / 'inputs/holdout.jsonl'
    fingerprint = sha_file(inputs)
    rows = read_rows(inputs)
    if fingerprint != proof['frozen']['sha256'] or len(rows) != 80:
        raise ValueError('The frozen 80-request holdout differs')
    return rows, dict(path=str(inputs), rows_sha256=fingerprint,
                      order_sha256=review.QUEUE.order_sha256([row['id'] for row in rows]))


def schedule():
    return [(f'r{iteration}-{arm}', arm, 'timing', iteration)
            for iteration in range(len(ARMS))
            for arm in ARMS[iteration:] + ARMS[:iteration]]


@contextmanager
def study():
    with patch.multiple(review, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY,
                        cohort=cohort, schedule=schedule):
        yield


class Requests(review.Requests):
    # A new prompt may reach EOS within the eight-step smoke. The replayed
    # generation and native fingerprints still have to match its demand run.
    smoke = _derive(review.Requests.smoke, (
        ("        if item['decode_steps'] != 8:",
         "        if not 0 <= item['decode_steps'] <= 8:"),
        ('Expected eight real decode steps per smoke input',
         'Smoke emitted more than eight decode steps'),
    ))


def configuration():
    seal = read_json(PREVIOUS / 'complete.json')
    if not seal['passed']:
        raise ValueError('The previous 80-question review is not complete')
    review.QUEUE.checked_outputs(PREVIOUS, seal['files'])
    native = read_json(PREVIOUS / 'native.json')
    formal = native['builds']['formal']
    if (not native['passed'] or sha_file(Path(formal['path'])) != formal['sha256']
            or sha_file(Path(formal['manifest'])) != formal['manifest_sha256']):
        raise ValueError('The previously measured native cache binary changed')
    _, inputs = cohort('timing')
    return dict(previous_review_sha256=sha_file(PREVIOUS/'complete.json'),
                input_proof_sha256=sha_file(ROOT/'inputs/cohort.json'),
                inputs=inputs, sources={name: sha_file(review.SOURCE / name) for name in SOURCES},
                schedule=[list(row) for row in schedule()], native=native,
                budget=review.budget())


def report():
    groups, files = defaultdict(dict), []
    for label, arm, policy, iteration in schedule():
        accepted = results.accepted(label, policy)
        if accepted is None:
            continue
        groups[arm][iteration] = accepted[0]
        files.append(ROOT / 'owners' / (label + '.json'))
    methods = {}
    for arm, rounds in groups.items():
        means = results.average_rounds(list(rounds.values()))
        methods[arm] = dict(results.aggregate(list(rounds.values())),
            service_p95_ms=quantiles([row['service_ms'] for row in means],
                                     n=100, method='inclusive')[94])
    comparisons = {}
    for left, right in (('probability','packed'), ('demand','packed'), ('demand','probability')):
        common = sorted(groups.get(left, {}).keys() & groups.get(right, {}).keys())
        if not common:
            continue
        a = results.average_rounds([groups[left][iteration] for iteration in common])
        b = results.average_rounds([groups[right][iteration] for iteration in common])
        comparisons[f'{left} to {right}'] = dict(rounds=common,
            **{key: paired_system(a, b, key, block_size=5) for key in (
                'decode_ms_per_token', 'service_ms', 'decode_total_copies')})

    output = ROOT / 'report'
    output.mkdir(exist_ok=True)
    metrics = output / 'metrics.json'
    atomic_json(metrics, dict(methods=methods, paired=comparisons))
    lines = [
        '# 单缓冲打包回传的 80 题独立复测', '',
        'DeepSeek-V2-Lite，13 GB，428 槽。三组共用固定请求顺序、原生模型和专家缓存容量。',
        '每组各三轮并轮换执行顺序。打包组沿用上一轮的单缓冲历史回传，预测和缓存参数固定。', '',
        '| 配置 | 已封存轮数 | Decode ms/Token | 服务秒/题 | 服务 P95 秒 | Recall@6 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for arm, row in methods.items():
        recall = '—' if row['recall'] is None else f"{row['recall']:.2f}%"
        lines.append(f"| {arm} | {row['rounds']} | {row['decode_ms_per_token']:.3f} | "
                     f"{row['service_ms']/1000:.3f} | {row['service_p95_ms']/1000:.3f} | {recall} |")
    lines += ['', '| 对照 | 同轮次数 | 后组减前组 ms/Token | 95% 配对区间 |', '|---|---:|---:|---:|']
    for name, row in comparisons.items():
        d = row['decode_ms_per_token']
        lines.append(f"| {name} | {len(row['rounds'])} | {d['difference']:+.3f} | "
                     f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] |")
    summary = output / 'summary.md'
    pending = summary.with_suffix('.tmp')
    pending.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    pending.replace(summary)
    files.extend((metrics, summary, ROOT/'config.json', ROOT/'inputs/cohort.json',
                  ROOT/'inputs/holdout.jsonl', ROOT/'REPRODUCE.txt'))
    return {str(path.relative_to(ROOT)): sha_file(path) for path in files}


def run():
    review.QUEUE.require_controller_limits()
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = ROOT / 'complete.json'
        if complete.exists():
            review.QUEUE.checked_outputs(ROOT, read_json(complete)['files'])
            return
        try:
            review.budget(32 << 20)
            cfg = configuration()
            cfg.pop('budget')  # Free space is checked afresh on every attempt.
            review.previous.freeze(ROOT/'config.json', cfg)
            review.previous.freeze(ROOT/'native.json', cfg['native'])
            snapshot = EXECUTION / 'source'
            snapshot.mkdir(exist_ok=True)
            for name in SOURCES:
                if not (snapshot / name).exists():
                    shutil.copyfile(review.SOURCE / name, snapshot / name)
            review.QUEUE.checked_outputs(snapshot, cfg['sources'])
            (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
            for label, arm, policy, iteration in schedule():
                spec = review.config(arm, policy, cfg['sources'], None)
                spec['reference_files'][str(ROOT/'inputs/cohort.json')] = cfg['input_proof_sha256']
                review.run_stage(label, arm, policy, iteration, spec)
                report()
            atomic_json(complete, dict(passed=True, files=report(), at=now()))
            review.progress('complete', cases=len(schedule()))
        except Exception as error:
            review.progress('interrupted', error=repr(error))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'engine', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    with study():
        if args.action == 'launch':
            subprocess.run(launch(), check=True)
        elif args.action == 'run':
            run()
        elif args.action == 'audit':
            cfg = configuration()
            print(dict(ready=True, requests=len(cohort('timing')[0]), cases=len(cfg['schedule']),
                       input_sha256=cfg['inputs']['rows_sha256'], budget=cfg['budget']))
        elif args.action == 'report':
            report()
        elif args.action == 'status':
            path = ROOT / 'status.json'
            print(dict(state=read_json(path) if path.exists() else None,
                       sealed=len(tuple((ROOT/'owners').glob('*.json'))), scheduled=len(schedule())))
        else:
            job = read_json(args.job)
            with review.workspace(job):
                action = review.worker if args.action == 'worker' else review.engine
                rebind(action, Requests=Requests)(args.job)


if __name__ == '__main__':
    main()
