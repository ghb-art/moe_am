"""Replay the seven-arm 24 GB comparison in the verified 256-slot layout."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import shlex

from paper80_v2.resident import _derive

from . import paper_predictors_shared_80 as prior
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .residual_anchor_report import paired
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.paper_predictors_shared_13g_80'
UNIT = 'moe-five-paper-shared-13g-80-v2'
BASE = Path('/opt/moe/project/data/five_paper_shared_13g_80_v2')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
FORMAT, ARM = prior.latest.FORMAT, prior.ARM
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'five-paper-shared-engine-13g-80'
LIMIT, SLOTS = 13_000_000_000, 256
METHODS = prior.METHODS
budget = rebind(prior.budget, ROOT_BUDGET=rebind(prior.ROOT_BUDGET, BASE=BASE))


def configuration():
    cfg_path = prior.DIRECTORY/'config.json'
    proof_path = prior.DIRECTORY/'measurement.json'
    seal_path = prior.ROOT/'complete.json'
    layout_path = prior.latest.DIRECTORY/'config.json'
    cfg, proof, seal = (read_json(p) for p in (cfg_path, proof_path, seal_path))
    if not proof['passed'] or not seal['passed'] or proof['binding'] != digest(cfg) or seal['requests'] != 80:
        raise ValueError('The previous seven-arm comparison is incomplete')
    checked_outputs(prior.ROOT, seal['files'])
    checked_outputs(Path(__file__).parent, cfg['sources'])
    other = cfg['cases'][prior.FORMAT]
    layout = read_json(layout_path)
    case = layout['cases'][FORMAT]
    if (layout['model_revision'] != cfg['model_revision'] or case['expert_slots'] != SLOTS
            or sum(case['layer_slots'].values()) != SLOTS or case['gpu_sample_bytes'] != LIMIT
            or case['allocator_bytes'] != 11_000_000_000
            or any(case[k] != other[k] for k in ('scope', 'ids', 'rows_sha256', 'reference_sha256', 'smoke_ids'))
            or cfg['orders'] != [list(METHODS), list(METHODS[::-1])]
            or cfg['wait_ids'] != case['ids'][:prior.WAIT_REQUESTS]):
        raise ValueError('The 13 GB expert arena or replay workload differs')
    pinned = {str(p): sha_file(p) for p in (cfg_path, proof_path, seal_path, layout_path)}
    return dict(cfg, cases={FORMAT: case}, frozen_references={**cfg['frozen_references'], **pinned},
                sources={**cfg['sources'], Path(__file__).name: sha_file(Path(__file__))})


suite = rebind(prior.suite, FORMAT=FORMAT, SLOTS=SLOTS, ROOT=ROOT, budget=budget)
worker_run = rebind(prior.worker_run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
                    budget=budget, suite=suite)
worker = rebind(prior.worker, worker_run=worker_run)
load_pass = rebind(prior.load_pass, DIRECTORY=DIRECTORY)


report_13g = _derive(prior.report, (
    ('# 24 GB 下五篇论文', '# 13 GB 下五篇论文'),
    ('895 个分层 LRU 槽', '256 个分层 LRU 槽'),
    ('22 GB PyTorch 分配器上限', '11 GB PyTorch 分配器上限'),
), ROOT=ROOT, DIRECTORY=DIRECTORY, FORMAT=FORMAT, LIMIT=LIMIT, load_pass=load_pass)


def report(cfg):
    files = report_13g(cfg)
    folder = ROOT/'report'
    metrics, summary = folder/'metrics.json', folder/'summary.md'
    here, other = read_json(metrics), read_json(prior.ROOT/'report/metrics.json')
    ids = cfg['cases'][FORMAT]['ids']
    comparison = {}
    for m in METHODS:
        small = load_pass('timing', m, ids)
        large = prior.load_pass('timing', m, ids)
        values = []
        for a, b in zip(small, large, strict=True):
            verify_native(a, b)
            values.append((a['category'], a['decode_ms_per_token'] - b['decode_ms_per_token']))
        comparison[m] = paired(values)
    here['delta_13g_minus_24g'] = comparison
    atomic_json(metrics, here)
    lines = ['', '## 13 GB 与 24 GB 的逐题对照', '',
             '两种预算下分别使用 256 和 895 个分层槽，沿用同一套执行路径与测试顺序。'
             '预算间差值是跨批次实测，每批每组各计时一轮。', '',
             '| 方法 | 13 GB ms/token | 24 GB ms/token | 13 GB 减 24 GB［95% 题间配对区间］ |',
             '|---|---:|---:|---:|']
    for m in METHODS:
        a, b, d = here['means'][m], other['means'][m], comparison[m]
        lines.append(f"| {prior.LABELS[m]} | {a['decode_ms_per_token']:.3f} | {b['decode_ms_per_token']:.3f} | "
                     f"{d['difference']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] |")
    summary.write_text(summary.read_text(encoding='utf-8') + '\n'.join(lines) + '\n', encoding='utf-8')
    return {**files, **{str(p.relative_to(ROOT)): sha_file(p) for p in (metrics, summary)}}


publish = rebind(prior.publish, ROOT=ROOT)
launch = rebind(prior.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = rebind(prior.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE, FORMAT=FORMAT,
             configuration=configuration, budget=budget, launch=launch, run_stage=run_stage,
             publish=publish, report=report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        cfg = configuration()
        print(digest(cfg), cfg['timing_runs'], cfg['wait_runs'], budget(128 << 20))
    elif args.action == 'worker':
        worker(args.job)
    else:
        run()
