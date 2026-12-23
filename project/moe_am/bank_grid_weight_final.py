"""Paired capacity verification using the locked WildChat retrieval weight."""
from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import bank_refinement_full as base
from . import bank_refinement_report as reports
from . import history_bank_capacity as capacity
from . import paper1600_stream as stream, paper_wildchat_stats as stats
from . import wildchat_weight_1600 as archive_pair, wildchat_weight_completion as native
from .common import atomic_json, check_lease, read_json, sha_file
from .history_bank_review import completed_weight_report
from .wildchat_weight_completion_report import SCOPES, write_csv

ROLES = reports.ROLES


def locked_percent(root, choice):
    from .grid40_weight_choice import read_weight
    selected = read_weight(root)
    percent = selected['attention_percent']
    if (type(percent) is not int or percent not in native.ALL or choice['attention_percent'] != percent
            or choice['weight'] != [percent/100, (100-percent)/100]
            or choice['weight_lock_sha256'] != sha_file(root/'weight_choice.json')):
        raise ValueError('Final capacity does not use the retrieval weight locked for screening')
    return percent, selected['report_sha256']


def counts_from_archive(record, row, index, steps, percent):
    if type(percent) is not int or percent not in native.ALL:
        raise ValueError('Unknown archived retrieval weight')
    if (record['request_id'] != row['id'] or record['category'] != row['category']
            or record['decode_steps'] != steps or type(steps) is not int or not 0 <= steps <= 64):
        raise ValueError(f'Archived request identity or decode length differs for {row["id"]}')
    if percent in native.NEW:
        if (record['native_labels_verified'] != 26*steps or
                record['original_50_reference_checked'] is not (index < 2) or
                set(record['counts']) != {str(k) for k in native.NEW}):
            raise ValueError('Archived weighted stream verification differs')
        selected = record['counts'][str(percent)]
    else:
        if record['original_trace_reproduced'] is not True or record['original_events_checked'] != 26*steps:
            raise ValueError('Archived pair stream verification differs')
        fields = (0, 1, 3, 5) if percent == 50 else (0, 2, 4, 6)
        selected = [[[v[i] for i in fields] for v in phase] for phase in record['counts']]
    validate_counts(selected, steps)
    return selected


def validate_counts(counts, steps):
    if type(steps) is not int or not 0 <= steps <= 64 or len(counts) != len(SCOPES):
        raise ValueError('Invalid request length or missing first/main decode panel')
    for den, layers in zip((max(0, steps-1), int(steps > 0)), counts, strict=True):
        if len(layers) != 26:
            raise ValueError('Expected all 26 physical MoE layers')
        for item in layers:
            if len(item) != 4 or any(type(k) is not int for k in item):
                raise ValueError('Expected four integer router counts')
            n, hits, exact, fallback = item
            if (n != den or not 0 <= fallback <= n or
                    not 0 <= exact <= n or not 6*exact <= hits <= 6*exact + 5*(n-exact)):
                raise ValueError('Inconsistent archived Top-6/count denominator')


class ArchivedBaseline:
    """Authenticate the source run and lazily open one sealed block at a time."""
    def __init__(self, rows, original, percent, weight_report_sha):
        aggregate = native.ROOT
        if completed_weight_report(aggregate) != weight_report_sha:
            raise ValueError('Retrieval weight was chosen on another report')
        combined = read_json(aggregate/'report.json')['binding']
        if combined['original'] != original:
            raise ValueError('Five-weight report has a different original stream')
        if percent in native.NEW:
            self.directory = aggregate
            expected = combined
            worker_sha = read_json(aggregate/'gpu_owner.json')['worker_sha256']
        else:
            self.directory = archive_pair.ROOT
            expected = original
            worker_sha = combined['existing_pair_worker_sha256']
        if worker_sha != sha_file(self.directory/'worker_complete.json'):
            raise ValueError('Source worker receipt changed')
        source = read_json(self.directory/'worker_complete.json')
        self.identity = stream._identity('local', rows, expected)
        if (source['binding'] != expected or source['stream']['identity'] != self.identity
                or source['stream']['completed'] != len(rows) or len(rows) != native.TOTAL
                or source['stream']['blocks'] != len(rows)//stream.BLOCK_SIZE):
            raise ValueError('Same-weight source worker has an incomplete or different stream')
        self.rows, self.percent = rows, percent
        self.start = None

    def read(self, index, steps):
        start = (index//stream.BLOCK_SIZE)*stream.BLOCK_SIZE
        end = start+stream.BLOCK_SIZE
        folder = self.directory/'stream'/f'block-{start:04d}-{end:04d}'
        if self.start != start:
            if stream._read_completed(folder,self.identity,start,self.rows[start:end]) is None:
                raise ValueError(f'Missing reference block {folder}')
            self.start = start
        record = read_json(folder/'requests'/f'{index:04d}.json')
        return counts_from_archive(record,self.rows[index],index,steps,self.percent)


def use_weight(history, percent):
    if type(percent) is not int or percent not in native.ALL:
        raise ValueError('Unsupported retrieval weight')
    if percent != 50:
        native.set_weight(history, percent)


def run_worker(root, execution, choice, *, lease):
    import torch
    from . import capacity_grid_bank, paper1600_checkpoint as checkpoint
    from .coarse1000_layer1_eval import Predictor26, replay_request
    from .coarse_replay import context
    from .paper1600_local import StreamHistory26
    from .paper1600_sealed_bank import load_banks
    from .paper_wildchat_supervisor import budget as project_budget

    root = Path(root)
    guard = lambda: check_lease(lease)
    budget = lambda extra=0: project_budget(extra, root=root, execution=execution)
    archive_pair.require(lease and torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1,
                         'Native worker requires the fixed runtime, lease and one computation thread')
    guard()
    arm = base.locked_arm(root, choice)
    percent, report_sha = locked_percent(root, choice)
    folder = root/'full1600'
    folder.mkdir(exist_ok=True)
    job, rows, metadata_sha, commits, original = archive_pair.source()
    archive = ArchivedBaseline(rows, original, percent, report_sha)
    selected = capacity.previous.SELECTION
    archive_pair.require(sha_file(selected) == original['coarse_selection_sha256'], 'Original coarse bank changed')
    binding = dict(choice=arm.name, choice_sha256=sha_file(root/'choice.json'),
                   implementation_sha256=sha_file(__file__), original=original, policy='lru', stride=1,
                   weight=choice['weight'], attention_percent=percent, weight_lock_sha256=choice['weight_lock_sha256'],
                   reference_report_sha256=report_sha, reference_stream_identity=archive.identity)
    if arm.coarse == 1024:
        binding['extension'] = capacity_grid_bank.extension_bindings(root)
    with load_banks(guard=guard,budget=budget) as (banks,*_):
        arrays, coords, audit = banks['candidate']
        archive_pair.require(audit['selection_sha256'] == original['coarse_selection_sha256'], 'Training bank differs')
        bank = capacity_grid_bank.prefix_bank(root, arrays, coords, read_json(selected)['representatives'],
                                              arm.coarse, guard=guard)
        tested = (*coords, *bank[1])
        archive_pair.require(len(bank[1]) == arm.coarse and
                    not ({r['id'] for r in rows} & {r['request_id'] for r in tested}) and
                    not ({r['document_group'] for r in rows} & {r['document_group'] for r in tested}),
                    'Incorrect bank size or training/evaluation overlap')
        state = capacity.make_state(bank, arm)
        state.bindings.update(model_revision=job['model_revision'],
                 source_revision=read_json(archive_pair.OLD/'config.json')['dataset_revision'],
                 coarse_sha256=audit['selection_sha256'], choice_sha256=binding['choice_sha256'])
        params = context(job['model_path'])
        candidate = SimpleNamespace(state=state, completed_requests={}, _request=None,
                                    predictor=Predictor26(state,*params))
        control = StreamHistory26(arrays, coords, params, lease=lease)
        for hist in (control,candidate):
            use_weight(hist,percent)

        with patch.object(native, 'ROOT', folder), native.native_capture(torch, job, rows, lease, guard) as (capture,engine):
            def score_one(row,index):
                old, truth = archive_pair.reference(row,index,metadata_sha,commits)
                captured = capture(row)
                n = captured['decode_steps']
                archive_pair.require((captured['generated_token_ids'], captured['stop_reason']) ==
                    (old['generated_token_ids'], old['stop_reason']) and len(truth) == n*26 and
                    captured['route_checks'] == n*26 and captured['residual_checks'] == n*54 and
                    len(captured['cache_checks']) == n+1, f'Native output changed at {row["id"]}')
                archived = archive.read(index,n)

                def replay(history):
                    if row['id'] in history.completed_requests:
                        raise ValueError('Completed request cannot reenter the fine bank')
                    run = replay_request(history.state,history.predictor,row,captured['trace'],
                                         captured['supplement'],guard=guard)
                    history.completed_requests[row['id']] = n
                    return run['events']

                if index < 2:
                    events = replay(control)
                    if percent == 50 and any(any(a[k] != b[k] for k in archive_pair.FIELDS)
                            for a,b in zip(events,truth,strict=True)):
                        raise ValueError('50:50 first two requests differ from native event archive')
                    if native.count_scores(events,truth) != archived:
                        raise ValueError(f'Same-weight 1000+64 counts differ for {row["id"]}')
                return dict(request_id=row['id'],category=row['category'],decode_steps=n,
                            native_labels_verified=len(truth), same_weight_replayed=index < 2,
                            reference_attention_percent=percent,
                            counts=dict(candidate=native.count_scores(replay(candidate),truth), baseline=archived))

            def write(directory,index,row,record):
                name = f'requests/{index:04d}.json'
                atomic_json(directory/name,record)
                return [name]

            def restore(directory,end):
                receipt = checkpoint.restore(directory,candidate,engine,observe=guard)
                archive_pair.require(receipt['stream_position'] == end and set(candidate.completed_requests) ==
                                     {r['id'] for r in rows[:end]}, 'Restored stream position differs')

            result = stream.run(folder/'stream',rows,arm='local',binding=binding,run_one=score_one,write_result=write,
                           save_checkpoint=lambda p,end:base.save_active(p,candidate,engine,end,total=len(rows),budget=budget),
                           restore_checkpoint=restore,guard=guard,budget=budget,
                           progress=lambda p:atomic_json(folder/'progress.json',p))
    archive_pair.require(result['completed'] == native.TOTAL and result['blocks'] == native.TOTAL//stream.BLOCK_SIZE,
                         'Final stream incomplete')
    guard()
    atomic_json(folder/'worker_complete.json',dict(choice=choice,binding=binding,stream=result,budget=budget()))


def expand(row, steps, counts):
    validate_counts(counts, steps)
    result = dict(request_id=row['id'],category=row['category'],layers={})
    for scope, layers in zip(SCOPES,counts,strict=True):
        for layer, (events,hits,exact,fallback) in enumerate(layers,1):
            result['layers'].setdefault(str(layer),{})[scope] = dict(
                n=events,recall=hits/(6*events) if events else None,exact=exact/events if events else None,
                fallback=fallback/events if events else None)
    return result


def load_cohort(root, choice, rows, original, archive):
    folder = root/'full1600'
    finished = read_json(folder/'worker_complete.json')
    binding = finished['binding']
    identity = stream._identity('local',rows,binding)
    percent, report_sha = locked_percent(root,choice)
    if (finished['choice'] != choice or binding['choice_sha256'] != sha_file(root/'choice.json')
            or binding['original'] != original or binding['weight'] != choice['weight']
            or binding['attention_percent'] != percent or binding['weight_lock_sha256'] != choice['weight_lock_sha256']
            or binding['reference_stream_identity'] != archive.identity or binding['reference_report_sha256'] != report_sha
            or binding['stride'] != 1 or binding['policy'] != 'lru'
            or finished['stream']['completed'] != native.TOTAL or finished['stream']['identity'] != identity
            or finished['stream']['blocks'] != native.TOTAL//stream.BLOCK_SIZE):
        raise ValueError('Different locked capacity, retrieval weight or incomplete results')
    cohort = {role:[] for role in ROLES}
    for start in range(0,len(rows),stream.BLOCK_SIZE):
        end = start+stream.BLOCK_SIZE
        directory = folder/'stream'/f'block-{start:04d}-{end:04d}'
        if stream._read_completed(directory,identity,start,rows[start:end]) is None:
            raise ValueError(f'Missing complete block {directory}')
        for index in range(start,end):
            record = read_json(directory/'requests'/f'{index:04d}.json')
            row, steps = rows[index],record['decode_steps']
            if ((record['request_id'],record['category']) != (row['id'],row['category'])
                    or record['reference_attention_percent'] != percent or record['same_weight_replayed'] is not (index<2)
                    or record['native_labels_verified'] != 26*steps
                    or record['counts']['baseline'] != archive.read(index,steps)):
                raise ValueError(f'Same-weight reference trace differs at {row["id"]}')
            for role in ROLES:
                cohort[role].append(expand(row,steps,record['counts'][role]))
    for rows_by_role in cohort.values():
        stats.require_full_cohort(rows_by_role)
    return cohort, finished


def summarize(cohort, methods, percent):
    overall, cats, layers, paired = [],[],[],[]
    label = native.name(percent)
    for scope in SCOPES:
        for span, physical in reports.SPANS.items():
            with patch.object(stats,'LAYERS',physical):
                for role,data in cohort.items():
                    out = stats.summarize(data,scope=scope)
                    n = [sum(row['layers'][str(l)][scope]['n'] for l in physical) for row in data]
                    header = dict(role=role,method=methods[role],retrieval_weight=label)
                    overall.append(dict(**header,span=span, valid_requests=sum(x>0 for x in n),
                                        events=sum(n), **out['overall']))
                    cats.extend(dict(**header,span=span,scope=scope,**r) for r in out['by_category'])
                    if span == 'layers1_26':
                        layers.extend(dict(**header,scope=scope,**r) for r in out['global_layers'])
                diff = stats.paired_block_bootstrap(cohort['baseline'],cohort['candidate'],
                                                    scope=scope,draws=2000,seed=17,block_size=40)
                paired.append(dict(reference=methods['baseline'],candidate=methods['candidate'],retrieval_weight=label,
                                   scope=scope,span=span,**diff))
    with (native.ROOT/'quality.csv').open() as handle:
        prior = {(r['span'],r['scope']):r for r in csv.DictReader(handle) if r['method']==label}
    for row in (r for r in overall if r['role']=='baseline'):
        old = prior[row['span'],row['scope']]
        if (any(row[k] != int(old[k]) for k in ('events','valid_requests','requests')) or
                any(abs(row[k]-float(old[k]))>1e-12 for k in stats.METRICS)):
            raise ValueError('Reconstructed same-weight 1000+64 quality differs from five-weight report')
    return overall,cats,layers,paired


def run_report(root, execution, choice):
    root = Path(root)
    folder = root/'full1600'
    arm = base.locked_arm(root,choice)
    percent, report_sha = locked_percent(root,choice)
    _, rows, _, _, original = archive_pair.source()
    archive = ArchivedBaseline(rows,original,percent,report_sha)
    cohort, finished = load_cohort(root,choice,rows,original,archive)
    methods = dict(baseline=reports.BASELINE,candidate=arm.name)
    overall,cats,layers,paired = summarize(cohort,methods,percent)
    main = {r['role']:r for r in overall if (r['scope'],r['span'])==('main','layers2_26')}
    shift, = (r for r in paired if (r['scope'],r['span'])==('main','layers2_26'))
    with (root/'development/arms.csv').open() as handle:
        costs = {r['arm']:r for r in csv.DictReader(handle)}
    if any(int(costs[m]['attention_percent']) != percent for m in methods.values()):
        raise ValueError('Development timing used a different retrieval weight')
    limits = reports.assess_limits(shift)
    write_csv(folder/'quality.csv',overall)
    write_csv(folder/'by_category.csv',cats)
    write_csv(folder/'by_layer.csv',layers)
    write_csv(folder/'by_request_layer.csv.gz', (dict(retrieval_weight=native.name(percent),**r)
                  for r in reports._by_request(cohort,methods)))
    atomic_json(folder/'paired.json',paired)
    lines = ['# WildChat 1600 题同权重容量复核','',
             f'1000＋64 在原 1600 题五档对照中选出 a:m＝{native.name(percent)}。'
             f'两种 200 题顺序按精度预算锁定 {arm.coarse}＋{arm.fine}。本表在相同 1600 题、相同顺序下固定该比例，'
             '比较容量变化。此批题已用于选择检索权重，结果属于条件复核。','',
             '主集排除首个 decode，汇总物理层 2–26。首层使用 attention 与 embedding 两路，并按相同比例检索。'
             '第 1 层、全层和首步结果在 CSV 内分别列出。','',
             '| 粗＋细 | 有效题数 | 事件 | Recall@6 | 完整命中率 | 回退率 | 数值载荷 MB | 开发回放 ms/Token |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for role in ROLES:
        r, c = main[role], costs[methods[role]]
        label = '1000＋64' if role == 'baseline' else f'{arm.coarse}＋{arm.fine}'
        lines.append(f'| {label} | {r["valid_requests"]:,} | {r["events"]:,} | {r["recall"]:.4%} | '
                     f'{r["exact"]:.4%} | {r["fallback"]:.4%} | {int(c["numeric_payload_bytes"])/1e6:.2f} | '
                     f'{float(c["mean_token_ms"]):.3f} |')
    lines += ['', '| 锁定容量减参照 | 差值（百分点）| 配对 95% 区间（百分点）| 允许损失（百分点）| 点估计达标 |',
              '|---|---:|---:|---:|:---:|']
    for metric in ('recall','exact'):
        item = limits['metrics'][metric]
        lo,hi = item['ci95_pp']
        lines.append(f'| {metric} | {item["delta_pp"]:+.4f} | [{lo:+.4f}, {hi:+.4f}] | '
                     f'{item["max_loss_pp"]:.2f} | {"是" if item["point_within_limit"] else "否"} |')
    lines += ['','参照逐题、逐层取自对应权重封存的整数计数，前两题额外重放核对；候选逐题实际执行。'
              '类内按连续 40 题分块，配对重采样 2000 次，seed 17。区间仅描述当前流的条件波动。'
              '回放时间来自开发流的固定 5 题三轮计时。','',
              '[40 组筛选](screening.md) · [完整指标](full1600/quality.csv) · [逐层结果](full1600/by_layer.csv) · '
              '[配对区间](full1600/paired.json)','']
    draft = root/'.summary.md.tmp'
    draft.write_text('\n'.join(lines),encoding='utf8')
    draft.replace(root/'summary.md')
    paths = [folder/n for n in ('quality.csv','by_category.csv','by_layer.csv','by_request_layer.csv.gz','paired.json')]
    paths.append(root/'summary.md')
    receipt = dict(source_sha256=sha_file(__file__),choice_sha256=sha_file(root/'choice.json'),
                   worker_sha256=sha_file(folder/'worker_complete.json'), reference_report_sha256=report_sha,
                   weight_lock_sha256=choice['weight_lock_sha256'],attention_percent=percent,
                   development_costs_sha256=sha_file(root/'development/arms.csv'),stream_identity=finished['stream']['identity'],
                   acceptance=limits,files={str(p.relative_to(root)):sha_file(p) for p in paths})
    atomic_json(folder/'report.json',receipt)
    return receipt
