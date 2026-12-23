"""Request-paired quality, CPU costs and interpretation for the capacity study."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import csv
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .history_bank_capacity import Arm, BASELINE, COARSE, EQUAL_BUDGET, FINE, PHASES, save_counts

SHADOW_GROUPS = ('all', 'has_fine', 'no_fine')
SHADOW_FIELDS = ('total', 'gain', 'tie', 'loss', 'coarse', 'dual_hits', 'fine_hits')
RATES = ('recall_at_6', 'exact_match', 'fallback_rate')
PANELS = {'layers2_26': slice(1, 26), 'layers1_26': slice(0, 26)}
PANELS.update({f'layer{i}': slice(i-1,i) for i in range(1,27)})


def validate_counts(counts, rows, *, early=True):
    import numpy as np
    from .history_bank_dev_ablation import COUNTS, phase_for

    if counts.shape != (len(rows), len(PHASES), 26, len(COUNTS)) or np.any(counts < 0):
        raise ValueError('Invalid request/layer count geometry')
    for i, row in enumerate(rows):
        d = row['n_decode']
        expected = Counter(phase_for(step) for step in range(d))
        expected['main'] = max(0, d-1)
        for j, phase in enumerate(PHASES):
            value = expected[phase] if early or phase in ('main','t0') else 0
            if not np.all(counts[i,j,:,0] == value):
                raise ValueError(f'Missing event count in {phase} at {row["id"]}')
    if (np.any(counts[...,1] > counts[...,0]*6)
            or np.any(counts[...,2] > counts[...,0])
            or not np.array_equal(counts[...,3:].sum(axis=-1), counts[...,0])):
        raise ValueError('Count fields do not reconcile')


def save_quality(output, counts, shadow, memory, maintenance, early, reused):
    path = output/'counts.npz'
    save_counts(path, counts, shadow)
    atomic_json(output/'quality.json', dict(counts_sha256=sha_file(path), memory=memory,
                                            maintenance=maintenance, early=early, reused=reused))


def save_timing(output, value):
    path = output/'timing.json'
    atomic_json(path, value)
    atomic_json(output/'timing_complete.json', dict(sha256=sha_file(path)))


def done(output, timing):
    stamp = output/'quality.json'
    if not stamp.exists():
        return False
    if read_json(stamp)['counts_sha256'] != sha_file(output/'counts.npz'):
        raise ValueError(f'Completed quality counts changed: {output}')
    if not timing:
        return True
    receipt = output/'timing_complete.json'
    if not receipt.exists():
        return False
    if read_json(receipt)['sha256'] != sha_file(output/'timing.json'):
        raise ValueError(f'Completed timing changed: {output}')
    return True


def table(path, rows):
    rows = iter(rows)
    first = next(rows)
    partial = path.with_suffix('.tmp')
    with partial.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    partial.replace(path)


def rates(counts, phase, panel):
    import numpy as np

    # All available physical layers have the same decode denominator for a
    # request. Summing them before division is equivalent to layer averaging.
    part = counts[:, PHASES.index(phase), PANELS[panel]].sum(axis=1)
    n = part[:, 0]
    values = np.full((len(n), 3), np.nan)
    use = n > 0
    values[use] = part[use, 1:4] / (n[use, None] * [6, 1, 1])
    return values, n


def quality_rows(arm, counts, groups):
    import numpy as np
    for phase in PHASES:
        for label in PANELS:
            values, n = rates(counts, phase, label)
            for category in ('all', *groups):
                indices = list(groups.values()) if category == 'all' else [groups[category]]
                valid = [i[n[i] > 0] for i in indices]
                valid = [i for i in valid if len(i)]
                if not valid:
                    continue
                point = np.mean([values[i].mean(axis=0) for i in valid], axis=0)
                yield dict(arm=arm.name, phase=phase, panel=label, category=category,
                           requests=sum(map(len,valid)), events=sum(int(n[i].sum()) for i in valid),
                           **dict(zip(RATES,map(float,point),strict=True)))


def groups_for(rows):
    import numpy as np
    cats = sorted({r['category'] for r in rows})
    return {c: np.flatnonzero([r['category']==c for r in rows]) for c in cats}


def contrast(a, b, arrays, groups, *, bootstrap, panel='layers2_26'):
    """B minus A on identical requests, preserving all metrics per resample."""
    import numpy as np

    for phase in PHASES:
        left, nleft = rates(arrays[a], phase, panel)
        right, nright = rates(arrays[b], phase, panel)
        if not nleft.any() or not nright.any():
            continue
        if not np.array_equal(nleft, nright):
            raise ValueError('Paired arms differ in available events')
        delta = right - left
        valid = [i[nleft[i]>0] for i in groups.values()]
        valid = [i for i in valid if len(i)]
        estimate = np.mean([delta[i].mean(axis=0) for i in valid], axis=0)
        bounds = [[None]*3, [None]*3]
        if bootstrap:
            rng = np.random.default_rng(17)
            draws = np.mean([delta[rng.choice(i,size=(2000,len(i)),replace=True)].mean(axis=1)
                             for i in valid], axis=0)
            bounds = np.quantile(draws, (.025,.975), axis=0).tolist()
        for j, metric in enumerate(RATES):
            yield dict(reference=a.name, arm=b.name, phase=phase, panel=panel, metric=metric,
                       requests=sum(map(len,valid)), delta=float(estimate[j]), low=bounds[0][j], high=bounds[1][j])


def read_gathered(folder, arms, timing=False):
    import numpy as np

    values, metadata, times = {}, {}, {}
    for arm in arms:
        src = folder/arm.name
        if not done(src, timing):
            raise ValueError(f'Missing completed arm: {arm.name}')
        with np.load(src/'counts.npz', allow_pickle=False) as stream:
            values[arm] = stream['counts']
        metadata[arm] = read_json(src/'quality.json')
        if timing:
            times[arm] = read_json(src/'timing.json')
    return values, metadata, times


def choose(arms, quality, memory, timing):
    # Rank exact numerical outputs. Final lexical sorting only breaks exact
    # ties after all scientific and resource criteria.
    pool = [a for a in arms if a.coarse > 0 and a.fine > 0 and a != EQUAL_BUDGET]
    key = lambda a: (-quality[a]['recall_at_6'], -quality[a]['exact_match'],
                     timing[a], memory[a], a)
    half = [a for a in pool if 2*memory[a] <= memory[BASELINE]]
    if not half:
        raise ValueError('No pair fits half the baseline numeric storage')
    return {
        'quality': min(pool, key=key),
        'half_payload': min(half, key=key),
        'latency': min(pool, key=lambda a: (timing[a], *key(a))),
    }


def confirmation_arms(folder):
    stamp = read_json(folder/'complete.json')
    path = folder/'selection.json'
    if stamp['outputs'][path.name] != sha_file(path):
        raise ValueError('Locked development selection changed')
    selected = {BASELINE, *(Arm(**x) for x in read_json(path)['chosen'].values())}
    return sorted(selected | {a.fine_only() for a in selected})


def heatmaps(folder, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    for metric, title in (('recall_at_6','Recall@6 (%)'), ('exact_match','Exact Top-6 (%)')):
        grid = np.array([[100*summary[Arm(c,f)][metric] for f in FINE] for c in COARSE])
        fig, ax = plt.subplots(figsize=(8.8, 7.2), layout='constrained')
        plot = ax.imshow(grid, cmap='viridis', aspect='auto')
        ax.set(xticks=range(len(FINE)), xticklabels=FINE, yticks=range(len(COARSE)), yticklabels=COARSE,
               xlabel='Fine history capacity (tokens)', ylabel='Coarse history capacity (tokens)',
               title=f'{title} · WildChat development 80 · LRU')
        cutoff = (grid.min() + grid.max()) / 2
        for i, j in np.ndindex(grid.shape):
            ax.text(j, i, f'{grid[i,j]:.2f}', va='center', ha='center',
                    color='black' if grid[i,j]>cutoff else 'white', fontsize=9)
        fig.colorbar(plot, ax=ax)
        fig.savefig(folder/f'{metric}.svg')
        plt.close(fig)


def shadow_rows(folder, rows):
    import numpy as np

    with np.load(folder/BASELINE.name/'counts.npz', allow_pickle=False) as pack:
        data = pack['shadow']
        stored = pack['counts']
    if (data.shape != (len(rows),len(PHASES),26,len(SHADOW_GROUPS),len(SHADOW_FIELDS))
            or not np.array_equal(data[:,:,:,0,0], stored[...,0])
            or not np.array_equal(data[:,:,:,0,5], stored[...,1])
            or not np.array_equal(data[:,:,:,1:].sum(axis=3), data[:,:,:,0])
            or not np.array_equal(data[...,1:4].sum(axis=-1), data[...,0])):
        raise ValueError('Shadow contrasts do not reconcile')
    for j, phase in enumerate(PHASES):
        for label, layers in PANELS.items():
            for k, group in enumerate(SHADOW_GROUPS):
                totals = data[:,j,layers,k].sum(axis=(0,1))
                n = int(totals[0])
                if n:
                    yield dict(phase=phase,panel=label,group=group,**dict(zip(SHADOW_FIELDS,map(int,totals))),
                               gain_rate=float(totals[1]/n), tie_rate=float(totals[2]/n),
                               loss_rate=float(totals[3]/n),
                               recall_delta=float((totals[5]-totals[6])/(6*n)))


def development(folder, rows, arms, ranked):
    arrays, metadata, times = read_gathered(folder, arms, timing=True)
    groups = groups_for(rows)
    quality = [line for arm in arms for line in quality_rows(arm, arrays[arm], groups)]
    by_name = {arm.name:arm for arm in arms}
    summary = {by_name[r['arm']]:r for r in quality
               if (r['phase'],r['panel'],r['category']) == ('main','layers2_26','all')}
    memory = {arm: sum(metadata[arm]['memory'][k] for k in
              ('fine_preallocated_payload_bytes','borrowed_coarse_payload_bytes')) for arm in arms}
    timing = {arm:times[arm]['mean_token_ms'] for arm in arms}
    chosen = choose(arms, summary, memory, timing)
    table(folder/'quality.csv', quality)
    table(folder/'cpu_timing_trials.csv', (dict(arm=a.name, **trial) for a in arms for trial in times[a]['trials']))
    table(folder/'capacity_and_cost.csv', ({
        **summary[a], **asdict(a), 'numeric_payload_bytes':memory[a],
        'score_workspace_bytes':metadata[a]['memory']['score_workspace_bytes'],
        'metadata_array_bytes':metadata[a]['memory']['metadata_array_bytes'],
        'metadata_python_bytes':metadata[a]['memory']['metadata_python_bytes'],
        **{k:v for k,v in times[a].items() if k!='trials'}} for a in arms))

    manifests = []
    ranked = sorted(ranked, key=lambda row:row['selection_rank'])
    for coarse in sorted({0,*COARSE,936}):
        for category in sorted(groups):
            records = [r for r in ranked[:coarse] if r['category']==category]
            manifests.append(dict(coarse=coarse, category=category,count=len(records),
                                  source_requests=len({r['request_id'] for r in records}),
                                  all_source_requests=len({r['request_id'] for r in ranked[:coarse]})))
    table(folder/'coarse_composition.csv', manifests)

    maintenance = []
    for a in arms:
        row = metadata[a]['maintenance']
        if row is None:
            continue
        eligible, inserted = row.get('eligible',0),row.get('insertions',0)
        evicted, used = row.get('evictions',0),row.get('ever_used',0)
        maintenance.append(dict(arm=a.name, eligible=eligible, insertions=inserted, evictions=evicted,
            unused_evictions=row.get('unused_evictions',0), records_used=used, still_resident=row['still_resident'],
            insertions_per100=100*inserted/eligible if eligible else None,
            evictions_per100=100*evicted/eligible if eligible else None,
            unused_eviction_rate=row.get('unused_evictions',0)/evicted if evicted else None,
            first_use_age=row.get('first_age_sum',0)/used if used else None,
            distinct_tokens_per_record=row.get('record_token_reuse_sum',0)/inserted if inserted else None,
            distinct_layers_per_record=row.get('record_layer_reuse_sum',0)/inserted if inserted else None,
            mean_commit_us=times[a]['mean_commit_us'], mean_token_ms=timing[a],
            **{k:summary[a][k] for k in RATES}))
    table(folder/'maintenance.csv', maintenance)

    marginal_pairs = [(Arm(c,f0),Arm(c,f1)) for c in COARSE for f0,f1 in zip(FINE,FINE[1:])]
    marginal_pairs += [(Arm(c0,f),Arm(c1,f)) for f in FINE for c0,c1 in zip(COARSE,COARSE[1:])]
    table(folder/'marginal_capacity.csv', (
        dict(reference=a.name, arm=b.name, change_recall=summary[b]['recall_at_6']-summary[a]['recall_at_6'],
             change_exact=summary[b]['exact_match']-summary[a]['exact_match'],
             change_token_ms=timing[b]-timing[a], change_payload_bytes=memory[b]-memory[a])
        for a,b in marginal_pairs))

    pairs = [(a.fine_only(),a) for a in arms if a.coarse and a.fine]
    pairs.extend((Arm(a.coarse,64),a) for a in arms
                 if a.coarse in (200,1000) and a.fine==64 and a != Arm(a.coarse,64))
    pairs.append((Arm(1000,0),EQUAL_BUDGET))
    table(folder/'paired.csv', (line for a,b in pairs for panel in ('layers2_26','layers1_26','layer1','layer2','layer12','layer25')
        for line in contrast(a,b,arrays,groups,bootstrap=True,panel=panel)))
    table(folder/'shadow_coarse.csv', shadow_rows(folder, rows))
    heatmaps(folder, summary)
    atomic_json(folder/'selection.json', dict(chosen={k:asdict(a) for k,a in chosen.items()},
        primary={a.name:summary[a] for a in {*chosen.values(),BASELINE}},
        payload_bytes={a.name:memory[a] for a in {*chosen.values(),BASELINE}},
        token_ms={a.name:timing[a] for a in {*chosen.values(),BASELINE}}))
    seal(folder)


def confirmation(folder, rows, arms):
    arrays, _, _ = read_gathered(folder, arms)
    groups = groups_for(rows)
    table(folder/'quality.csv', (line for arm in arms for line in quality_rows(arm,arrays[arm],groups)))
    comparisons = [(a.fine_only(),a) for a in arms if a.coarse]
    comparisons += [(BASELINE,a) for a in arms if a.coarse and a!=BASELINE]
    table(folder/'paired.csv', (line for a,b in comparisons for panel in ('layers2_26','layers1_26','layer1','layer2','layer12','layer25')
        for line in contrast(a,b,arrays,groups,bootstrap=True,panel=panel)))
    seal(folder)


def seal(folder):
    files = {path.name:sha_file(path) for path in folder.iterdir() if path.is_file() and path.name!='complete.json'}
    arms = {path.name:{name:sha_file(path/name) for name in ('quality.json','counts.npz','timing_complete.json','timing.json')
                       if (path/name).is_file()} for path in folder.iterdir() if path.is_dir()}
    atomic_json(folder/'complete.json', dict(outputs=files, arms=arms))


def final(root):
    for scope in ('development','17','23'):
        folder = root/scope
        seal_record = read_json(folder/'complete.json')
        files = dict(seal_record['outputs'])
        files.update({f'{arm}/{name}':value for arm,index in seal_record['arms'].items() for name,value in index.items()})
        for name,value in files.items():
            if sha_file(folder/name)!=value:
                raise ValueError(f'{scope} published evidence changed: {name}')
    selection = read_json(root/'development/selection.json')
    labels = {'quality':'开发集质量最高', 'half_payload':'半预算内质量最高', 'latency':'开发集回放最快'}
    chosen = {label:Arm(**data) for label,data in selection['chosen'].items()}
    name_labels = [(BASELINE,'当前参照'), *((a,labels[label]) for label,a in chosen.items())]
    lines = ['# DeepSeek 粗库和细库的容量与更新', '',
             '本轮使用 80 道开发题、200 道复核题。复核题沿两种预定顺序依次提交，'
             '每种顺序各自从空细库开始。主指标为物理第 2–26 层非首步，层、请求和八类等权。', '',
             '| 开发取舍 | 粗库＋细库 | 策略／写入间隔 | Recall@6 | 完整命中 | 数值载荷 MB | CPU 回放 ms/Token |',
             '|---|---:|---|---:|---:|---:|---:|']
    for arm,label in name_labels:
        q = selection['primary'][arm.name]
        lines.append(f"| {label} | {arm.coarse}＋{arm.fine} | {arm.policy}／{arm.stride} | {q['recall_at_6']:.3%} | "
                     f"{q['exact_match']:.3%} | {selection['payload_bytes'][arm.name]/1e6:.2f} | "
                     f"{selection['token_ms'][arm.name]:.3f} |")
    lines += ['', '## 200 题复核', '',
              '| 顺序 | 配置 | Recall@6 | 完整命中 | 加入匹配粗库的 Recall 增益，百分点 [95% 区间] |',
              '|---:|---|---:|---:|---:|']
    for seed in ('17','23'):
        with (root/seed/'quality.csv').open() as stream:
            summaries = {r['arm']:r for r in csv.DictReader(stream)
                         if (r['phase'],r['panel'],r['category'])==('main','layers2_26','all')}
        with (root/seed/'paired.csv').open() as stream:
            differences = {(r['reference'],r['arm']):r for r in csv.DictReader(stream)
                           if (r['phase'],r['panel'],r['metric'])==('main','layers2_26','recall_at_6')}
        for arm in dict.fromkeys(a for a,_ in name_labels):
            row = summaries[arm.name]
            diff = differences[arm.fine_only().name,arm.name]
            d,lo,hi = (100*float(diff[key]) for key in ('delta','low','high'))
            lines.append(f"| {seed} | {arm.name} | {float(row['recall_at_6']):.3%} | "
                         f"{float(row['exact_match']):.3%} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    with (root/'development/shadow_coarse.csv').open() as stream:
        detail = [r for r in csv.DictReader(stream) if r['panel']=='layers2_26' and r['group']=='has_fine']
    lines += ['', '## 细库已有合法记录时的粗库贡献', '',
              '冻结每次决策前的候选，启用或禁止当前预测访问粗库。下表按事件计数，基线只更新一次。', '',
              '| decode 位置 | 事件 | 改善 | 持平 | 下降 | Recall 增益 |',
              '|---|---:|---:|---:|---:|---:|']
    for r in detail:
        rates = (float(r[k]) for k in ('gain_rate','tie_rate','loss_rate','recall_delta'))
        gain,tie,loss,delta = rates
        lines.append(f"| {r['phase']} | {r['total']} | {gain:.2%} | {tie:.2%} | {loss:.2%} | {100*delta:+.3f} 个百分点 |")
    lines += ['', '## 明细', '',
              '- [容量与内存](development/capacity_and_cost.csv) · [边际收益](development/marginal_capacity.csv) · [Recall 热力图](development/recall_at_6.svg) · [完整命中热力图](development/exact_match.svg)',
              '- [写入与淘汰](development/maintenance.csv) · [逐题 CPU 计时](development/cpu_timing_trials.csv) · [开发配对区间](development/paired.csv)',
              '- [按阶段和层的冻结对照](development/shadow_coarse.csv) · [复核配对区间 17](17/paired.csv) · [复核配对区间 23](23/paired.csv)',
              '- [1,600 题历史库归因与等记录数对照](../deepseek_history_bank_design_v1/summary.md)',
              '', '耗时覆盖 CPU 专家 ID 返回和真实 Token 维护。细库数值载荷按预分配容量统计，元数据和分数工作区另列。'
              '复核区间描述当前任务、模型和历史顺序。', '']
    (root/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
