"""Development-stream ablations of the fixed 1000-record bank and causal LRU64."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

from .common import atomic_json, check_lease, read_json, sha_file


RESULTS = Path('/opt/moe/data/results')
COARSE = RESULTS / 'deepseek_coarse1000_sampled_v1/validation/full'
JOINT = RESULTS / 'deepseek_coarse1000_lru64_v1'
REFERENCE = RESULTS / 'deepseek_paper_wildchat1600_v1/old80_equivalence.json'
SELECTION = RESULTS / 'deepseek_coarse1000_sampled_v1/selection/selection.json'
ARMS = ('coarse1000', 'fine64', 'combined', 'reset_each_request', 'coarse936_fine64')
RECORDED = ('coarse1000', 'combined')
PHASES = ('main', 't0', 't1', 't2_7', 't8_31', 't32_plus')
COUNTS = ('events', 'hits', 'exact', 'fallback', 'coarse', 'fine_this_request', 'fine_other_request')
LAYER_PANELS = {'layers2_26': tuple(range(2, 27)), 'layers1_26': tuple(range(1, 27)),
                'layer1': (1,), 'layer2': (2,), 'layer12': (12,), 'layer25': (25,)}
METRICS = ('recall_at_6', 'exact_match', 'fallback_rate')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def phase_for(step):
    require(type(step) is int and 0 <= step < 64, 'Step outside real decode interval')
    if step == 0:
        return 't0'
    if step == 1:
        return 't1'
    if step < 8:
        return 't2_7'
    return 't8_31' if step < 32 else 't32_plus'


def gather(row, events, *, reference=None):
    """Count every event, including zero-compensation fallbacks, after routing."""
    counts = defaultdict(Counter)
    require(len(events) == int(row['n_decode']) * 26, 'Missing scored events')
    if reference is not None:
        require(len(events) == len(reference), 'Unpaired request')
    for index, event in enumerate(events):
        step, offset = divmod(index, 26)
        layer = offset + 1
        require((event['request_id'], event['category'], event['decode_step'], event['target_layer'])
                == (row['id'], row['category'], step, layer), 'Prediction event identity changed')
        truth = event['native_selected_experts']
        ids = event['predicted_experts']
        require(len(ids) == len(truth) == len(set(ids)) == len(set(truth)) == 6,
                'Invalid expert set size')
        require(all(type(x) is int and 0 <= x < 64 for x in ids + truth), 'Invalid expert ID')
        if reference is not None:
            require(reference[index]['native_selected_experts'] == truth, 'Original native labels changed')
        hits = len(set(truth).intersection(ids))
        c = Counter(events=1, hits=hits, exact=int(hits == 6))
        source = event['candidate_source']
        coord = event['candidate']
        if source is None:
            require(coord is None and event['fallback_reason'], 'Unexplained empty winner')
            c['fallback'] = 1
        else:
            require(event['fallback_reason'] is None and source in ('fine', 'coarse') and
                    int(coord['decode_step']) >= 1, 'Invalid returned candidate')
            same = coord['request_id'] == row['id']
            if same:
                require(source == 'fine' and coord['decode_step'] < step, 'Future or offline self-match')
            else:
                require(coord['document_group'] != row['document_group'], 'Same document-group match')
            if source == 'fine':
                require(0 < event['candidate_publish_seq'] <= event['legal_publish_cutoff'],
                        'Unpublished fine candidate')
            key = 'coarse' if source == 'coarse' else ('fine_this_request' if same else 'fine_other_request')
            c[key] = 1
        counts[phase_for(step), layer].update(c)
        if step:
            counts['main', layer].update(c)
    return counts


def integer_numerator(value, denominator):
    """Recover an exact count from the sealed request-layer CSV mean."""
    if not denominator:
        require(value == '', 'Zero-event quality must be empty')
        return 0
    raw = float(value) * denominator
    count = round(raw)
    require(0 <= count <= denominator and abs(raw - count) < 1e-7, 'Nonintegral archived count')
    return count


def coarse_reference(order, selection_sha):
    owner = read_json(COARSE / 'owner_complete.json')
    cpu_path = COARSE / 'cpu_complete.json'
    require(owner['passed'] and owner['gpu_release_verified'] and owner['peer_sha256']['cpu'] == sha_file(cpu_path),
            'Original coarse accuracy receipt differs')
    cpu = read_json(cpu_path)
    require(cpu['passed'] and owner['ordered_ids'] == cpu['ordered_ids'] == [r['id'] for r in order] and
            cpu['banks']['candidate']['selection_sha256'] == selection_sha, 'Coarse archive identity differs')
    table = COARSE / 'by_request_layer.csv.gz'
    require(sha_file(table) == cpu['outputs']['validation/full/' + table.name], 'Coarse quality table changed')
    result = defaultdict(dict)
    with gzip.open(table, 'rt') as handle:
        for row in csv.DictReader(handle):
            if row['arm'] != 'candidate_coarse_only':
                continue
            phase = {'first_decode': 't0', 'main': 'main'}[row['scope']]
            layer = int(row['target_layer'])
            key = phase, layer
            require(key not in result[row['request_id']], 'Duplicated coarse row')
            n = int(row['n_events'])
            fallback = integer_numerator(row['fallback_rate'], n)
            c = Counter(events=n, hits=integer_numerator(row['recall_at_6'], 6*n),
                        exact=integer_numerator(row['exact_match'], n), fallback=fallback, coarse=n-fallback)
            result[row['request_id']][key] = c, row['category']
    require(set(result) == {r['id'] for r in order}, 'Original coarse request membership changed')
    for row in order:
        rec = result[row['id']]
        require(set(rec) == {(p, l) for p in ('t0', 'main') for l in range(1, 27)},
                'Original coarse layers missing')
        for (phase, _), (c, cat) in rec.items():
            n = int(row['n_decode'])
            require(cat == row['category'] and c['events'] == (int(n > 0) if phase=='t0' else max(n-1, 0)),
                    'Coarse event coverage differs')
        result[row['id']] = {key: value[0] for key, value in rec.items()}
    return result, sha_file(table)


def empty_coarse(arrays):
    # Preserve target, value and expert dimensions while exposing zero candidate rows.
    return {key: (value[:0] if key.startswith('values_') else value[:, :0])
            for key, value in arrays.items()}


def prefix_indices(coords, representatives, count):
    def key(row):
        return (row['request_id'], row['decode_step'], row['document_group'])
    ranked = sorted(representatives, key=lambda row: row['selection_rank'])
    require([row['selection_rank'] for row in ranked] == list(range(len(coords))) and
            0 < count <= len(coords), 'Invalid selected ranks')
    ordered = [key(row) for row in coords]
    require(len(set(ordered)) == len(coords) and set(ordered) == {key(row) for row in ranked},
            'Selection ranks do not bind the loaded coordinates')
    keep = {key(row) for row in ranked[:count]}
    return [i for i,c in enumerate(ordered) if c in keep]


def request_rows_from_counts(index, row, arm, counts):
    phases = ('main', 't0') if arm == 'coarse1000' else PHASES
    rows = []
    for phase in phases:
        for layer in range(1, 27):
            c = counts.get((phase, layer), Counter())
            require(sum(c[k] for k in ('coarse', 'fine_this_request', 'fine_other_request', 'fallback')) ==
                    c['events'], 'Winner counts do not reconcile')
            rows.append(dict(arm=arm, position=index, request_id=row['id'], category=row['category'],
                             phase=phase, layer=layer, **{k: c[k] for k in COUNTS}))
    return rows


def summary_tables(rows, order):
    import numpy as np

    # Average only available cells. A request with zero events never becomes a zero-quality observation.
    categories = sorted({r['category'] for r in order})
    require(len(categories) == 8 and all(sum(r['category']==cat for r in order)==10 for cat in categories),
            'Expected original balanced WildChat development stream')
    cells = {(r['arm'], r['phase'], r['layer'], r['request_id']):r for r in rows}
    require(len(cells) == len(rows), 'Duplicate request-layer cell')
    quality, contrasts = [], []
    for panel, layers in LAYER_PANELS.items():
        for phase in PHASES:
            means = {}
            for arm in ARMS:
                if arm == 'coarse1000' and phase not in ('main', 't0'):
                    continue
                valid = []
                for row in order:
                    sample = [cells[arm, phase, layer, row['id']] for layer in layers]
                    sample = [cell for cell in sample if cell['events']]
                    if not sample:
                        continue
                    rates = [[cell['hits'] / (6*cell['events']), cell['exact'] / cell['events'],
                              cell['fallback'] / cell['events']] for cell in sample]
                    valid.append((row['id'], row['category'], np.mean(rates, axis=0),
                                  sum(cell['events'] for cell in sample)))
                if not valid:
                    continue
                groups = [np.array([i for i, r in enumerate(valid) if r[1]==cat]) for cat in categories]
                groups = [g for g in groups if len(g)]
                scores = np.stack([r[2] for r in valid])
                mu = np.mean([scores[g].mean(axis=0) for g in groups], axis=0)
                quality.append(dict(arm=arm, panel=panel, phase=phase, requests=len(valid), categories=len(groups),
                                    events=sum(r[3] for r in valid), **dict(zip(METRICS, map(float, mu)))))
                means[arm] = ([r[0] for r in valid], groups, scores)
            for left, right in (('coarse1000','combined'), ('fine64','combined'),
                                ('reset_each_request','combined'), ('coarse1000','coarse936_fine64')):
                if left not in means or right not in means:
                    continue
                ids, groups, combined = means[right]
                require(means[left][0] == ids, 'Different paired request populations')
                delta = combined - means[left][2]
                # One draw resamples whole requests within each category; the same indices carry all metrics.
                rng = np.random.default_rng(17)
                draws = np.mean([delta[rng.choice(g, size=(2000,len(g)), replace=True)].mean(axis=1)
                                 for g in groups], axis=0)
                average = np.mean([delta[g].mean(axis=0) for g in groups], axis=0)
                lo, hi = np.quantile(draws, (0.025, 0.975), axis=0)
                for j, metric in enumerate(METRICS):
                    contrasts.append(dict(candidate=right, baseline=left, panel=panel, phase=phase,
                                          metric=metric, paired_requests=len(ids), delta=float(average[j]),
                                          lo=float(lo[j]), hi=float(hi[j])))
    return quality, contrasts


def write_csv(path, rows):
    temporary = path.with_name('.' + path.name + '.tmp')
    op = gzip.open if path.suffix == '.gz' else open
    with op(temporary, 'wt', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def report(output, quality, contrasts):
    main = [r for r in quality if r['panel']=='layers2_26' and r['phase']=='main']
    names = {'coarse1000':'仅粗库 1000', 'combined':'粗库 1000＋跨请求 LRU64',
             'fine64':'仅跨请求 LRU64', 'reset_each_request':'粗库 1000＋请求内 LRU64',
             'coarse936_fine64':'选点前 936 条＋跨请求 LRU64'}
    lines = ['# WildChat 开发流的粗库、细库消融', '',
             '同一批 80 道开发题，保持原顺序及 50:50 检索权重。下表覆盖第 2–26 层并排除首个 decode。',
             '', '| 设置 | 有效请求 | Recall@6 | 完整命中率 | 回退率 |',
             '|---|---:|---:|---:|---:|']
    for r in main:
        lines.append(f"| {names[r['arm']]} | {r['requests']} | {r['recall_at_6']:.3%} | "
                     f"{r['exact_match']:.3%} | {r['fallback_rate']:.3%} |")
    lines += ['', '两级库与各对照的配对 Recall@6 差值，以百分点表示。', '']
    for r in contrasts:
        if r['panel']=='layers2_26' and r['phase']=='main' and r['metric']=='recall_at_6':
            lines.append(f"- {names[r['candidate']]}相对{names[r['baseline']]}，差值 {100*r['delta']:+.3f}，"
                         f"95% 区间 [{100*r['lo']:+.3f}, {100*r['hi']:+.3f}]。")
    lines += ['', '每个请求内先对目标层等权，再在每类内对请求等权，最后对八类等权。'
              '区间来自每类内整请求的 2,000 次配对重采样，seed 17，只描述此固定历史与请求顺序。', '',
              '纯粗库和完整两级库复用选点身份与顺序一致的开发归档。补测仅细库、每请求清空细库，以及前 936 条代表＋64 条近期记录。第三项与仅粗库同为 1000 条记录。'
              '仅细库从空库启动，无法选行时用真实残差执行原 gamma-only 路由。'
              '每请求清空细库仍允许本请求已完成的 Token 入库。', '',
              '逐请求逐层表提供 t=0、1、2–7、8–31、32 及以后分段。纯粗库的旧归档只保存首步和其余步汇总，'
              '该臂细分阶段未测。时间表记录带校验回放墙钟，包括状态更新和构造结果字典，不能作在线时延或端到端加速证据。']
    (output/'RESULTS.zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run(output: Path, guard, *, budget=None):
    import torch
    from coarse1000_lru64_v1.policy import make_state
    from coarse1000_lru64_v1.runner import inputs
    from coarse1000_lru256_v1.runner import request_rows
    from . import coarse_1000_layer1, coarse1000_layer1_eval as core
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks

    output = Path(output)
    require(callable(guard) and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(),
            'Run inside the existing CPU-only worker with its resource lease')
    torch.set_num_threads(1)
    if budget is None:
        from .paper_wildchat_supervisor import budget as check_budget
        root = RESULTS / output.resolve().relative_to(RESULTS).parts[0]
        def budget(extra=0):
            return check_budget(extra, root=root, execution=Path('/opt/moe/data/execution') / root.name)
    output.mkdir(exist_ok=True, parents=True)
    guard()
    budget(6<<20)
    proof = read_json(REFERENCE)
    selection_sha = sha_file(SELECTION)
    order = request_rows()
    refs = proof['references']
    require(proof['passed'] and proof['candidate_fallback_state_ids_equal'] and
            proof['selection_sha256'] == selection_sha and
            [r['id'] for r in order] == [r['id'] for r in refs], 'Reference/order mismatch')
    binding = dict(selection_sha256=selection_sha, mixed_reference_sha256=sha_file(REFERENCE),
                   implementation_sha256=sha_file(__file__),
                   ordered_ids_sha256=hashlib.sha256('\n'.join(r['id'] for r in order).encode()).hexdigest())
    complete = output/'summary.json'
    if complete.exists():
        prior = read_json(complete)
        require(prior['passed'] and prior['binding']==binding and len(prior['files']) == 5 and
                all(sha_file(output/k)==v for k,v in prior['files'].items()), 'Completed development result changed')
        return prior

    archived, coarse_sha = coarse_reference(order, selection_sha)
    out_rows, timing = [], []
    with load_banks(guard=guard,budget=budget) as (banks, _, _, _, embedding):
        arrays, coords, metadata = banks['candidate']
        require(len(coords)==1000 and metadata['selection_sha256']==selection_sha, 'Loaded coarse bank mismatch')
        bindings = {'model_revision':core.REVISION, 'source_revision':'264a684493dd7740541fa23a5310580a86b6f609',
                    'coarse_sha256':selection_sha}
        keep = prefix_indices(coords, read_json(SELECTION)['representatives'], 936)
        # NumPy take returns contiguous row-major score matrices over the preserved canonical tie order.
        compact = {key: array.take(keep, axis=0 if key.startswith('values_') else 1)
                   for key, array in arrays.items()}
        states = dict(fine64=make_state(empty_coarse(arrays), (), 'lru64', bindings=bindings),
                      reset_each_request=make_state(arrays, coords, 'lru64', bindings=bindings),
                      coarse936_fine64=make_state(compact,[coords[i] for i in keep],'lru64',bindings=bindings))
        old_memory = read_json(JOINT/'quality/complete.json')
        require(old_memory['passed'] and old_memory['bank']['selection_sha256']==selection_sha,
                'Archived mixed-state memory measurement differs')
        memory = {'combined':old_memory['states']['lru64'],
                  'coarse1000':core.make_state(arrays, coords).memory_bytes()}
        empty = states['reset_each_request'].snapshot(stream_position=0, random_state=None)
        params = context(str(coarse_1000_layer1.MODEL))
        predictors = {arm:core.Predictor26(state, *params) for arm,state in states.items()}
        for i, (row, ref) in enumerate(zip(order, refs, strict=True)):
            guard()
            path = JOINT / 'quality/requests' / (hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz')
            require(sha_file(path)==ref['reference_sha256'], 'Recorded mixed-arm events changed')
            with gzip.open(path,'rt') as handle:
                original = json.load(handle)['lru64']['events']
            require(len(original)==ref['events'], 'Recorded mixed-arm count changed')
            counters = dict(coarse1000=archived[row['id']], combined=gather(row, original))
            trace, supp = inputs(row, embedding, guard)
            for arm, state in states.items():
                guard()
                if arm == 'reset_each_request':
                    state.restore(empty, None)
                ts = time.perf_counter()
                result = core.replay_request(state, predictors[arm], row, trace, supp, guard=guard)
                audit_time = time.perf_counter() - ts
                observed = gather(row, result['events'], reference=original)
                forbidden = {'fine64': 'coarse', 'reset_each_request':'fine_other_request'}.get(arm)
                if forbidden:
                    require(not any(b[forbidden] for b in observed.values()), 'Unexpected source in ablation')
                counters[arm] = observed
                timing.append(dict(arm=arm,position=i,request_id=row['id'],decode_steps=row['n_decode'],
                                   checked_replay_wall_s=audit_time, scope='audited replay with lease checks'))
                del result
            for arm in ARMS:
                out_rows.extend(request_rows_from_counts(i, row, arm, counters[arm]))
            if (i+1)%10 == 0:
                print('history bank development:', i+1, '/80', flush=True)
                budget(6<<20)
        memory.update({arm:state.memory_bytes() for arm,state in states.items()})
    require(not torch.cuda.is_initialized(), 'Unexpected CUDA use')
    guard()
    budget(6<<20)
    quality, contrasts = summary_tables(out_rows, order)
    write_csv(output/'request_layer.csv.gz', out_rows)
    write_csv(output/'quality.csv', quality)
    write_csv(output/'paired.csv', contrasts)
    write_csv(output/'audited_replay_time.csv', timing)
    report(output, quality, contrasts)
    names = ('request_layer.csv.gz', 'quality.csv', 'paired.csv', 'audited_replay_time.csv', 'RESULTS.zh.md')
    receipt = dict(passed=True,binding=binding,coarse_source_table_sha256=coarse_sha,
                   files={k:sha_file(output/k) for k in names},requests=len(order),
                   events_per_arm=sum(26*int(r['n_decode']) for r in order), bootstrap_draws=2000,seed=17,
                   primary=[r for r in quality if r['panel']=='layers2_26' and r['phase']=='main'],
                   primary_contrasts=[r for r in contrasts if r['panel']=='layers2_26' and r['phase']=='main'],
                   reused=list(RECORDED), cpu_replayed=list(states),
                   storage_by_arm=memory,performance_claim=False, cuda_initialized=False)
    atomic_json(complete, receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--lease',required=True)
    options = parser.parse_args()
    run(options.output, lambda: check_lease(options.lease))
