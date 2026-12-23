"""CPU-only summaries of the four prescribed observed-output relations."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from .common import BusinessBusy, EPSILON, atomic_json, check_lease, digest, now, read_json, sha_file
from .metrics import METRIC_NAMES, adjacent_pairs, pair_metrics, shuffle_permutations, summarize_blocks


def safe_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Chunk path escapes the declared collection')
    return path


def load_request(collection, receipt, layers, inputs, hidden_size=None):
    import torch
    from safetensors.torch import load_file
    count = int(receipt['n_decode'])
    expected = {'a.' + str(x['layer']) for x in layers}
    expected |= {'m.' + str(x['layer']) for x in layers if x['ffn_type'] == 'moe'}
    pieces = {key: [] for key in expected}; step_parts = []; token_parts = []; cursor = 0
    hidden = int(hidden_size) if hidden_size is not None else None
    for chunk in receipt['chunks']:
        path = safe_path(collection, chunk['path'])
        if sha_file(path) != chunk['sha256']:
            raise ValueError('Raw chunk hash differs: ' + str(path))
        inputs[str(path)] = chunk['sha256']
        if int(chunk['start_step']) != cursor or int(chunk['count']) <= 0:
            raise ValueError('Noncontiguous/empty chunk commit')
        values = load_file(str(path), device='cpu')
        if set(values) != expected | {'decode_steps', 'input_token_ids'}:
            raise ValueError('Raw chunk branch keys do not match the native layer registry')
        steps, tokens = values.pop('decode_steps'), values.pop('input_token_ids')
        length = int(chunk['count'])
        if steps.dtype != torch.int64 or tokens.dtype != torch.int64 or steps.shape != (length,) or tokens.shape != (length,):
            raise ValueError('Chunk token/step identity is not an int64 vector')
        if not torch.equal(steps, torch.arange(cursor, cursor + length)):
            raise ValueError('Actual decode steps are missing, duplicated or reordered')
        step_parts.append(steps.numpy()); token_parts.append(tokens.numpy())
        for key, value in values.items():
            if value.ndim != 2 or value.shape[0] != length or value.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise ValueError('Branch output must be an unnormalized native floating [steps,hidden] tensor')
            if hidden is None:
                hidden = value.shape[1]
            if value.shape[1] != hidden:
                raise ValueError('Hidden dimension changed between branch outputs')
            pieces[key].append(value.float().numpy())
        cursor += length
    if cursor != count:
        raise ValueError('Committed decode count does not equal raw chunks')
    steps = np.concatenate(step_parts) if step_parts else np.empty(0, dtype=np.int64)
    tokens = np.concatenate(token_parts) if token_parts else np.empty(0, dtype=np.int64)
    if tokens.tolist() != receipt['input_token_ids']:
        raise ValueError('Saved input token identities disagree with chunk identities')
    generated = receipt.get('generated_token_ids')
    if generated is not None and (len(generated) != count + 1 or tokens.tolist() != generated[:-1]):
        raise ValueError('Decode inputs are not the real generated-token continuation')
    vectors = {'a': {}, 'm': {}}
    for key, arrays in pieces.items():
        branch, layer = key.split('.')
        vectors[branch][int(layer)] = np.concatenate(arrays) if arrays else np.empty((0, hidden or 0), dtype=np.float32)
    return vectors, steps


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text('')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def plot_statistics(rows, output, dataset, model, lease_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    chosen = [x for x in rows if x['aggregation'] == 'request_equal']
    panels = sorted({(x['branch'], x['relation'], x['src_type'], x['dst_type']) for x in chosen})
    artifacts = []
    for branch, relation, source_type, target_type in panels:
        check_lease(lease_path)
        cells = [x for x in chosen if (x['branch'], x['relation'], x['src_type'], x['dst_type']) == (branch, relation, source_type, target_type)]
        physical = sorted({(x['src_layer'], x['dst_layer']) for x in cells})
        fig, axes = plt.subplots(2, 1, figsize=(max(10, .48 * len(physical)), 8), constrained_layout=True)
        offsets = np.linspace(-.35, .35, 6)
        all_only = False
        for j, (src, dst) in enumerate(physical):
            group_rows = [x for x in cells if x['src_layer'] == src and x['dst_layer'] == dst]
            original = next(x for x in group_rows if x['pairing'] == 'original_all')
            comparable = next((x for x in group_rows if x['pairing'] == 'original_comparable'), None)
            options = ([comparable] if comparable is not None else [original]) + [x for x in group_rows if x['pairing'] == 'shuffled']
            if comparable is None:
                all_only = True
            for option in options:
                if not option['count']:
                    continue
                repeat = option['repeat']; slot = repeat + 1 if option['pairing'] == 'shuffled' else 0
                color = '#9e9e9e' if slot else ('#d58b24' if comparable is None else '#286eae')
                for metric, ax in zip(METRIC_NAMES, axes):
                    box = dict(med=option[metric + '_median'], q1=option[metric + '_p25'], q3=option[metric + '_p75'],
                        whislo=option[metric + '_p05'], whishi=option[metric + '_p95'], fliers=[])
                    artists = ax.bxp([box], positions=[j + offsets[slot]], widths=.115, patch_artist=True, manage_ticks=False, showfliers=False)
                    artists['boxes'][0].set(facecolor=color, alpha=.8)
                    for artist in artists['medians']:
                        artist.set(color='black', linewidth=.7)
        for metric, ax in zip(METRIC_NAMES, axes):
            ax.set_xticks(range(len(physical)), [f'{a}→{b}' if relation == 'cross_layer' else str(a) for a, b in physical], rotation=70)
            ax.set_xlabel('Physical source→target layer' if relation == 'cross_layer' else 'Physical layer')
            ax.set_ylabel(metric); ax.grid(axis='y', alpha=.2)
            if metric == 'cosine':
                ax.set_ylim(-1.05, 1.05)
            else:
                ax.set_ylim(bottom=0)
        legend = [Patch(color='#286eae', label='Original, control-eligible requests'), Patch(color='#9e9e9e', label='Five shuffles, shown separately')]
        if all_only:
            legend.append(Patch(color='#d58b24', label='Original only: no eligible shuffle'))
        axes[0].legend(handles=legend, fontsize=8)
        fig.suptitle(f'{dataset} | {model} | {branch} {relation} | {source_type} → {target_type}\nRequest-equal; box p25/p50/p75, whiskers p05/p95')
        stem = re.sub('[^a-zA-Z0-9_-]+', '_', f'{branch}_{relation}_{source_type}_to_{target_type}')
        for suffix in ['png', 'pdf']:
            check_lease(lease_path)
            path = output / (stem + '.' + suffix)
            fig.savefig(path, dpi=160)
            artifacts.append(path)
        plt.close(fig)
    return artifacts


def write_report(rows, output, dataset, model, requests, invalid_rows, engineering_fixture=False):
    primary = [r for r in rows if r['aggregation'] == 'request_equal']
    lines = [f'# {dataset} / {model}: observed adjacent output relations', '',
        f'Completed requests: {requests}. Main summaries weight requests equally; invalid vectors and unavailable shuffles are counted separately.',
        'Only observed a/m outputs, adjacent physical layers or adjacent real decode steps, cosine and normalized L2 are analyzed.',
        'The first prefill-produced token is consumed by the first decode forward; prefill is excluded. Natural EOS is retained.', '',
        '|Branch|Relation|Source→target|Types|Comparable pairs|Cosine original|Cosine shuffle range|L2 original|L2 shuffle range|',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    if engineering_fixture:
        lines.insert(2, 'ENGINEERING FIXTURE ONLY: no real checkpoint was run and these are not experimental findings.\n')
    keys = sorted({(r['branch'], r['relation'], r['src_layer'], r['dst_layer'], r['src_type'], r['dst_type']) for r in primary})
    comparisons = []
    for key in keys:
        group = [r for r in primary if tuple(r[k] for k in ['branch','relation','src_layer','dst_layer','src_type','dst_type']) == key]
        original = next((r for r in group if r['pairing'] == 'original_comparable' and r['count']), None)
        controls = [r for r in group if r['pairing'] == 'shuffled' and r['count']]
        if original is None or len(controls) != 5:
            continue
        cosine = [r['cosine_mean'] for r in controls]; distance = [r['normalized_l2_mean'] for r in controls]
        comparisons.append(dict(dataset=dataset, model=model, **dict(zip(['branch','relation','src_layer','dst_layer','src_type','dst_type'], key))) |
            dict(cosine_difference=original['cosine_mean'] - float(np.mean(cosine)),
                normalized_l2_difference=original['normalized_l2_mean'] - float(np.mean(distance)),
                count=original['count'], n_requests=original['n_requests'], original_cosine=original['cosine_mean'],
                original_normalized_l2=original['normalized_l2_mean'], shuffle_cosine_min=min(cosine), shuffle_cosine_max=max(cosine),
                shuffle_normalized_l2_min=min(distance), shuffle_normalized_l2_max=max(distance)))
    # A short report shows the largest and smallest observed cosine differences
    # in each of the four relations; the CSV retains every physical layer.
    selected = []
    for family in sorted({(r['branch'], r['relation']) for r in comparisons}):
        family_rows = [r for r in comparisons if (r['branch'], r['relation']) == family]
        for item in [min(family_rows, key=lambda r:r['cosine_difference']), max(family_rows, key=lambda r:r['cosine_difference'])]:
            if item not in selected:
                selected.append(item)
    for r in selected:
        lines.append(f'|{r["branch"]}|{r["relation"]}|{r["src_layer"]}→{r["dst_layer"]}|{r["src_type"]}→{r["dst_type"]}|{r["count"]}|{r["original_cosine"]:.6g}|{r["shuffle_cosine_min"]:.6g}…{r["shuffle_cosine_max"]:.6g}|{r["original_normalized_l2"]:.6g}|{r["shuffle_normalized_l2_min"]:.6g}…{r["shuffle_normalized_l2_max"]:.6g}|')
    lines += ['', 'These are descriptive comparisons. Five shuffled repetitions are not five times as many independent requests.',
        'High absolute similarity shared by original and shuffled pairs does not establish an adjacency-specific relationship, a working predictor, or an algorithmic improvement.',
        'Different tasks/models are not pooled, and no task scoring, routing accuracy or throughput is measured.', '']
    if comparisons:
        lines += ['Largest observed original-minus-shuffle cosine differences (descriptive; no significance threshold):']
        for r in sorted(comparisons, key=lambda x: abs(x['cosine_difference']), reverse=True)[:8]:
            lines.append(f'- {r["branch"]} {r["relation"]} L{r["src_layer"]}→L{r["dst_layer"]}: cosine Δ={r["cosine_difference"]:.6g}; normalized-L2 Δ={r["normalized_l2_difference"]:.6g}.')
    unavailable = sum(not x['shuffle_available'] for x in invalid_rows)
    lines += ['', f'Request/group cells with unavailable controls: {unavailable}; see pair_counts.csv for exact reasons and zero/nonfinite counts.', '']
    (output / 'report.md').write_text('\n'.join(lines))
    write_csv(output / 'original_minus_shuffle.csv', comparisons)


def analyze(collection_dir, output_dir, *, seed=42, lease_path=None):
    collection, output = Path(collection_dir).resolve(), Path(output_dir).resolve()
    implementation = {p.name: sha_file(p) for p in [Path(__file__), Path(__file__).with_name('metrics.py'), Path(__file__).with_name('common.py')]}
    check_lease(lease_path)
    completion = read_json(collection / 'complete.json')
    if completion.get('passed') is not True or completion.get('mode') != 'collect':
        raise ValueError('Only a completed formal collection can enter formal analysis')
    metadata = read_json(collection / 'metadata.json'); layers = metadata['layers']
    if not metadata.get('engineering_fixture', False) and not (completion.get('actual_official_checkpoint') is True and completion.get('actual_CUDA') is True):
        raise ValueError('Formal analysis requires an actual official-checkpoint CUDA collection')
    dataset, model = metadata['dataset'], metadata['model_key']
    inputs = {str(collection / name): sha_file(collection / name) for name in ['complete.json', 'metadata.json']}
    if completion.get('metadata_sha256') is not None and completion['metadata_sha256'] != inputs[str(collection / 'metadata.json')]:
        raise ValueError('Native collection metadata no longer matches its commit')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'complete.json').exists():
        previous = read_json(output / 'complete.json')
        if previous.get('collection_dir') != str(collection):
            raise ValueError('Existing analysis collection path changed; use a new output directory')
        if previous.get('implementation_sha256') != implementation:
            raise ValueError('Analysis implementation changed; use a new output directory')
        if previous.get('collection_complete_sha256') != inputs[str(collection / 'complete.json')] or previous.get('seed') != seed:
            raise ValueError('Existing analysis belongs to different inputs or seed')
        for path, sha in previous['output_sha256'].items():
            if sha_file(output / path) != sha:
                raise ValueError('Completed analysis artifact changed')
        for path, sha in read_json(output / 'input_sha256.json').items():
            check_lease(lease_path)
            if sha_file(path) != sha:
                raise ValueError('Completed analysis source artifact changed: ' + path)
        return previous
    receipts = sorted((collection / 'requests').glob('*/complete.json'))
    if len(receipts) != completion['request_count']:
        raise ValueError('Collection request count differs from complete request receipts')
    aggregates = {}; counts = []; request_stats = []; ids = set(); total_decode = 0
    control_path = output / 'control_pairings.jsonl.gz'
    with gzip.open(control_path, 'wt') as pair_log:
        for receipt_path in receipts:
            check_lease(lease_path)
            receipt = read_json(receipt_path); request_id = str(receipt['id'])
            if receipt.get('passed') is not True or request_id in ids or receipt['dataset'] != dataset or receipt['model_key'] != model:
                raise ValueError('Request identity/domain is duplicated or differs from collection')
            ids.add(request_id); inputs[str(receipt_path)] = sha_file(receipt_path)
            if completion.get('identity') is not None and receipt.get('identity') != completion['identity']:
                raise ValueError('Request identity differs from formal collection identity')
            vectors, steps = load_request(collection, receipt, layers, inputs, metadata.get('hidden_size'))
            total_decode += len(steps)
            for group, u, v, source_steps, target_steps in adjacent_pairs(vectors, steps, layers):
                values, valid, invalid = pair_metrics(u, v); original = values[valid]
                base = dict(dataset=dataset, model=model, **group.as_dict())
                bucket = aggregates.setdefault(group, {})
                bucket.setdefault(('original_all', -1), []).append(original)
                identity = [dataset, model, request_id, *group.__dict__.values()]
                permutations, info = shuffle_permutations(source_steps[valid], target_steps[valid], group.relation, seed, identity)
                count_row = base | dict(request_id=request_id, n_decode=len(steps), **invalid,
                    shuffle_available=info['available'], shuffle_unavailable_reason=info['reason'],
                    unique_permutations=info['unique_permutations'], count_fields_may_overlap=True)
                counts.append(count_row)
                request_stats.append(base | dict(request_id=request_id, pairing='original_all', repeat=-1, aggregation='within_request', **summarize_blocks([original], 'pair_pooled')))
                audit = base | dict(request_id=request_id, source_decode_steps=source_steps[valid].tolist(),
                    original_target_decode_steps=target_steps[valid].tolist(), permutations=[p.tolist() for p in permutations], **info)
                pair_log.write(json.dumps(audit, ensure_ascii=False, allow_nan=False) + '\n')
                if not info['available']:
                    continue
                bucket.setdefault(('original_comparable', -1), []).append(original)
                request_stats.append(base | dict(request_id=request_id, pairing='original_comparable', repeat=-1, aggregation='within_request', **summarize_blocks([original], 'pair_pooled')))
                for repeat, permutation in enumerate(permutations):
                    shuffled, ok, shuffled_counts = pair_metrics(u[valid], v[valid][permutation])
                    if not ok.all():
                        raise ValueError('A shuffled pair became numerically invalid; no unequal-sample control is accepted')
                    bucket.setdefault(('shuffled', repeat), []).append(shuffled)
                    request_stats.append(base | dict(request_id=request_id, pairing='shuffled', repeat=repeat, aggregation='within_request', **summarize_blocks([shuffled], 'pair_pooled')))
            del vectors
    if completion.get('n_decode_total') is not None and total_decode != completion['n_decode_total']:
        raise ValueError('Collection decode total differs from committed request traces')
    rows = []
    for group, variants in sorted(aggregates.items()):
        for (pairing, repeat), blocks in sorted(variants.items()):
            for aggregation in ['request_equal', 'pair_pooled']:
                rows.append(dict(dataset=dataset, model=model, **group.as_dict(), pairing=pairing, repeat=repeat,
                    aggregation=aggregation, **summarize_blocks(blocks, aggregation)))
    check_lease(lease_path)
    write_csv(output / 'statistics.csv', rows); write_csv(output / 'request_statistics.csv', request_stats)
    write_csv(output / 'pair_counts.csv', counts)
    plot_statistics(rows, output, dataset, model, lease_path)
    write_report(rows, output, dataset, model, len(ids), counts, engineering_fixture=metadata.get('engineering_fixture', False))
    atomic_json(output / 'input_sha256.json', inputs)
    check_lease(lease_path)
    outputs = {p.name: sha_file(p) for p in output.iterdir() if p.is_file() and p.name != 'complete.json' and not p.name.endswith('.tmp')}
    result = dict(passed=True, dataset=dataset, model_key=model, request_count=len(ids), n_decode_total=total_decode,
        epsilon=EPSILON, metric_compute_dtype='float32', aggregation_primary='request_equal',
        quantile_method='inverse_weighted_empirical_cdf', shuffle_repeats=5, seed=seed,
        source_scope='observed a/m adjacent physical layer or actual decode-step relations only',
        collection_dir=str(collection), implementation_sha256=implementation,
        collection_complete_sha256=inputs[str(collection / 'complete.json')], input_manifest_sha256=sha_file(output / 'input_sha256.json'),
        output_sha256=outputs, completed_at=now(), engineering_fixture=metadata.get('engineering_fixture', False),
        actual_checkpoint_run=bool(completion.get('actual_official_checkpoint') and completion.get('actual_CUDA')),
        prediction_or_task_accuracy_or_throughput_measured=False)
    atomic_json(output / 'complete.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--lease-path', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.collection_dir, args.output_dir, seed=args.seed, lease_path=args.lease_path)))
    except BusinessBusy as error:
        print(str(error), file=sys.stderr); raise SystemExit(75)


if __name__ == '__main__':
    main()
