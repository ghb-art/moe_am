"""Independent held-out WildChat replay for interchangeable 2000-row banks.

This is CPU-only scientific replay, not inference or a prefetch timing test.
The old capture, predictor, gamma-only route and FIFO64 code remain untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import statistics
import time

from .common import atomic_json, check_lease, now, sha_file
from . import wildchat_oneahead_replay as replay

ROOT = Path('/opt/moe/data/results/deepseek_coarse_maxdiv_2000_v1').resolve()
BASELINE = Path('/opt/moe/data/results/deepseek_coarse_diverse_2000_v1/bank').resolve()
CAPTURE = Path('/opt/moe/data/results/deepseek_wildchat_oneahead_v1').resolve()
METRICS = ('recall_at_6', 'exact_match', 'mean_retrieval_similarity', 'fallback_rate')


class FlexibleStreamHistory(replay.StreamHistory):
    """The identical causal stream adapter, accepting exactly 2000 coarse rows."""
    def __init__(self, arrays, coordinates, context, *, arm, lease):
        from .fifo_capacity_core import _bank_arrays
        replay.require(arm in replay.ARMS, 'Only original coarse or FIFO64 policy')
        self.arrays, self.coordinates, self.context = _bank_arrays(arrays), tuple(coordinates), context
        replay.require(len(self.coordinates) == 2000, 'Use exactly 2000 fixed coarse representatives')
        self.arm, self.lease = arm, lease
        self.coarse_ids = frozenset(str(c['request_id']) for c in coordinates)
        self._request = None
        self.reset_stream()


def _mean(values):
    values = [x for x in values if x is not None]
    return statistics.mean(values) if values else None


def summarize_events(events, row, *, mode, bank):
    """Aggregate within request then target layer, first decode kept separate."""
    grouped = defaultdict(list)
    for e in events:
        grouped[e['scope'], e['target_layer']].append(e)
    layers, requests = [], []
    for scope in replay.SCOPES:
        for layer in replay.TARGETS:
            part = grouped[scope, layer]
            scores = [float(e['score']) for e in part if e.get('score') is not None]
            if any(not math.isfinite(x) for x in scores):
                raise ValueError('A similarity score is non-finite')
            layers.append(dict(bank=bank, mode=mode, request_id=row['id'], category=row['category'],
                scope=scope, target_layer=layer, n_events=len(part),
                recall_at_6=_mean([e['recall_at_6'] for e in part]),
                exact_match=_mean([e['exact_match'] for e in part]),
                mean_retrieval_similarity=_mean(scores), similarity_events=len(scores),
                fallback_rate=_mean([int(e['fallback_reason'] is not None) for e in part]),
                fine_selected_rate=_mean([int(e.get('candidate_source') == 'fine') for e in part])))
        subset = [x for x in layers if x['scope'] == scope and x['n_events']]
        requests.append(dict(bank=bank, mode=mode, request_id=row['id'], category=row['category'],
            scope=scope, n_events=sum(x['n_events'] for x in subset), valid_layers=len(subset),
            similarity_events=sum(x['similarity_events'] for x in subset),
            **{name: _mean([x[name] for x in subset]) for name in (*METRICS, 'fine_selected_rate')}))
    return layers, requests


def summarize_requests(rows, categories):
    """Equal request weight within category; equal categories in the overall."""
    result = []
    for scope in replay.SCOPES:
        classes = []
        for category in categories:
            own = [x for x in rows if x['scope'] == scope and x['category'] == category and x['n_events']]
            item = dict(scope=scope, category=category, requests=len(own),
                        n_events=sum(x['n_events'] for x in own),
                        **{m: _mean([x[m] for x in own]) for m in (*METRICS, 'fine_selected_rate')})
            result.append(item)
            if own:
                classes.append(item)
        result.append(dict(scope=scope, category='all', requests=sum(x['requests'] for x in classes),
            n_events=sum(x['n_events'] for x in classes),
            **{m: _mean([x[m] for x in classes]) for m in (*METRICS, 'fine_selected_rate')}))
    return result


def compare_requests(old, new, categories, *, draws=2000, seed=17):
    """Paired category-stratified request bootstrap; each request is a cluster."""
    keyed = []
    for rows in (old, new):
        d = {(r['scope'], r['request_id']): r for r in rows}
        if len(d) != len(rows):
            raise ValueError('Duplicate request/scope records')
        keyed.append(d)
    left, right = keyed
    if set(left) != set(right):
        raise ValueError('Held-out request/scope sets must be identical')
    for key in left:
        if any(left[key][k] != right[key][k] for k in ('category', 'n_events', 'valid_layers')):
            raise ValueError('Request category, number of events or layers differs')
    result = []
    for scope in replay.SCOPES:
        for metric in METRICS:
            groups = {}
            for category in categories:
                pairs = [(left[k][metric], right[k][metric]) for k in sorted(left)
                         if k[0] == scope and left[k]['category'] == category
                         and left[k][metric] is not None and right[k][metric] is not None]
                if pairs:
                    groups[category] = pairs
            rng = random.Random(seed)
            def average(which):
                return _mean([_mean([p[which] for p in group]) for group in groups.values()])
            old_avg, new_avg = average(0), average(1)
            samples = []
            for _ in range(draws):
                if not groups:
                    break
                means = []
                for pairs in groups.values():
                    draw = [pairs[rng.randrange(len(pairs))] for _ in pairs]
                    means.append(statistics.mean(b-a for a, b in draw))
                samples.append(statistics.mean(means))
            samples.sort()
            def quantile(q):
                if not samples: return None
                x = (len(samples)-1)*q
                lo, hi = math.floor(x), math.ceil(x)
                return samples[lo] + (samples[hi]-samples[lo])*(x-lo)
            result.append(dict(scope=scope, metric=metric, baseline=old_avg, spread=new_avg,
                difference=None if old_avg is None else new_avg-old_avg,
                ci95_low=quantile(.025), ci95_high=quantile(.975),
                paired_requests=sum(map(len, groups.values())), category_count=len(groups),
                draws=len(samples), bootstrap_seed=seed))
    return result


def _write_csv(path, rows):
    rows = list(rows)
    if not rows: raise ValueError('No result rows to publish')
    temp = path.with_name('.' + path.name + '.partial')
    if temp.exists() or path.exists(): raise FileExistsError(path)
    with temp.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction='raise')
        writer.writeheader(); writer.writerows(rows)
    temp.replace(path)


def validate_disjoint(coordinates, rows):
    eval_ids, eval_groups = {r['id'] for r in rows}, {r['document_group'] for r in rows}
    if any(c['request_id'] in eval_ids or c['document_group'] in eval_groups for c in coordinates):
        raise ValueError('Validation request or its source group appears in the bank')


def all_pairs_mean(bank, guard=lambda: None):
    """FP64 mean of every unordered pair, with the 25x2 joint cosine rule.

    For normalized vectors the ordered off-diagonal dot sum is exactly
    ``dot(sum(x),sum(x))-sum(dot(x_i,x_i))``. Apply it separately to each
    branch/layer before averaging, without allocating a quadratic score table.
    """
    import numpy as np
    left, right = bank['keys_a'], bank['keys_m']
    if left.ndim != 3 or right.shape != left.shape or left.shape[1] < 2:
        raise ValueError('Expected paired nonempty [layer, record, expert] keys')
    layers, n, _ = left.shape
    total = 0.0
    for branch in (left, right):
        for li in range(layers):
            guard()
            x = np.asarray(branch[li], dtype=np.float64)
            norm = np.sqrt(np.einsum('ij,ij->i', x, x, optimize=False))
            if not np.isfinite(x).all() or not np.isfinite(norm).all() or (norm <= 0).any():
                raise ValueError('Invalid or zero key cannot enter all-pair similarity')
            x = x / norm[:, None]
            summed = x.sum(axis=0, dtype=np.float64)
            total += float(np.dot(summed, summed) - np.einsum('ij,ij->', x, x, optimize=False))
    return dict(records=n, pairs=n*(n-1)//2, mean=float(total / (2*layers*n*(n-1))),
                formula='FP64 mean over unordered record pairs, 25 target layers, and two normalized key cosines')


def _read_sealed_requests(folder):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(ROOT/'validation'):
        raise ValueError('Comparison input must be in the new validation directory')
    complete = json.loads((folder/'complete.json').read_text(encoding='utf-8'))
    if not complete.get('passed') or complete.get('n_requests') != 80:
        raise ValueError('Comparison requires a completed full 80-request replay')
    for name, expected in complete['output_sha256'].items():
        if sha_file(folder/name) != expected:
            raise ValueError('Comparison input file changed: ' + name)
    with (folder/'by_request.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for name in ('n_events','valid_layers','similarity_events'):
            row[name] = int(row[name])
        for name in (*METRICS, 'fine_selected_rate'):
            row[name] = None if row[name] == '' else float(row[name])
    return complete, rows


def publish_comparison(baseline_folder, spread_folder, output, *, categories):
    """Seal category-stratified paired accuracy/coverage deltas for one mode."""
    old, a = _read_sealed_requests(baseline_folder)
    new, b = _read_sealed_requests(spread_folder)
    if (old['bank'] != 'baseline' or new['bank'] != 'spread' or old['mode'] != new['mode']
            or old['coarse_records'] != new['coarse_records'] or old['ordered_ids'] != new['ordered_ids']
            or any(old[k] != new[k] for k in ('source_capture_sha256','source_inputs_sha256',
                                                'source_review_sha256','model_revision'))):
        raise ValueError('Baseline and spread streams are not identical paired conditions')
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT/'validation') or (output.exists() and any(output.iterdir())):
        raise ValueError('Comparison requires an empty independent validation directory')
    output.mkdir(parents=True, exist_ok=True)
    result = compare_requests(a, b, categories, draws=2000, seed=17)
    _write_csv(output/'paired_comparison.csv', result)
    receipt = dict(passed=True, mode=old['mode'], bootstrap='2000 request-level, stratified by category',
        baseline_complete_sha256=sha_file(Path(baseline_folder)/'complete.json'),
        spread_complete_sha256=sha_file(Path(spread_folder)/'complete.json'),
        comparison_sha256=sha_file(output/'paired_comparison.csv'), rows=result, at=now())
    atomic_json(output/'complete.json', receipt)
    return receipt


def run(bank_name, mode, output, lease, *, bank_path=None):
    import torch
    from . import wildchat_oneahead_bench as experiment
    from .wildchat_oneahead_evaluate import _inputs
    from .coarse_replay import context
    from .prefetch_residual_native import load as load_residual
    from .wildchat_bank import memory_snapshot
    if bank_name not in ('baseline', 'spread') or mode not in replay.ARMS:
        raise ValueError('Unknown bank or original FIFO mode')
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / 'validation'):
        raise ValueError('Evaluation outputs must stay within the new independent results directory')
    if (output / 'complete.json').exists():
        raise FileExistsError('Completed output is immutable')
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError('Nonempty output directory is not a completed request; preserve it')
    if torch.__version__ != '2.11.0+cu130' or torch.get_num_threads() != 1 or torch.cuda.is_initialized():
        raise ValueError('Run the fixed one-thread CPU-only environment')
    guard = lambda: check_lease(lease)
    guard(); started = time.monotonic()
    rows, inputs, manifest, manifest_path = _inputs(experiment)
    categories = tuple(experiment.CATEGORIES)
    if len(rows) != 80 or Counter(r['category'] for r in rows) != Counter({x:10 for x in categories}):
        raise ValueError('The original reviewed eight-category 80-request split changed')
    if bank_name == 'baseline':
        if bank_path is not None and Path(bank_path).resolve() != BASELINE:
            raise ValueError('Baseline must be the verified previous 2000-row bank')
        from .coarse_diverse_storage import load_split_bank
        path = BASELINE
        arrays, coordinates, bank_audit = load_split_bank(path)
    else:
        if bank_path is None: raise ValueError('Specify the verified new spread bank path')
        path = Path(bank_path).resolve()
        if not path.is_relative_to(ROOT): raise ValueError('Spread bank must be in new independent root')
        from .coarse_maxdiv_bank import load_bank
        arrays, coordinates, bank_audit = load_bank(path, guard=guard)
    guard()
    if len(coordinates) != 2000:
        raise ValueError('Comparison requires two 2000-row histories')
    validate_disjoint(coordinates, rows)
    geometry = all_pairs_mean(arrays, guard=guard)
    ctx, residual = context(experiment.MODEL), load_residual()
    history = FlexibleStreamHistory(arrays, coordinates, ctx, arm=mode, lease=lease)
    history._wildchat_residual_module = residual
    # The independently implemented old native/NumPy matcher confirms this
    # bank's causal adapter before either mode's full stream begins.
    audit_history = FlexibleStreamHistory(arrays, coordinates, ctx, arm='coarse_only', lease=lease)
    audit_history._wildchat_residual_module = residual
    audits = []
    for row in rows[:2]:
        guard()
        raw = replay.load_request(row, CAPTURE/'collection')
        check = replay.audit_coarse_reference(audit_history, row, raw, max_steps=2, lease=lease)
        if not check['passed']: raise ValueError('Independent coarse reference audit failed')
        audits.append({'request_id': row['id'], **check})
        del raw
    del audit_history
    output.mkdir(parents=True, exist_ok=True)
    layers, requests = [], []
    history.reset_stream()
    for position, row in enumerate(rows, 1):
        guard()
        data = replay.load_request(row, CAPTURE/'collection')
        result = replay.replay(history, row, data, audit=False, lease=lease)
        one_layer, one_request = summarize_events(result['events'], row, mode=mode, bank=bank_name)
        layers.extend(one_layer); requests.extend(one_request)
        del data, result
        if position % 10 == 0:
            print(json.dumps({'phase':'accuracy_replay', 'bank':bank_name,
                              'mode':mode, 'complete_requests':position, 'total':len(rows)}), flush=True)
    guard()
    _write_csv(output/'by_request_layer.csv', layers)
    _write_csv(output/'by_request.csv', requests)
    summary = summarize_requests(requests, categories)
    _write_csv(output/'summary.csv', summary)
    value = dict(passed=True, bank=bank_name, bank_path=str(path), bank_audit=bank_audit,
        mode=mode, coarse_records=2000, fifo_capacity=64 if mode=='coarse_fifo64' else 0,
        fifo_policy='empty before stream; persists across completed requests; complete true token commits only',
        order='seed17 shuffled sorted IDs', ordered_ids=[r['id'] for r in rows],
        n_requests=80, main_excludes_decode0=True, first_decode_reported=True,
        model_revision=replay.MODEL_REVISION, source_capture_sha256=sha_file(manifest_path),
        source_inputs_sha256=inputs['sha256'], source_review_sha256=inputs['review_sha256'],
        output_sha256={name:sha_file(output/name) for name in ('by_request_layer.csv','by_request.csv','summary.csv')},
        independent_coarse_reference_audits=audits, cpu_only=True,
        cuda_initialized=bool(torch.cuda.is_initialized()), memory=memory_snapshot(),
        full_bank_all_pairs_geometry=geometry,
        coverage_definition='FP32 two-key mean cosine of the selected legal coarse/FIFO match; not recall or population coverage',
        elapsed_seconds=time.monotonic()-started, at=now())
    if value['cuda_initialized']: raise RuntimeError('CUDA unexpectedly initialized')
    atomic_json(output/'complete.json', value)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', choices=('baseline','spread'), required=True)
    parser.add_argument('--mode', choices=replay.ARMS, required=True)
    parser.add_argument('--bank-path', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lease', type=Path, required=True)
    args=parser.parse_args()
    value=run(args.bank,args.mode,args.output,args.lease,bank_path=args.bank_path)
    print(json.dumps({'passed':value['passed'],'bank':args.bank,'mode':args.mode,
                      'requests':value['n_requests']}), flush=True)


if __name__=='__main__':
    main()
