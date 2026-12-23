"""Confirm frozen weight cache policies on the original, category-contiguous 1600 requests."""
import argparse
import csv
import gzip
from pathlib import Path
import tempfile

import numpy as np

from moe_am.common import read_json, sha_file
from moe_am.wildchat_weight_1600 import OLD, reference, source
from .policies import FIELDS, STANDARD_LAYOUT, compile_sim, iter_replay
from .run import save_csv, save_json
from .trace import REVISION, cohorts


POLICIES = ('lru', 'lfu', 'recent16', 'shared_lru2', 'static_lru')
METRICS = ('events', 'hits', 'misses', 'all6_hits', 'evictions', 'cross_layer_evictions', 'shared_hits')
DEFAULT = Path('/opt/moe/data/results/deepseek_wildchat_expert_cache_policy_v1')


def bootstrap_differences(rows, draws):
    """Eight equal categories, 5 contiguous 40-request blocks per category.

    A no-decode request remains in the original block and has no rate.
    """
    diff = np.asarray(rows, dtype=np.float64).reshape(8, 5, 40)
    sums = np.nansum(diff, axis=-1)
    counts = np.isfinite(diff).sum(axis=-1)
    num = np.take_along_axis(sums[None], draws, axis=2).sum(axis=-1)
    den = np.take_along_axis(counts[None], draws, axis=2).sum(axis=-1)
    means = (num / den).mean(axis=-1)
    return [float(x) for x in np.quantile(means, [.025, .975])]


def run(base):
    job, rows, metadata_hashes, commits, binding = source()
    assert job['model_revision'] == REVISION and len(rows) == 1600
    earlier = cohorts()
    for name in ['id', 'document_group']:
        used = {r[name] for scope in ('development', '17') for r in earlier[scope]}
        if used.intersection(r[name] for r in rows):
            raise ValueError(f'Overlap with development or smaller confirmation cohort: {name}')
    layout_path = base/'fixed_layout.json'
    spec = read_json(layout_path)
    if list(STANDARD_LAYOUT) != spec['original']:
        raise ValueError('Frozen layout budget differs')
    out = base/'confirm1600'
    out.mkdir(exist_ok=True)
    cats = [r['category'] for r in rows]
    assert len(dict.fromkeys(cats)) == 8 and all(cats.count(c) == 200 for c in set(cats))
    order = []
    def routes():
        for i, row in enumerate(rows):
            meta, events = reference(row, i, metadata_hashes, commits)
            n = meta['decode_steps']
            if any(meta[k] != row[k] for k in ('id','document_group','input_ids','category')):
                raise ValueError(f'Input or group identity changed for {row["id"]}')
            if meta['order_sha256'] != binding['order_sha256'] or len(events) != n*26:
                raise ValueError('Incomplete decode or wrong input order')
            order.append(dict(index=i, id=row['id'], category=row['category'],
                              document_group=row['document_group'], decode=n,
                              local_pwc_sha256=meta['local_pwc_sha256'],
                              metadata_sha256=metadata_hashes[row['id']]))
            ids = np.asarray([e['native_selected_experts'] for e in events],
                             dtype=np.uint8).reshape(n,26,6)
            yield row['id'], ids, None

    totals = {p: [] for p in POLICIES}
    summary = []
    positive = []
    with tempfile.TemporaryDirectory(prefix='expert-confirm-') as tmp:
        binary = compile_sim(tmp)
        with gzip.open(out/'by_request_layer.csv.gz','wt',newline='',compresslevel=1) as stream:
            writer = csv.DictWriter(stream, fieldnames=['index','id','category','policy','layer',*FIELDS])
            writer.writeheader()
            for i, (rid, obs) in enumerate(iter_replay(binary, POLICIES, routes(),
                                                       slots_override=spec['development_only'])):
                if rid != rows[i]['id']:
                    raise ValueError('Simulator lost request alignment')
                for p in POLICIES:
                    layers = obs[p]['layers']
                    if layers[1]['misses'] or layers[1]['hits'] != order[i]['decode'] * 6:
                        raise ValueError('Resident layer 1 has a demand miss')
                    for l, metrics in layers.items():
                        writer.writerow(dict(index=i,id=rid,category=cats[i],policy=p,layer=l,**metrics))
                    totals[p].append({k:sum(layers[l][k] for l in range(2,27)) for k in METRICS})
                if (i+1)%200 == 0:
                    print(f'1600 confirmation verified {i+1}/1600',flush=True)
    if len(order) != 1600:
        raise ValueError('Did not replay all requests')
    rng = np.random.default_rng(17)
    draws = rng.integers(0,5,size=(2000,8,5))
    req_stats = []
    for p in POLICIES:
        metrics = totals[p]
        values = {k:sum(row[k] for row in metrics) for k in METRICS}
        for i, m in enumerate(metrics):
            req_stats.append(dict(index=i,id=rows[i]['id'],category=cats[i],policy=p,
                                  decode=order[i]['decode'],**m))
        diffs = [100*(m['hits']-b['hits'])/(6*m['events']) if m['events'] else float('nan')
                 for m,b in zip(metrics,totals['lru'],strict=True)]
        equal_gain = np.nanmean(np.reshape(diffs,(8,200)),axis=1).mean()
        low,high = bootstrap_differences(diffs,draws)
        summary.append(dict(policy=p,requests=1600,requests_with_decode=sum(bool(m['events']) for m in metrics),
                            **values,hit_pct=100*values['hits']/(6*values['events']),
                            all6_pct=100*values['all6_hits']/values['events'],
                            delta_misses=values['misses']-sum(r['misses'] for r in totals['lru']),
                            request_and_category_equal_gain_pp=float(equal_gain),lo_pp=low,hi_pp=high))
    save_csv(out/'by_request.csv.gz',req_stats)
    save_csv(out/'input_order.csv.gz',order)
    save_csv(out/'summary.csv',summary)
    save_json(out/'manifest.json',dict(native_revision=REVISION, job_stream_id=job['stream_id'],
        reference_sha256=binding['reference_sha256'], order_sha256=binding['order_sha256'],
        original_reference=str(OLD/'accuracy/main'), reads='local.pwc native_selected_experts, signed request and block hashes',
        fixed_layout_sha256=sha_file(layout_path), policies=POLICIES, num_requests=len(rows),
        decode_steps=sum(r['decode'] for r in order), selected_layers='2..26, layer 1 resident checked',
        request_and_group_overlap_with_development_and_confirmation=0,
        cuda=False, prefill=False, prefetch=False, includes_decode_step_zero=True,
        bootstraps='2000 paired within-category block resamples of 40 consecutive requests, seed 17',
        notes='Exact decode access order of the original stream. Warm residency across requests. Native 64-way probabilities unavailable.',
        files={p.name:sha_file(p) for p in sorted(out.glob('*.csv*'))},
        sources={p.name:sha_file(p) for p in (Path(__file__),Path(__file__).with_name('policies.py'),
                 Path(__file__).with_name('cache_replay.cpp'))}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=DEFAULT)
    run(parser.parse_args().base)
