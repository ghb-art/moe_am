"""Ablate a one-token recency bonus using only previous native selected expert IDs."""
import argparse
import csv
import gzip
from pathlib import Path
import tempfile

import numpy as np

from moe_am.common import read_json, sha_file
from moe_am.wildchat_weight_1600 import source, reference
from .confirm1600 import DEFAULT, METRICS, bootstrap_differences
from .policies import compile_sim, iter_replay
from .run import save_csv, save_json


def run(base):
    previous = base/'confirm1600'
    sealed = read_json(previous/'manifest.json')
    ref_csv = previous/'by_request.csv.gz'
    if sha_file(ref_csv) != sealed['files'][ref_csv.name]:
        raise ValueError('Previous fixed-policy results changed')
    with gzip.open(ref_csv,'rt') as f:
        baseline = [r for r in csv.DictReader(f) if r['policy'] == 'recent16']
    base_job, rows, metadata_hash, commits, binding = source()
    if (binding['reference_sha256'] != sealed['reference_sha256']
            or binding['order_sha256'] != sealed['order_sha256']
            or base_job['model_revision'] != sealed['native_revision']
            or [r['id'] for r in baseline] != [r['id'] for r in rows]):
        raise ValueError('Source does not match the contiguous 1600 stream')
    def routes():
        for i, row in enumerate(rows):
            meta, events = reference(row,i,metadata_hash,commits)
            n = meta['decode_steps']
            if int(baseline[i]['decode']) != n or meta['order_sha256'] != sealed['order_sha256']:
                raise ValueError('Reference positions or source sequence changed')
            ids = np.asarray([e['native_selected_experts'] for e in events],dtype=np.uint8).reshape(n,26,6)
            # Only for invoking the unchanged replay API. The equal-mass vector can
            # be produced from the six IDs already known at native demand.
            previous_set_proxy = np.zeros((n,26,64),np.float32)
            np.put_along_axis(previous_set_proxy,ids,np.float32(1/6),axis=-1)
            yield row['id'], ids, previous_set_proxy
    out = base/'confirm1600_previous_ids'
    out.mkdir(exist_ok=True)
    metrics = []
    with tempfile.TemporaryDirectory(prefix='expert-proxy-') as tmp:
        binary = compile_sim(tmp)
        for rid, obs in iter_replay(binary,['recent16_prob'],routes()):
            layers=obs['recent16_prob']['layers']
            i=len(metrics); row=baseline[i]
            if rid!=row['id'] or layers[1]['misses']:
                raise ValueError('Native input order or permanently resident layer differs')
            totals = {k:sum(layers[l][k] for l in range(2,27)) for k in METRICS}
            if totals['events']!=int(row['events']):
                raise ValueError('Policy lost events')
            metrics.append(dict(index=i, id=rid, category=row['category'], **totals))
            if len(metrics)%400 == 0:
                print('Previous-ID ablation',len(metrics),flush=True)
    if len(metrics)!=1600:
        raise ValueError('Incomplete replay')
    raw = {k:sum(m[k] for m in metrics) for k in METRICS}
    baseline_misses = sum(int(m['misses']) for m in baseline)
    diffs=[100*(m['hits']-int(b['hits']))/(6*m['events']) if m['events'] else float('nan')
           for m,b in zip(metrics,baseline,strict=True)]
    draws=np.random.default_rng(17).integers(0,5,size=(2000,8,5))
    ci=bootstrap_differences(diffs,draws)
    gain=np.nanmean(np.reshape(diffs,(8,200)),axis=1).mean()
    summary=dict(policy='recent16_previous_ids',reference='recent16',**raw,
                 hit_pct=100*raw['hits']/(6*raw['events']),all6_pct=100*raw['all6_hits']/raw['events'],
                 delta_misses=raw['misses']-baseline_misses,request_and_category_equal_gain_pp=float(gain),
                 lo_pp=ci[0],hi_pp=ci[1])
    save_csv(out/'summary.csv',[summary])
    save_csv(out/'by_request.csv.gz',metrics)
    save_json(out/'manifest.json',dict(source_ref=sealed['reference_sha256'],
        order_sha256=sealed['order_sha256'], raw_probabilities=False,model_rerun=False,
        same_request_previous_decode_selected_ids='equal 1/6 per last native Top6 ID, 0 for the other 58',
        first_decode='no previous request probabilities/ID bonus', attached_to='recent16_prob existing kernel',
        equivalent_retention='recent16_count + valid_window_length * previous_step_membership',
        frozen_recent16_manifest_sha256=sha_file(previous/'manifest.json'),
        all_1600=True, cpu_only=True, layout='original 895 with resident physical layer 1',
        files={p.name:sha_file(p) for p in sorted(out.glob('*.csv*'))},
        scripts={p.name:sha_file(p) for p in (Path(__file__),Path(__file__).with_name('confirm1600.py'),
                 Path(__file__).with_name('policies.py'),Path(__file__).with_name('cache_replay.cpp'))}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=DEFAULT)
    run(p.parse_args().base)
