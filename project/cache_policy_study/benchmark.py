"""CPU microbenchmark for the demand-only metadata replay of observed decode routes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .policies import POLICIES, compile_sim, iter_replay
from .trace import cohorts, read_request


def choose_requests():
    selected, warm = [], []
    counts = Counter()
    for row in cohorts()['development']:
        if row['n_decode'] == 0:
            continue
        category = row['category']
        if counts[category] < 2:
            selected.append(row)
            counts[category] += 1
        elif len(warm) < 2:
            warm.append(row)
    if len(selected) != 16 or len(counts) != 8 or len(warm) != 2:
        raise ValueError('Need two positive-length development requests per category, and two separate warmups')
    return warm, selected


def benchmark(out):
    quotas = json.loads((out/'fixed_layout.json').read_text())['development_only']
    warm, selected = choose_requests()
    requests = []
    for row in warm + selected:
        req = read_request(row)
        requests.append((req.id, req.ids, req.probabilities))
    measured = {r['id'] for r in selected}
    events = sum(r['n_decode'] for r in selected) * 26
    observations = []
    with tempfile.TemporaryDirectory(prefix='moe-metadata-cost-') as tmp:
        worker = compile_sim(tmp)
        for run in range(3):
            offset = 2*run
            order = POLICIES[offset:] + POLICIES[:offset]
            # Fresh simulated caches each round. Warmup requests drive the real
            # metadata, including the frequency tables, in this same worker.
            timings = Counter()
            misses = Counter()
            for rid, answers in iter_replay(worker, order, requests, slots_override=quotas):
                if rid not in measured:
                    continue
                for policy, answer in answers.items():
                    timings[policy] += answer['metadata_ns']
                    misses[policy] += sum(row['misses'] for row in answer['layers'].values())
            for index, policy in enumerate(order):
                observations.append(dict(round=run+1, position=index+1, policy=policy,
                                         measured_requests=len(measured), layer_top6_calls=events,
                                         misses=misses[policy], metadata_ns=timings[policy],
                                         ns_per_layer_top6=timings[policy]/events,
                                         relative_to_lru=timings[policy]/timings['lru']))
    total_lru = sum(r['metadata_ns'] for r in observations if r['policy']=='lru')
    for policy in POLICIES:
        rows = [r for r in observations if r['policy']==policy]
        if len({r['misses'] for r in rows}) != 1:
            raise RuntimeError(f'Different demand misses between timing repeats for {policy}')
        total = sum(r['metadata_ns'] for r in rows)
        observations.append(dict(round='pooled', position='', policy=policy,
                                 measured_requests=len(measured), layer_top6_calls=events*3,
                                 misses=rows[0]['misses']*3, metadata_ns=total,
                                 ns_per_layer_top6=total/(events*3), relative_to_lru=total/total_lru))
    with (out/'metadata_cost.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=observations[0])
        writer.writeheader()
        writer.writerows(observations)
    identity = [{'id':r['id'],'category':r['category'],'decode':r['n_decode'],
                 'trace_sha256':r['trace_sha256']} for r in warm+selected]
    meta = dict(warmup=identity[:len(warm)], measured=identity[len(warm):],
                measured_decode_steps_per_round=events//26, rounds=3,
                cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS,0),
                threads=1, cache_reset='once before warmups each round',
                clock='C++ steady_clock at Replay::request; includes slot lookup, eviction, counters and simulated metadata statistics',
                unit='all physical layers 1..26 including the resident layer; 6 native IDs per layer invocation',
                outside='trace IO, full softmax reconstruction, validation, ID sort, process/IPC, probability transport, H2D and model execution',
                binary_source_sha256=hashlib.sha256(Path(__file__).with_name('cache_replay.cpp').read_bytes()).hexdigest())
    (out/'metadata_cost_setup.json').write_text(json.dumps(meta,indent=2)+'\n')
    for row in observations:
        if row['round']=='pooled':
            print(f"{row['policy']:16} {row['ns_per_layer_top6']:7.1f} ns/layer  {row['relative_to_lru']:.3f}x")


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('/opt/moe/data/results/deepseek_wildchat_expert_cache_policy_v1'))
    benchmark(parser.parse_args().out)
