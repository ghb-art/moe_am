"""DeepSeek: causal, variable-size retrieval groups on held-out native decode traces.

Static and adaptive partitions are cost-model pilots, not end-to-end timing.
No GPU state or future route is an input to the policy.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter_ns as clock
from unittest.mock import patch
import csv
import gzip
import json
import numpy as np
import torch

from . import deepseek_shifted_groups as shifted
from .common import atomic_json, digest, read_json, sha_file
from .history_bitwidth_codec import row_states
from .paired_residual_replay import audit_trace
from .residual_increment_replay import request_input
from .retrace_hyperparams import ROOT, stream
from .retrace_hyperparam_replay import cases, deepseek_bank, deepseek_plans
from .wildchat_ready_cpu import scheduling_order

OUT = ROOT.parent / 'deepseek_retrace_dynamic_quick_v1'
REF = ROOT / 'replay/deepseek'
N, K, CAL = 26, 6, 32
CONFIG = cases('deepseek')['alpha100']
FIXED = {g[0]: g[-1] for g in CONFIG['groups']}


def costs(rows):
    ys = []
    for width in range(1, 5):
        old = read_json(REF / f'case-group{width}.json')['requests'][:CAL]
        assert [r['id'] for r in old] == [r['id'] for r in rows[:CAL]]
        ys.append(np.mean([r['cpu_ms_per_token'] for r in old]))
    cost = np.polyfit([26, 13, 9, 7], ys, 1)[0]
    durations, ids = [], []
    for receipt in sorted((ROOT/'diagnostics/system/score20/requests').glob('*.json')):
        row = read_json(receipt)
        ids.append(row['id'])
        assert sha_file(row['trace_path']) == row['trace_sha256']
        with gzip.open(row['trace_path']) as f:
            trace = json.load(f)

        durations.extend((x[5]-x[4])/1000 for x in trace['copies'] if not x[3])
    assert set(ids) == {r['id'] for r in rows[:8]}
    d = read_json(ROOT/'diagnostics/metrics.json')['score20']
    assert {r['id'] for r in d['requests']} == set(ids) and d['unknown_per_token']==0
    waits = [r['wait_ms_per_token'] for r in d['requests']]
    return dict(search_ms=float(cost), wait_ms_per_token=float(np.mean(waits)),
                proxy_ms_per_hit=float(np.mean(waits)/(N*K)), copy_ms=float(np.mean(durations)),
                calibration_cpu_ms=list(map(float, ys)), diagnostic_requests=ids)


def lookup(model, row, t, h, z):
    p = model.projections[h]
    base = p.base(z)
    keys, valid, _ = p.residual_key(base)
    assert all(valid)
    state = model.state
    w = state.match(h-1, *keys.numpy(), request_id=row['id'], group=row['document_group'],
                    step=t, cutoff=state.sequence)
    assert not w['fallback_reason'] and w['publish_seq'] <= state.sequence
    if w['source'] == 'fine':
        c = w['coordinate']
        assert c['decode_step'] >= 1
        if c['request_id'] == row['id']:
            assert c['decode_step'] < t
        else:
            assert c['document_group'] != row['document_group']
    return w, base, keys[0]


def coarse_deltas(data, gate, model):
    arrays, _, phases = data
    raw = (torch.from_numpy(arrays['values_m']).view(torch.bfloat16)[:, :N].float()
           + torch.from_numpy(arrays['values_a']).view(torch.bfloat16)[:, 1:N+1].float()).cumsum(1)
    zero = torch.zeros(())
    delta = {}
    for j in range(1, N+1):
        delta[1, j] = model.projections[j].contribution(raw[:, j-1], zero)
        y = gate.project(j, phases[j])
        for h in range(2, j+1):
            delta[h, j] = y - gate.project(j, phases[h-1])
    assert len(delta) == N*(N+1)//2 and all(x.isfinite().all() for x in delta.values())
    return delta


class FineRow:
    """Materialize fine deltas only when read. Never share mutable rows across arms."""
    def __init__(self, z, a, m):
        self.z = z.clone()
        self.prefix = (a[1:].float() + m[:-1].float()).cumsum(0)
        self.cache = {}

    def delta(self, h, j, proj):
        key = (h, j)
        if key not in self.cache:
            if h == 1:
                val = proj.contribution(self.prefix[j-1], self.prefix.new_zeros(()))
            else:
                val = proj.base(self.z[j]) - proj.base(self.z[h-1])
            self.cache[key] = val.reshape(-1)
        return self.cache[key]


class History:
    def __init__(self, model, coarse):
        self.model, self.coarse = model, coarse
        self.fine = {}
        self.state = model.state
        self.heads = tuple(self.state.target_layers)
        ones = np.ones(len(self.heads), dtype=bool)
        self.flags = row_states(ones, ~ones, ones, ~ones, ones, ones)

    def forecast(self, winner, h, j, source, anchor):
        model = self.model
        p = model.projections[j]
        base = anchor if h == j else p.base(source)
        i = winner['row']
        if winner['source'] == 'coarse':
            delta = self.coarse[h, j][i]
        else:
            delta = self.fine[i].delta(h, j, p)
        ids, scores, _ = model.rank(j, base, delta, 1.)
        return tuple(scheduling_order(ids.tolist(), scores.tolist()))

    def publish(self, row, t, z, a, m, keys):
        # Only complete real observations can be published. Never re-use a
        # forward key for any layer other than that exact source/target pair.
        arr = np.empty((len(self.heads), 64), np.float32)
        for i, h in enumerate(self.heads):
            if h in keys:
                key = keys[h]
            else:
                p = self.model.projections[h]
                ks, valid, _ = p.residual_key(p.base(z[h-1]))
                assert all(valid)
                key = ks[0]
            arr[i] = key.numpy()
        coord = dict(request_id=row['id'], document_group=row['document_group'],
                     category=row['category'], decode_step=t)
        record = dict(a=a.view(torch.uint16).numpy(), m=m.view(torch.uint16).numpy(),
                      keys_a=arr, keys_m=arr, flags=self.flags)
        out = self.state.commit(record, coord)
        if not t:
            assert out['reason'] == 'first_decode_not_candidate'
        else:
            assert out['action'] == 'insert'
            self.fine[out['slot']] = FineRow(z, a, m)


def read_trace(row, embedding):
    trace, more = request_input('development', row, embedding, lambda: None)
    audit_trace(row, trace, more)
    z = torch.cat([more['residual_z0'][:, None], trace['router_residual']], 1)
    a = torch.cat([more['attention_a0'][:, None], trace['a']], 1)
    m = torch.cat([trace['dense_m0'][:, None], trace['ffn'][:, :N]], 1)
    assert all(torch.isfinite(x).all() for x in (z, a, m))
    labels = [[set(g) for g in step] for step in trace['expert_ids'].tolist()]
    return z, a, m, labels


def calibration(rows, embedding, history):
    # All counterfactual suffixes use the same bank before publication.
    # Only one lookup per candidate start and a single token commit.
    gains, scores = [], []
    for index, row in enumerate(rows):
        Z, A, M, labels = read_trace(row, embedding)
        for t, z in enumerate(Z):
            hit = np.zeros((N, N), dtype=np.int8)
            sim, keys = [], {}
            for h in range(1, N+1):
                w, base, keys[h] = lookup(history.model, row, t, h, z[h-1])
                sim.append(w['score'])
                for j in range(h, N+1):
                    ids = history.forecast(w, h, j, z[h-1], base)
                    hit[h-1, j-1] = len(labels[t][j-1].intersection(ids))
            history.publish(row, t, z, A[t], M[t], keys)
            if t:
                scores.append(sim)
                gains.append(hit)
        if (index+1) % 4 == 0:
            print('calibrated', index+1, len(rows), flush=True)
    return np.stack(gains), np.asarray(scores)


def choose(h, mean_hits, future, penalty):
    # Indices in the DP are zero-based. Future is the minimum expected
    # remaining cost without knowing the next anchor's similarity.
    costs = penalty + np.cumsum(K-mean_hits[h:]) + future[h+1:]
    end = h+int(costs.argmin())+1
    return end, float(costs[end-h-1])


def policy(hit, score, penalty):
    """Return an unconditional optimum and a conditional stopping policy.

    At a head, its Top-1 score is already observed. For later layers, the
    previous-but-one real Gate is available before the new source's Gate.
    """
    avg = hit.mean(0)
    future = np.zeros(N+1)
    static = {}
    for h in reversed(range(N)):
        static[h+1], future[h] = choose(h, avg[h], future, penalty)
    cuts = np.quantile(score, [1/3, 2/3], axis=0).T
    ends, stop = {}, {}
    for h in range(N):
        bins = np.searchsorted(cuts[h], score[:, h], side='right')
        for b in range(3):
            mask = bins == b
            subset = hit[mask, h, :]
            mean = subset.mean(0) if len(subset) else avg[h]
            end, _ = choose(h, mean, future, penalty)
            ends[h+1, b] = end
            for j in range(h+2, end):
                # Redecide only for not-yet-issued layers. The last observed
                # Gate is j-2 (when deciding for zero-based target j).
                for observed in range(K+1):
                    part = subset[subset[:, j-2] == observed]
                    expected = (part[:, j:end].sum(0) + 32*mean[j:end]) / (len(part)+32)
                    keep = (K-expected).sum() + future[end]
                    stop[h+1, b, j+1, observed] = bool(future[j] < keep)
    return static, cuts.tolist(), ends, stop


def first_heads(ends):
    h, heads = 1, []
    while h <= N:
        heads.append(h)
        h = ends[h]+1
    return tuple(heads)


def make_model(prepare, heads):
    case = dict(CONFIG, groups=[list(range(i, j)) for i,j in zip(heads, (*heads[1:], N+1))])
    plan = deepseek_plans({'x': case})['x']
    with patch.object(shifted, 'PLAN', plan):
        return prepare(plan, case)[0]


def study(rows, embedding, prepare, data, gate):
    assert not torch.cuda.is_available()
    assert len(rows)==80 and len({row['document_group'] for row in rows})==80
    assert set(Counter(r['category'] for r in rows[:CAL]).values()) == {4}
    assert set(Counter(r['category'] for r in rows[CAL:]).values()) == {6}
    c = costs(rows)
    print('price', c, flush=True)
    all_heads = tuple(range(1, N+1))
    model = make_model(prepare, all_heads)
    coarse = coarse_deltas(data, gate, model)
    print('coarse', len(coarse), flush=True)
    cache = OUT / 'calibration.npz'
    if not cache.exists():
        hit, score = calibration(rows[:CAL], embedding, History(model, coarse))
        np.savez_compressed(cache, hits=hit, scores=score)
    with np.load(cache) as f:
        hit, score = f['hits'], f['scores']
    test(rows, embedding, prepare, coarse, c, hit, score)


def run_one(hist, policy_table, mode, row, data):
    Z, A, M, labels = data
    static, cuts, ends, stop = policy_table
    times, records, events, layouts = [], [], {}, []
    for t, z in enumerate(Z):
        preds, bounds, keys = [], [], {}
        h, interruptions, feedback_ns = 1, 0, 0
        start = clock()
        while h <= N:
            w, base, keys[h] = lookup(hist.model, row, t, h, z[h-1])
            if mode == 'eight':
                end = FIXED[h]
            elif mode == 'static':
                end = static[h]
            else:
                b = int(w['score'] >= cuts[h-1][0]) + int(w['score'] >= cuts[h-1][1])
                end = ends[h, b]
            for j in range(h, end+1):
                if mode == 'feedback' and j >= h+2:
                    # At the post-attention state of layer j-1, the latest
                    # observable real route is j-2. Never inspect j-1 or j.
                    t0 = clock()
                    prev = len(labels[t][j-3].intersection(preds[j-3]))
                    split = stop[h, b, j, prev]
                    feedback_ns += clock()-t0
                    if split:
                        interruptions += 1
                        end = j-1
                        break
                preds.append(hist.forecast(w, h, j, z[h-1], base))
            bounds.append(end)
            h = end+1
        forecast = clock()
        hist.publish(row, t, z, A[t], M[t], keys)
        done = clock()
        assert len(preds)==N and len(keys)==len(bounds)
        layouts.append(tuple(bounds))
        times.append([(forecast-start)/1e6, (done-forecast)/1e6, feedback_ns/1e6])
        # All quality calculations outside timed sections.
        hits = [len(route.intersection(pred)) for route, pred in zip(labels[t], preds, strict=True)]
        for j, pred in enumerate(preds, 1):
            assert len(set(pred)) == K
            events[t, j] = pred
        records.append(dict(id=row['id'], step=t, arm=mode, ends='-'.join(map(str, bounds)),
                            groups=len(bounds), early_splits=interruptions,
                            hits=sum(hits), full=hits.count(K), hits_by_layer=''.join(map(str,hits))))
    ms = np.mean(times, axis=0)
    def acc(key, denom):
        return 100*np.mean([s[key] for s in records[1:]])/denom
    result = dict(id=row['id'], arm=mode, category=row['category'], steps=len(records),
                  recall=float(acc('hits',K*N)), exact=float(acc('full',N)),
                  cold_recall=100*records[0]['hits']/(N*K),
                  searches=float(np.mean([r['groups'] for r in records])),
                  changes=float(np.mean([a!=b for a,b in zip(layouts,layouts[1:])])),
                  splits=float(np.mean([r['early_splits'] for r in records])),
                  cpu_forecast_ms=float(ms[0]), cpu_history_ms=float(ms[1]), cpu_total_ms=float(ms[0]+ms[1]),
                  feedback_ms=float(ms[2]), forecast_sha256=digest(list(events.items())))
    return result, records


def test(rows, embedding, prepare, coarse, c, hit, score):
    reference = read_json(REF/'case-alpha100.json')['requests']
    price = c['search_ms']/c['proxy_ms_per_hit']
    main = policy(hit, score, price)
    cheap = policy(hit, score, price*4)
    print('static',first_heads(main[0]),'sensitivity',first_heads(cheap[0]))
    rules = {'eight':main, 'static':main, 'adaptive':main, 'feedback':main, 'quarter':cheap}
    def heads(mode):
        if mode == 'eight':
            return tuple(FIXED)
        if mode == 'static':
            return first_heads(main[0])
        return tuple(range(1, N+1))
    banks = {m:History(make_model(prepare, heads(m)), coarse) for m in rules}
    requests, records = [], []
    modes = list(rules)
    equal = []
    for i, row in enumerate(rows):
        data = read_trace(row, embedding)
        # All streams start cold, preserving their own policy's LRU state.
        shift = i%len(modes)
        for mode in modes[shift:]+modes[:shift]:
            result, raw = run_one(banks[mode], rules[mode], mode, row, data)
            if mode == 'eight':
                ref = reference[i]
                assert row['id'] == ref['id']
                equal.append(ref['forecast_sha256']==result['forecast_sha256'])
                if not equal[-1]:
                    raise RuntimeError((i,ref['recall'],result['recall'],ref['exact'],result['exact'],result['forecast_sha256']))
            if i>=CAL:
                requests.append(result)
                records.extend(raw)
        if (i+1)%8==0:
            print('paired',i+1, 'verified',sum(equal),flush=True)
    save(rows, c, requests, records, rules, equal, price)


def save(rows, c, requests, records, rules, equal, price):
    import shutil
    for name, table in [('requests',requests),('tokens',records)]:
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    atomic_json(OUT/'config.json',dict(calibration=[r['id'] for r in rows[:CAL]],test=[r['id'] for r in rows[CAL:]],
                conditions=CONFIG, costs=c, price=price, static_heads=first_heads(rules['static'][0]),
                reference_matches=sum(equal), trace_shas=[r['trace_sha256'] for r in rows],
                baseline_path=str(REF/'case-alpha100.json'), source=sha_file(__file__)))
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    print('DONE',OUT,flush=True)


def main():
    _, rows = stream()
    original = shifted.collect_residuals
    memo = {}

    def capture(*args):
        out = original(*args)
        if len(out[1]) == CONFIG['coarse']:
            memo.update(data=out, gate=args[-2])
        return out

    OUT.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode(), patch.object(shifted,'collect_residuals',capture), \
            deepseek_bank(lambda:None, lambda *a:None, rows) as (embedding, prepare):
        study(rows, embedding, prepare, **memo)


if __name__ == '__main__':
    main()
