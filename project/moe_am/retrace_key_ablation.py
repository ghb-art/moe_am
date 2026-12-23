"""CPU-only, matched retrieval key ablation on the archived WildChat motivation cohort."""
import argparse
import csv
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from torch.nn.functional import linear

from moe_am.retrace_key_stats import METHODS, summarize
from moe_am.retrace_unified_history import nearest, RecentRows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/motivation_wild160'))
import sources as src
import replay as old

OUT = src.R / 'deepseek_retrace_key_ablation160_v1'
ARCHIVE = src.R / 'retrace_motivation_wild160_v1'
REF = ARCHIVE / 'full/deepseek'
RANK = src.R / 'retrace_motivation_rank160_v1'
B_CONFIG = src.R / 'deepseek_retrace_prefill_wildchat1600_v1/full/B/config.json'
C, F, DIM = 384, 64, (2048, 64, 64, 64)
REPS = 4


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def checked(root, path):
    hashes = {name: digest for digest, name in (line.split('  ', 1)
              for line in (root / 'SHA256SUMS').read_text().splitlines())}
    digest = src.sha(path)
    assert digest == hashes[str(path.relative_to(root))], path
    return digest


def control(x):
    cfg = src.read(B_CONFIG)
    assert cfg['model_revision'] == x.info['revision']
    assert cfg['groups'] == x.info['groups'] and cfg['prefill_arm'] == 'B'
    assert (cfg['scale'], cfg['coarse_records'], cfg['fine_records'], cfg['top_k']) == (1, C, F, 6)
    assert src.read(Path(cfg['model_directory']) / 'config.json')['rms_norm_eps'] == 1e-6
    receipts = {str(B_CONFIG): src.sha(B_CONFIG)}
    for p in [REF/'manifest.json', REF/'groups_history.npz', REF/'exp2.csv',
              *(REF/f's{s:02}.npz' for s in x.groups)]:
        receipts[str(p)] = checked(ARCHIVE, p)
    receipts[str(RANK/'snapshots.npz')] = checked(RANK, RANK/'snapshots.npz')
    meta = src.read(REF/'manifest.json')
    assert x.coords == list(map(tuple, meta['coords'][:C+x.n]))
    assert x.info['traces'] == meta['traces'][:len(x.info['traces'])]
    with np.load(RANK/'snapshots.npz') as f:
        snapshots = f['groups'][:x.n].copy()
    with np.load(REF/'groups_history.npz') as h:
        assert h['heads'].tolist() == list(x.groups)
        winners = h['ids'][:, :x.n, 0]
        sims = h['similarity'][:, :x.n, 0]
        changes = h['changes'][:x.n]

    # Reconstruct and validate the reference policy. The alternative arms never touch it.
    current = np.full(F, -1, np.int16)
    insert = np.full(x.n, -1, np.int16)
    lru = RecentRows()
    for i, (rid, t) in enumerate(x.coords[C:]):
        assert np.array_equal(current, snapshots[i])
        assert all(C <= h < i+C and x.coords[h][1] >= 1 and
                   (rid != x.coords[h][0] or x.coords[h][1] < t) for h in lru)
        for h in winners[:, i]:
            if h >= C:
                lru.touch(int(h))
            else:
                assert 0 <= h < C
        if t:
            gone, slot = lru.reserve(F)
            assert tuple(changes[i]) == (i+C, -1 if gone is None else gone)
            lru[i+C] = slot
            current[slot] = i+C
            insert[i] = slot
        else:
            assert tuple(changes[i]) == (-1, -1)
    print('Reference LRU, groups and input identities verified', x.n, flush=True)
    return snapshots, insert, winners, sims, receipts


def normalize(v):
    # 64 FP32 elements: NumPy's eight-lane sum is also used by the
    # reference coarse bank. The deployed C++ relative key is kept intact.
    if v.size(-1) == 64:
        a = v.numpy()
        return torch.from_numpy(a / np.linalg.norm(a, axis=-1, keepdims=True))
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def full_prob(x, s, z):
    # DeepSeek-V2-Lite: RMSNorm variance in FP32, BF16 before gamma,
    # BF16 gamma product, FP32 gate matmul and full 64-way Softmax.
    v = z.float()
    y = (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    return linear((y * x.g[s]).float(), x.w[s]).softmax(-1)


def key_fn(x, s, k):
    p = x.proj[s]
    if k == 0:
        return lambda z: normalize(z.float())
    if k == 1:
        return lambda z: normalize(p.base(z).flatten())
    if k == 2:
        return lambda z: normalize(full_prob(x, s, z))
    return lambda z: p.residual_key(p.base(z))[0][0]


def coarse_key(x, s, k):
    z = x.z[:C, s]
    if k == 0:
        a = normalize(z.float())
    elif k == 1:
        a = normalize(x.gate.project(s+1, z))
    elif k == 2:
        a = normalize(full_prob(x, s, z))
    else:
        raw, valid, _ = src._normalized_projected(x.gate, s+1, z, x.E)
        assert valid.all()
        a = torch.from_numpy(raw)
    assert a.shape == (C, DIM[k]) and a.dtype == torch.float32
    assert (a.norm(dim=-1)-1).abs().max() < 1e-5
    return a.contiguous()


def best(a, b, key, legal_a, legal_b, slots, coords):
    h, sim = nearest(a, key, legal_a)
    res = nearest(b, key, legal_b, lambda r: coords[slots[r]])
    if res is not None:
        slot, val = res
        other = int(slots[slot])
        if val > sim or (val == sim and coords[other] < coords[h]):
            return other, val
    return h, sim


def retrieve(x, snapshots, insert, reference, ref_sim, smoke):
    heads = list(x.groups)
    n, g = x.n, len(heads)
    coarse = [torch.stack([coarse_key(x, s, k) for s in heads]) for k in range(4)]
    fine = [torch.zeros(g, F, dim) for dim in DIM]
    project = [[key_fn(x, s, k) for s in heads] for k in range(4)]
    legal_a = torch.ones(C, dtype=torch.bool)
    legal_b = torch.from_numpy(snapshots >= C)
    winners = np.empty((4, g, n), np.int16)
    similarity = np.empty_like(winners, dtype=np.float32)
    timing = []
    steps = [r['steps'] for r in x.info['traces']]
    ends = np.cumsum([0, *steps])
    clock = time.perf_counter_ns
    for k in range(4):
        for i in range(min(n, 12)):
            for j, s in enumerate(heads):
                v = project[k][j](x.z[C+i, s])
                best(coarse[k][j], fine[k][j], v, legal_a, legal_b[0], snapshots[0], x.coords)
    for rep in range(REPS):
        for f in fine:
            f.zero_()
        for req, (start, end) in enumerate(zip(ends, ends[1:])):
            for order in range(4):
                k = (req+rep+order) % 4
                build = search = 0
                aa, bb = list(coarse[k]), list(fine[k])
                fns = project[k]
                for i in range(start, end):
                    legal, slots = legal_b[i], snapshots[i]
                    row = x.z[C+i]
                    queries = []
                    for j, s in enumerate(heads):
                        z, fn, a, b = row[s], fns[j], aa[j], bb[j]
                        t0 = clock()
                        q = fn(z)
                        t1 = clock()
                        h, sim = best(a, b, q, legal_a, legal, slots, x.coords)
                        t2 = clock()
                        build += t1-t0
                        search += t2-t1
                        queries.append(q)
                        if not rep:
                            assert 0 <= h < C or (C <= h < i+C and h in slots)
                            winners[k,j,i] = h
                            similarity[k,j,i] = sim
                        else:
                            assert winners[k,j,i] == h and similarity[k,j,i] == sim
                        if smoke and rep == 0:
                            scores = torch.cat((torch.mv(a, q), torch.mv(b, q)[legal])).numpy()
                            ids = np.r_[np.arange(C), slots[slots >= C]]
                            chosen = min(ids[scores == scores.max()], key=x.coords.__getitem__)
                            assert chosen == h and sim == float(scores.max())
                    stacked = torch.stack(queries)
                    if not rep:
                        assert (stacked.norm(dim=-1)-1).abs().max() < 1e-5
                    if insert[i] >= 0:
                        fine[k][:, int(insert[i])].copy_(stacked)
                timing.append(dict(method=METHODS[k], repeat=rep, index=req, position=order,
                                   lookups=int(end-start)*g, query_ns=build, search_ns=search))
            if (req+1) % 40 == 0:
                print('lookup pass', rep+1, req+1, 'requests', flush=True)
        assert np.array_equal(winners[3], reference)
        assert np.array_equal(similarity[3], ref_sim)
        print('exact relative ID and similarity verified', rep+1, g*n)
    write(x.out/'time_by_request.csv', timing)
    rows = []
    for k, method in enumerate(METHODS):
        sub = [row for row in timing if row['method'] == method]
        cnt = sum(r['lookups'] for r in sub)
        assert cnt == n*g*REPS
        mean = [sum(r[name] for r in sub)/cnt/1000 for name in ['query_ns', 'search_ns']]
        payload = sum(t.numel()*t.element_size() for t in (coarse[k], fine[k]))
        assert payload == (C+F)*g*DIM[k]*4
        rows.append(dict(method=method, dimension=DIM[k], key_bytes=payload,
                         lookups_per_pass=g*n, passes=REPS, query_us=mean[0], search_us=mean[1],
                         combined_us=sum(mean), same_row_as_relative_pct=float((winners[k]==reference).mean()*100)))
    write(x.out/'timing.csv', rows)
    return winners, similarity


def check_projection(x):
    checks = []
    for s in x.groups:
        # Independent formula for all 64 directions, at actual SOURCE positions.
        eps = 1e-6
        v = x.z[:, s]
        gamma = x.g[s]
        v32 = v.float()
        normed = (v32 * torch.rsqrt(v32.pow(2).mean(-1, keepdim=True) + eps)).to(v.dtype)
        prob_ref = torch.softmax(linear((gamma * normed).float(), x.w[s]), -1)
        prod = torch.cat([full_prob(x, s, v[:C]),
                          torch.stack([full_prob(x, s, z) for z in v[C:]])])
        torch.testing.assert_close(prod, prob_ref, rtol=3e-5, atol=3e-6)
        # Oracle target input is for the implementation audit only.
        real = full_prob(x, s, x.z[C:, s+1])
        error = (real - x.logits[:, s].softmax(-1)).abs()
        y = torch.cat([x.gate.project(s+1, v[:C]), old.bases(x, s, 1, v[C:])])
        y0 = y.numpy()
        centered = torch.from_numpy(y0-y0.mean(-1, keepdims=True))
        ref = old.keys(x, s)
        uncentered = torch.cat((coarse_key(x, s, 1),
                                torch.stack([key_fn(x, s, 1)(z) for z in v[C:]])))
        assert torch.equal(normalize(y), uncentered)
        drift = (ref-normalize(centered)).abs()
        assert drift.max() < 1e-6
        checks.append(dict(source=s, target=s+1,
                           source_prob_max_abs=float((prod-prob_ref).abs().max()),
                           target_cpu_vs_saved_gpu_prob_max_abs=float(error.max()),
                           target_cpu_vs_saved_gpu_prob_mean_abs=float(error.mean()),
                           centered_max_abs=float(drift.max()),
                           centered_unequal_floats=int((drift>0).sum())))
    write(x.out/'projection_checks.csv', checks)


def score(x, winners):
    """Use only the retrieved row for the historical correction, never the current target."""
    rank = old.load_rank()
    counts = np.empty((4, x.n, 26), np.uint8)
    ids = np.empty((*counts.shape, 6), np.uint8)
    for no, (s, width) in enumerate(x.groups.items()):
        with np.load(REF/f's{s:02}.npz') as reference:
            for d in range(1, width+1):
                j = s+d-1
                z = x.z[:, s]
                base = old.bases(x, s, d, z[C:])
                if not s:
                    # First group uses the archived FP32 branch sum from dense0 onwards.
                    prefix = x.prefix[:, d-1]
                    delta = linear(prefix*x.g[j].float(), x.w[j])
                    delta[C:] = torch.stack([x.proj[j].contribution(v, v.new_zeros(())).flatten()
                                             for v in prefix[C:]])
                else:
                    y = x.z[:, j+1]
                    delta = torch.cat([x.gate.project(j+1, y[:C])-x.gate.project(j+1, z[:C]),
                                       old.bases(x, s, d, y[C:])-base])
                assert base.isfinite().all() and delta.isfinite().all()
                for k in range(4):
                    rows = torch.from_numpy(winners[k, no].astype('int64'))
                    correction = delta[rows]
                    pred = torch.stack([rank.rank_with_probabilities(a.view(1,1,64), b, 1.)[0]
                                        for a,b in zip(base, correction)])
                    assert torch.equal(pred.sort(-1).values, old.top(x, base+correction).sort(-1).values)
                    counts[k,:,j] = old.hit(pred, x.ids[:,j]).numpy()
                    ids[k,:,j] = pred.byte().numpy()
                assert np.array_equal(reference[f'd{d}_group_hit'][:x.n, 0], counts[3,:,j])
        print('rank, native labels and reference hit counts checked through layer', s+width)
    return counts, ids


def stats(x, counts, smoke):
    rows = []
    offset = 0
    for req, r in enumerate(x.info['traces']):
        end = offset + r['steps']
        for k, method in enumerate(METHODS):
            block = counts[k,offset:end]
            rows.append(dict(method=method, index=req, id=r['id'], category=r['category'], steps=r['steps'],
                             hits=int(block[1:].sum()), exact=int((block[1:]==6).sum()),
                             first_hits=int(block[:1].sum()), first_exact=int((block[:1]==6).sum())))
        offset = end
    assert offset == x.n
    write(x.out/'requests.csv', rows)
    if not smoke:
        summary = summarize(x.out)
        with (REF/'exp2.csv').open() as stream:
            archived = next(row for row in csv.DictReader(stream) if row['phase']=='main'
                            and row['scope']=='formal' and row['group']=='all'
                            and row['method']=='Historical Delta')
        for key, old_key in [('recall_pct','recall'), ('exact_pct','full_hit')]:
            assert abs(summary[-1][key] - 100*float(archived[old_key])) < 1e-9
        print('Main accuracy summary', summary)


@torch.inference_mode()
def run(smoke):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    src.OUT = OUT
    assert not (OUT/('smoke' if smoke else 'full')/'deepseek/passed.json').exists()
    start = time.monotonic()
    x = src.Data(limit=2 if smoke else 160)
    assert x.info['steps'] == (128 if smoke else 10173)
    snapshots, insert, reference, ref_sim, receipts = control(x)
    check_projection(x)
    print('Projection checks passed')
    winners, similarity = retrieve(x, snapshots, insert, reference, ref_sim, smoke)
    np.savez_compressed(x.out/'retrieval.npz', methods=METHODS, sources=list(x.groups),
                        slots=snapshots, winners=winners, similarity=similarity)
    counts, pred = score(x, winners)
    np.savez_compressed(x.out/'routing.npz', methods=METHODS, pred=pred, hits=counts, truth=x.ids.byte().numpy())
    stats(x, counts, smoke)
    paths = [Path(__file__), ROOT/'moe_am/retrace_key_run.sh', ROOT/'moe_am/retrace_key_stats.py',
             Path(old.__file__), Path(src.__file__), Path(old.load_rank().__file__),
             ROOT/'moe_am/retrace_unified_history.py', ROOT/'moe_am/paired_residual_speed.cpp',
             ROOT/'moe_am/shifted_probability_eviction.cpp']
    src.save(x.out/'passed.json', dict(passed=True, smoke=smoke, replay_only=True,
             reference_retrieval_exact=x.n*8, reference_hits_exact=x.n*26, native_rank_checks=x.n*26*4,
             elapsed_seconds=time.monotonic()-start, peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             sources={str(p):src.sha(p) for p in paths}, receipts=receipts))
    print('PASS', x.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true')
    run(p.parse_args().smoke)

