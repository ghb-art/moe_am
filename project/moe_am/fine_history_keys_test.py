"""Saved-trajectory equivalence and isolated key construction timing."""

from types import SimpleNamespace
from statistics import fmean, quantiles
from time import perf_counter_ns


def check_keys(reference, optimized):
    import numpy as np

    for name in ('ka', 'km', 'valid', 'zero'):
        x, y = (getattr(r, name).view(np.uint8) for r in (reference, optimized))
        if not np.array_equal(x, y):
            row, _ = np.argwhere(x != y)[0]
            raise ValueError(f'Fine key {name}, physical layer {row + 1}, differs')


def run_fields(embedding, config, loader, model, guard, budget, read_row):
    import numpy as np
    import torch

    from .fine_history_keys import FineKeyRequest, fill_keys, non_heads
    from .common import digest
    from .history_bank_capacity import cohorts
    from .residual_group_sweep_ours_runtime import fresh
    from .residual_history_early import fine_digest
    from .residual_history_projection_reuse_runtime import ProjectionReuseRequest
    from .residual_tail_rank6 import RequestLayout

    by_id = {row['id']: row for row in cohorts()['development']}
    rows = [by_id[rid] for rid in config['cpu_ids']]
    matches, timing, tests = [], [], []
    with loader(config['predictor'], model, guard, budget, rows, ('fixed',), check_rank=True) as banks:
        a, b = (fresh(banks['fixed']) for _ in range(2))
        a.plan = b.plan = RequestLayout(config['prefetch_caps'])
        targets = non_heads(a.plan)
        builder = b.fine_key_builder
        e = torch.empty(2048, dtype=torch.bfloat16)
        attn = torch.empty((27, 2048), dtype=torch.bfloat16)
        moe = torch.empty_like(attn)
        current = {('a', i): attn[i] for i in range(26)}
        current.update({('m', i): moe[i] for i in range(25)})
        current['e', 0] = e

        def fixture():
            return SimpleNamespace(predictor=a, a=attn, m=moe, current=current,
                ka=np.full((26, 64), -7.0, dtype=np.float32), km=np.full((26, 64), 9.0, dtype=np.float32),
                valid=np.zeros((26, 2), dtype=bool), zero=np.ones((26, 2), dtype=bool))

        old, new = fixture(), fixture()
        ref = SimpleNamespace(request=old)
        from .infinity6544_predictor import Request

        def original():
            for target in targets:
                Request._fill_keys(ref, target)

        def optimized():
            fill_keys(new, builder)

        for name, value in (('zero', 0.0), ('negative_zero', -0.0), ('finite', 1.0), ('tiny', 2.0**-130),
                            ('overflow', 2.0**126), ('nan', float('nan')), ('inf', float('inf'))):
            for tensor in (e, attn, moe):
                tensor.fill_(value)
            original()
            optimized()
            check_keys(old, new)
            tests.append(name)
        # Independent zero/valid bits in the two lanes and the layer-1 embedding.
        e.zero_()
        attn.fill_(.125)
        moe.fill_(-.0625)
        original()
        optimized()
        check_keys(old, new)
        if not new.zero[0, 1] or new.valid[0, 1] or not new.valid[0, 0]:
            raise ValueError('The layer-1 embedding and attention lanes were not independent')
        tests.append('layer1_embedding_and_attention')

        for row in rows:
            guard()
            trace, fields = read_row(row, embedding, guard)
            original_req = ProjectionReuseRequest(a, row, lambda *_: None, audit=True)
            optimized_req = FineKeyRequest(b, row, lambda *_: None, audit=True)
            for step, values in enumerate(fields):
                for req in (original_req, optimized_req):
                    for source, anchors in req.plan.inputs.items():
                        req.consume(step, anchors[0], trace['router_residual'][step, source-1])
                    req.consume(step, None, values)
                    req.commit_prepared(step)
                check_keys(original_req.request, optimized_req.request)
                if (original_req.request.state._lru != optimized_req.request.state._lru
                        or original_req.request.state.counters != optimized_req.request.state.counters):
                    raise ValueError('Fine history admission or LRU order differs')
            for req in (original_req, optimized_req):
                req.close()
            if (original_req.matches != optimized_req.matches or original_req.forecasts != optimized_req.forecasts
                    or original_req.offers != optimized_req.offers or fine_digest(a.state) != fine_digest(b.state)):
                raise ValueError(f'Exact frozen prediction or fine storage differs for {row["id"]}')
            matches.append(dict(id=row['id'], tokens=len(fields), forecasts=len(original_req.forecasts),
                                selected_searches=len(original_req.matches), history_sha256=fine_digest(b.state),
                                matches_sha256=digest(optimized_req.matches), forecasts_sha256=digest(optimized_req.forecasts)))

            for round_no in range(3):
                for step, values in enumerate(fields):
                    e.copy_(values[0])
                    attn.copy_(values[1::2])
                    moe[:26].copy_(values[2::2])
                    calls = (('ours', original), ('fine_keys', optimized))
                    if (round_no + step) % 2:
                        calls = calls[::-1]
                    for arm, call in calls:
                        start = perf_counter_ns()
                        call()
                        elapsed = perf_counter_ns() - start
                        timing.append(dict(id=row['id'], round=round_no+1, step=step, arm=arm, key_ns=elapsed))
        return tests, matches, timing


def run(config, output, model, loader, guard, budget):
    import torch

    from .cache_followup_live import write_csv
    from .coarse1000_layer1_eval_worker import embedding_table
    from .common import atomic_json, digest, sha_file
    from .paired_residual_replay import audit_trace
    from .residual_anchor_replay import branch_fields
    from .residual_increment_replay import request_input

    def read_row(row, embedding, guard):
        trace, supplement = request_input('development', row, embedding, guard)
        audit_trace(row, trace, supplement)
        return trace, branch_fields(trace, supplement)

    torch.set_num_threads(1)
    with torch.inference_mode(), embedding_table(model, sha_file(model/'.moe_am_verified.json'),
                                                guard=guard) as (embedding, _):
        tests, matches, timing = run_fields(embedding, config, loader, model, guard, budget, read_row)
    totals = {}
    for arm in ('ours', 'fine_keys'):
        ns = [r['key_ns'] for r in timing if r['arm'] == arm and r['step'] >= 8]
        totals[arm] = dict(samples=len(ns), mean_ms=fmean(ns)/1e6, p95_ms=quantiles(ns, n=100)[94]/1e6)
    path = output/'cpu_key_timing.csv'
    write_csv(path, timing)
    atomic_json(output/'cpu_contract.json', dict(passed=True, binding=digest(config), cases=tests, requests=matches,
        totals=totals, cuda_initialized=torch.cuda.is_initialized(), files={path.name: sha_file(path)}))
