"""Frozen lookup for the per-layer Top-8 admission experiment; CPU replay builder."""

from bisect import bisect_right
import csv
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys


DATA = Path(__file__).with_name('single_layer_gain_calibration_data.json')
RESULTS = Path('/opt/moe/data/results')
HELD_OUT = RESULTS / 'deepseek_shifted_rank6_cost_13g_v2/full_branch/readback_handoff/config.json'
TIMELINE = RESULTS / 'deepseek_shifted_groups_13g_80_v1/timeline_exports/layer_timeline.csv.gz'
EDGES = (0.02, 0.03, 0.04, 0.05, 0.065, 0.085, 0.12, 0.18, 0.28)


class Calibration:
    def __init__(self, raw):
        self.edges = tuple(raw['gate_score_bin_edges'])
        self.table = raw['probability']
        self.windows = raw['window_ns']
        if len(self.windows) != 26 or len(self.table) != 26:
            raise ValueError('Expected 26 routed layers')
        if any(len(layer) != 8 or any(len(rank) != len(self.edges) + 1 or
                any(not 0 <= p <= 1 for p in rank) for rank in layer) for layer in self.table):
            raise ValueError('Invalid Top-8 calibration table')
        if any(w <= 0 for w in self.windows):
            raise ValueError('Invalid cold-start timing')

    def probability(self, layer, rank, gate_score):
        if not 1 <= layer <= 26 or not 1 <= rank <= 8 or not isfinite(gate_score):
            raise ValueError('Invalid prediction coordinate')
        return self.table[layer - 1][rank - 1][bisect_right(self.edges, gate_score)]

    def window_ns(self, layer):
        if not 1 <= layer <= 26:
            raise ValueError('Invalid routed layer')
        return self.windows[layer - 1]


def load(path=None):
    with Path(path or DATA).open() as reader:
        return Calibration(json.load(reader))


def cold_windows(excluded):
    values = [[] for _ in range(26)]
    ids = set()
    with gzip.open(TIMELINE, 'rt') as source:
        for row in csv.DictReader(source):
            if row['method'] != 'shifted' or row['step'] != '0' or row['request_id'] in excluded:
                continue
            layer = int(row['layer'])
            ready = int(row['prediction_ready_cpu_us'])
            native = int(row['native_ids_ready_cpu_us'])
            if layer and ready >= 0 and native > ready:
                values[layer - 1].append((native - ready) * 1000)
                ids.add(row['request_id'])
    if any(len(samples) < 30 for samples in values):
        raise ValueError('Too few positive cold-start observations')
    return [int(median(samples)) for samples in values], [len(samples) for samples in values], sorted(ids)


def build():
    import numpy as np
    import torch
    from coarse1000_lru256_v1.runner import request_rows
    from . import deepseek_shifted_groups as shifted
    from .coarse1000_layer1_eval_worker import embedding_table
    from .paper1600_run_control import MODEL_PATH
    from .residual_anchor_replay import branch_fields
    from .residual_increment_replay import request_input
    from .wildchat_ready_cpu import scheduling_order

    held = set(json.loads(HELD_OUT.read_text())['cases']['full_branch']['ids'])
    rows = request_rows()
    if held.intersection(r['id'] for r in rows):
        raise ValueError('Accuracy calibration requests overlap the evaluation')
    config = json.loads((RESULTS / 'deepseek_shifted_rank6_score_13g_1600_v2/config.json').read_text())
    config = config['arms']['scored_rank6']['predictor']
    receipt = json.loads((RESULTS / 'deepseek_residual_group_sweep_v1/replay_config.json').read_text())
    if [r['id'] for r in rows] != receipt['development_ids']:
        raise ValueError('Calibration request order changed')
    no_op = lambda *args: None
    torch.set_num_threads(1)
    counts = np.zeros((26, 8, len(EDGES) + 1), dtype=np.int64)
    hits = np.zeros_like(counts)
    skipped = 0
    _, base_capture = shifted.current.base.accepted.previous.existing.mixed_capture(shifted.PLAN)
    req_type = shifted.capture_type(base_capture).request_type
    model = Path(MODEL_PATH)
    with (torch.inference_mode(), embedding_table(model, receipt['model_receipt_sha256']) as (embedding, _),
          shifted.loader(shifted.PLAN)(config, model, no_op, no_op, rows, ('shifted',)) as bank):
        predictor = shifted.predictor_for(bank['shifted'])
        for index, row in enumerate(rows):
            trace, supplement = request_input('development', row, embedding, no_op)
            fields = branch_fields(trace, supplement)
            # Native stored router residual 0 indexes physical layer 1.
            states = trace['router_residual']
            truth = trace['expert_ids'].tolist()
            req = req_type(predictor, row, no_op, False)
            rank_native = req.request.predictor.rank
            predicted = {}

            def collect_rank(target, base, delta, scale):
                ids, scores, extra = rank_native(target, base, delta, scale)
                if ids is not None:
                    first = scheduling_order(ids.tolist(), scores.tolist())
                    logits = base if scale == 0. else torch.add(base, delta, alpha=scale)
                    probs = logits.softmax(-1).reshape(64).tolist()
                    if [probs[i] for i in ids.tolist()] != scores.tolist():
                        raise ValueError('Native predicted scores differ from replay')
                    tail = sorted((i for i in range(64) if i not in first), key=lambda i: (-probs[i], i))[:2]
                    predicted[target] = [(i, probs[i]) for i in first + tail]
                return ids, scores, extra

            req.request.predictor.rank = collect_rank
            for step, values in enumerate(fields):
                predicted.clear()
                for source, (head,) in shifted.PLAN.inputs.items():
                    z = states[step, source - 1] if source else values[0] + values[1]
                    req.consume(step, head, z)
                # The actual IDs enter only the offline hit counter.
                for layer, order in predicted.items():
                    actual = set(truth[step][layer - 1])
                    if len(actual) != 6:
                        raise ValueError('Wrong number of actual experts')
                    for rank, (expert, score) in enumerate(order):
                        key = (layer - 1, rank, bisect_right(EDGES, score))
                        counts[key] += 1
                        hits[key] += int(expert in actual)
                skipped += 26 - len(predicted)
                req.consume(step, None, values)
                req.commit_prepared(step)
            req.close()
            if index == 0 or (index + 1) % 10 == 0:
                print(f'{index+1}/{len(rows)} CPU requests calibrated', file=sys.stderr, flush=True)
    # Shrink sparse score cells towards the layer/rank parent. Dense cells
    # are dominated by their observations. Empty cells use the parent exactly.
    parent = (hits.sum(-1) + .5) / (counts.sum(-1) + 1)
    probability = (hits + 24 * parent[..., None]) / (counts + 24)
    windows, timing_n, timing_ids = cold_windows(held)
    if torch.cuda.is_initialized() or np.any(counts.sum(-1) < 100):
        raise ValueError('Incomplete CPU calibration')
    return dict(schema=1, gate_score_bin_edges=EDGES, probability=probability.round(8).tolist(),
                score_bin_counts=counts.tolist(), score_bin_hits=hits.tolist(),
                window_ns=windows, window_samples=timing_n, timing_source=str(TIMELINE),
                timing_scope='shifted, first decode step, publish to CPU IDs, positive completed windows',
                window_calibration_ids=timing_ids, calibration_ids=[r['id'] for r in rows],
                held_out_ids=sorted(held), calibration_group_layout=shifted.GROUPS,
                skipped_layer_events=skipped, prior_strength=24,
                replay_source='sealed development BF16 trajectories, canonical causal predictor and fine history')


if __name__ == '__main__':
    print(json.dumps(build(), separators=(',', ':')))
