"""Test a causal probability-times-copy-window score on the eight penultimate layers."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g_current as scheduler
from . import shifted_penultimate_top5_13g_80 as pair
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import read_json, sha_file
from .grouped_budget_compare import verify_native
from .paper1600_report import paired_system


ROOT = pair.ROOT.with_name('deepseek_shifted_rank6_score_13g_80_v2')
EXECUTION = pair.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.shifted_rank6_score_13g_80'
UNIT = 'moe-shifted-rank6-score-13g-80-v2'
ORDER = ('scored_rank6', 'three_layers')
STAGES = {'scored_rank6': 'rank6-score', 'three_layers': 'rank6-fixed-three'}
LAYERS = pair.LAYERS
STATIC_TOP5 = frozenset(pair.ARMS['three_layers'])
POLICY = dict(threshold_ns=200_000, copy_ns=700_000, history_steps=3,
              prior_probability=.4474, layer_prior_count=32, expert_prior_count=16,
              window_end='native_dispatch_ids_on_cpu')
budget = partial(pair.previous.stream_budget, root=ROOT, execution=EXECUTION)
rebind = pair.rebind
publish = rebind(pair.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


class RankSix:
    def __init__(self, policy, native_ready):
        self.policy = policy
        self.native_ready = native_ready
        self.layer_count = Counter()
        self.layer_hits = Counter()
        self.expert_count = Counter()
        self.expert_hits = Counter()

    def probability(self, layer, expert):
        cfg = self.policy
        layer_p = (self.layer_hits[layer] + cfg['layer_prior_count'] * cfg['prior_probability']) / (
            self.layer_count[layer] + cfg['layer_prior_count'])
        key = layer, expert
        return (self.expert_hits[key] + cfg['expert_prior_count'] * layer_p) / (
            self.expert_count[key] + cfg['expert_prior_count'])

    def admit(self, arbiter, row, expert, now):
        layer, step = row['target'], row['step']
        # Only completed earlier Gates are eligible. At this point the scheduler
        # has already waited out the previous speculative copy. Its delay is
        # included in forecast age, and the cache rechecks demand FIFO priority.
        samples = []
        for past in range(max(0, step - self.policy['history_steps']), step):
            key = past, layer
            cutoff, forecast = self.native_ready.get(key), arbiter.events.get(key)
            if cutoff is not None and forecast is not None and forecast['ranked_prediction_ids']:
                samples.append(cutoff - forecast['cpu_ready_ns'])
        if not samples:
            allowed = layer not in STATIC_TOP5
            row['rank6_decision'] = 'fallback_allow' if allowed else 'fallback_skip'
            return allowed
        remaining = max(0, median(samples) - (now - row['cpu_ready_ns']))
        score = self.probability(layer, expert) * min(remaining, self.policy['copy_ns'])
        allowed = score >= self.policy['threshold_ns']
        row['rank6_decision'] = 'score_allow' if allowed else 'score_skip'
        return allowed

    def record(self, event, selected, *, learn):
        layer = event['target']
        expert = event['ranked_prediction_ids'][5]
        missing = event['states_at_owner_ingest'].get(expert) == 'missing'
        if missing and learn:
            self.layer_count[layer] += 1
            self.layer_hits[layer] += selected
            key = layer, expert
            self.expert_count[key] += 1
            self.expert_hits[key] += selected
        return missing

    def scheduler(self):
        scan = _derive(scheduler.policy.scan, ((
            '                now = perf_counter_ns()\n'
            '                if reserve:\n'
            '                    window = opportunity(arbiter.gate_ns, key[0], key[1], now)\n'
            '                    if window is None:\n'
            '                        break\n'
            "                    row['extra_admission'] = (*window, event_count)\n",
            '                now = perf_counter_ns()\n'
            "                ranked = row['ranked_prediction_ids']\n"
            '                if (key[1] in LAYERS and len(ranked) == 6 and expert == ranked[5]\n'
            '                        and not admit(arbiter, row, expert, now)):\n'
            "                    row['actions'][expert] = 'rank6_score_skip'\n"
            '                    target_batch.cursor += 1\n'
            '                    arbiter.pending.retire_completed()\n'
            '                    continue\n',
        ),), LAYERS=LAYERS, admit=self.admit)
        process = rebind(scheduler.process, scan=scan)
        return rebind(scheduler.run_scheduler, _process=process)


def summarize(row, result, method, predictor, index, smoke, *, model, native_ready):
    item = pair.BASELINE.summarize_case(row, result, method, predictor, index, smoke)
    if len(native_ready) != result['decode_steps'] * len(LAYERS):
        raise ValueError('The measured native-ID readbacks did not cover every target layer')
    native_ready.clear()
    counters = defaultdict(Counter)
    for event in result['gate_events']:
        layer = event['target']
        ranked = event['ranked_prediction_ids']
        if layer not in LAYERS or len(ranked) != 6:
            continue
        expert = ranked[5]
        selected = expert in result['native_actual_ids'][event['step']][layer - 1]
        started = expert in event.get('started_generations', {})
        decision = event.get('rank6_decision')
        if model is not None and started and decision not in ('score_allow', 'fallback_allow'):
            raise ValueError('A scored rank-six copy started without admission')
        if model is not None:
            missing = model.record(event, selected, learn=not smoke)
            counters[layer].update(observed_missing=missing, selected_when_missing=missing and selected)
        counters[layer].update(started=started, started_and_selected=started and selected)
        if decision:
            counters[layer][decision] += 1
    item['rank6_by_layer'] = {str(layer): dict(counters[layer]) for layer in LAYERS}
    return item


def configuration():
    path, receipt_path = pair.ROOT / 'config.json', pair.ROOT / 'complete.json'
    receipt = read_json(receipt_path)
    frozen = pair.configuration()
    if (receipt['passed'] is not True or sha_file(path) != receipt['config_sha256']
            or read_json(path) != frozen):
        raise ValueError('Expected the sealed three-layer control and eight-layer comparison')
    checked_outputs(pair.ROOT, receipt['files'])
    reference = frozen['arms']['three_layers']
    sources = {**reference['sources'], Path(__file__).name: sha_file(Path(__file__))}
    fixed = dict(reference, sources=sources, rank6_score=None)
    scored = dict(fixed, shifted_caps=list(pair.PLAN.caps), changed_layers=list(LAYERS), rank6_score=POLICY)
    return dict(order=list(ORDER), arms={'three_layers': fixed, 'scored_rank6': scored},
                reference_receipt_sha256=sha_file(receipt_path))


def run_worker(path):
    from .warm_block_native_ids import NativeIds

    stage = read_json(path)['stage']
    arm, = (name for name, label in STAGES.items() if label == stage)
    directory = ROOT / arm
    cfg = read_json(directory / 'config.json')
    policy = cfg['rank6_score']
    native_ready = {}
    model = RankSix(policy, native_ready) if policy is not None else None
    expected = pair.PLAN.caps if model is not None else pair.lower_caps(pair.PLAN.caps, STATIC_TOP5)
    caps = tuple(cfg['shifted_caps'])
    if caps != tuple(expected):
        raise ValueError('Unexpected physical caps for the requested arm')
    worker = rebind(pair.BASELINE.worker_entry(), ROOT=directory, EXECUTION=EXECUTION, budget=budget,
                    summarize_case=partial(summarize, model=model, native_ready=native_ready))
    observe = NativeIds.observe

    def observe_ready(reader, layer, tensor, cpu_ids):
        observe(reader, layer, tensor, cpu_ids)
        if layer in LAYERS and reader.observer.phase == 'decode':
            step = (len(reader.rows) - 1) // 26
            native_ready[step, layer] = perf_counter_ns()

    with patch.dict(pair.PLAN.__dict__, caps=caps), patch.object(NativeIds, 'observe', observe_ready):
        if model is None:
            worker(path)
        else:
            with patch.object(scheduler, 'run_scheduler', model.scheduler()):
                worker(path)


def report(cfg):
    if sha_file(pair.ROOT / 'complete.json') != cfg['reference_receipt_sha256']:
        raise ValueError('The archived control receipt changed')
    archived_cfg = read_json(pair.ROOT / 'config.json')['arms']['three_layers']
    archived = rebind(pair.BASELINE.read_measurement, ROOT=pair.ROOT / 'three_layers')(pair.FORMAT, archived_cfg)
    read = lambda arm: rebind(pair.BASELINE.read_measurement, ROOT=ROOT / arm)(pair.FORMAT, cfg['arms'][arm])
    fixed, scored = read('three_layers'), read('scored_rank6')
    for a, b, saved in (*zip(fixed[0], scored[0], archived[0], strict=True),
                        *zip(fixed[1], scored[1], archived[1], strict=True)):
        verify_native(a, b)
        verify_native(a, saved)
        for field in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
            if a[field] != b[field] or a[field] != saved[field]:
                raise ValueError(f'Forecast or history changed for {a["id"]}: {field}')
        for row in (a, b):
            row['decode_total_copies'] = row['decode_demand_copies'] + row['decode_prefetch_copies']
    means, decisions = {}, {}
    for arm, (rows, _, _, peak) in (('three_layers', fixed), ('scored_rank6', scored)):
        means[arm] = {field: fmean(r[field] for r in rows) for field in (*pair.FIELDS, 'recall', 'exact')}
        means[arm]['peak_sample_bytes'] = peak
        totals = {str(layer): Counter() for layer in LAYERS}
        for row in rows:
            for layer, values in row['rank6_by_layer'].items():
                totals[layer].update(values)
        decisions[arm] = {layer: dict(c) for layer, c in totals.items()}
    if not any(r.get('score_allow') for r in decisions['scored_rank6'].values()) or not any(
            r.get('score_skip') for r in decisions['scored_rank6'].values()):
        raise ValueError('The timed scored arm did not exercise both decisions')
    return dict(requests=len(fixed[0]), order=cfg['order'], top6_and_outputs_equal=True,
                policy=cfg['arms']['scored_rank6']['rank6_score'], means=means, rank6_counts=decisions,
                paired_scored_minus_fixed={key: paired_system(fixed[0], scored[0], key, block_size=1)
                                          for key in pair.FIELDS})


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == pair.ENTRY else arg
            for arg in pair.launch()]


run = rebind(pair.run, ROOT=ROOT, EXECUTION=EXECUTION, STAGES=STAGES, configuration=configuration,
             launch=launch, budget=budget, publish=publish, run_stage=run_stage, report=report, __file__=__file__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    else:
        run_worker(args.job)
