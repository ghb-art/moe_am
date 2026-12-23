"""Paper prediction cores on the current DeepSeek expert-copy engine."""

from contextlib import ExitStack
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import paper_baselines_live as previous
from .paper1600_fate import ScoredFateGate
from .single_layer_gain_policy import LayerGain
from .top8_tail_window import TailWindow, submit_reserved


DISTANCE = 3
MAP_METHODS = frozenset(('finemoe', 'moe_infinity'))
WIDTH = 8


class SharedWindow(TailWindow):
    """Identical timing and copy guards, with each paper's own rank order."""

    prepare = _derive(LayerGain.prepare, ((
        "    ranked = row['prefetch_ids']\n"
        '    probabilities = {\n'
        '        expert: self.calibration.probability(layer, rank, score)\n'
        "        for rank, (expert, score) in enumerate(zip(ranked, row['prefetch_scores'], strict=True), 1)\n"
        "        if states[expert] == 'missing'\n"
        '    }\n'
        "    row['gain_probabilities'] = probabilities\n"
        "    # Python's stable sort preserves the predictor order on probability ties.\n"
        '    target.experts = tuple(sorted(probabilities, key=probabilities.get, reverse=True))',
        "    target.experts = tuple(e for e in row['prefetch_ids'] if states[e] == 'missing')",
    ),))

    run_queue = _derive(LayerGain.process, (
        ('        tail = demand_tail(arbiter.cache)\n'
         '        if tail is not None:\n'
         "            self.counts['demand_completion_waits'] += 1\n"
         '            arbiter._wait_copy_completion(tail)\n'
         '            continue\n', ''),
        ("            probability = row['gain_probabilities'][expert]\n"
         '            now = perf_counter_ns()\n'
         "            if gain_ns(probability, row['gain_deadline_ns'] - now) <= 0:\n"
         '                suffix = target.experts[target.cursor:]\n'
         "                row['actions'].update(dict.fromkeys(suffix, 'nonpositive_gain'))\n"
         "                self.counts['skipped_by_gain'] += len(suffix)\n"
         '                target.cursor = len(target.experts)\n'
         '                arbiter.pending.retire_completed()\n'
         '                continue\n'
         '            # Recheck the same inequality after reserving a physical slot.\n'
         "            row['gain_expiry_ns'] = row['gain_deadline_ns'] - (1 - probability) * COPY_NS",
         "            now = perf_counter_ns()\n            row['gain_expiry_ns'] = float('inf')"),
        ("            elif state != 'missing':\n",
         "            elif reason := self.rejections.pop((*target.key, expert), None):\n"
         "                row['actions'][expert] = reason\n"
         "            elif state != 'missing':\n"),
    ))


fate_scores = _derive(ScoredFateGate.predict, ((
    '        selected = torch.topk(probabilities, self.top_k, dim=-1, sorted=False)\n'
    '        ids = selected.indices.reshape(-1).tolist()\n'
    '        scores = selected.values.reshape(-1).tolist()\n'
    '    return dict(ids=ids, candidate=None, fallback_reason=None, state=normalized,\n'
    '                prediction_scores=scores, schedule_ids=scheduling_order(ids, scores),\n'
    "                schedule_score_source='same_native_unsorted_topk_values')",
    '    return probabilities.reshape(-1)',
),))

speculation_scores = _derive(previous.SpeculatingGate.predict, ((
    '    return routed_prediction(scores, state=normalized)', '    return scores',
),))


def candidates(method, scores, similarity=None):
    """Preserve the top six for evaluation and cap the actual speculative prefix."""
    import torch

    from .paper_baselines_maps import candidate_ids

    if (scores.device.type != 'cpu' or scores.dtype != torch.float32 or scores.shape != (64,)
            or not bool(torch.isfinite(scores).all())):
        raise ValueError('Expected a finite CPU FP32 expert score row')
    order = tuple(torch.argsort(scores, descending=True, stable=True)[:WIDTH].tolist())
    if method == 'dali':
        width = 4  # DeepSeek's DALI prefetch budget; probabilities break the single-token workload tie.
    elif method == 'finemoe':
        width = min(WIDTH, len(candidate_ids(scores, similarity=similarity)))
    elif method == 'moe_infinity':
        width = int((scores > 0).sum().item())
    else:
        width = WIDTH
    return order[:6], order[:width]


class PaperActor(previous.BaselineActor):
    def _apply(self, packet, start):
        layer, kind = packet.layer, packet.kind
        data = self.pool.prepare(packet)
        if kind == 'begin':
            if self.step is not None or self.next_step != packet.step:
                raise ValueError('Paper predictor crossed a decode boundary')
            self.step, self.target_index = packet.step, 0
            if self.is_map:
                self.predictor.begin_token(data.get('embedding'))
                depth = DISTANCE if self.method == 'finemoe' else 1
                for target in range(1, depth + 1):
                    self._forecast(packet, start, target, {})
            return
        if self.step is None or packet.step != self.step:
            raise ValueError('Paper predictor received a stale input')
        if kind == 'finish':
            if self.target_index != len(self.targets):
                raise ValueError('Incomplete paper predictions for the decode token')
            if self.is_map:
                self.predictor.finish_token()
            self.step = None
            self.next_step += 1
            return
        if kind == 'gate' and self.is_map:
            if self.method == 'finemoe':
                self.predictor.observe_route(layer, probabilities=data['logits'].softmax(dim=-1))
                layer += DISTANCE
            else:
                self.predictor.observe_route(layer, ids=data['ids'].tolist())
                layer += 1
            if layer > previous.ROUTED[-1]:
                return
        elif kind != 'predict':
            raise ValueError('Unexpected input to the paper predictor')
        self._forecast(packet, start, layer, data)

    def _forecast(self, packet, start, target, data):
        if self.target_index >= len(self.targets) or target != self.targets[self.target_index]:
            raise ValueError('A paper forecast was duplicated or out of order')
        self.target_index += 1
        begin = perf_counter_ns()
        if self.method == 'fate':
            scores = fate_scores(self.predictor, target, data['normalized'])
        elif self.method == 'speculating':
            scores = speculation_scores(self.predictor, target, data['residual'], data['ids'], data['weights'])
        elif self.is_map:
            scores = self.predictor.predict_scores(target)
        else:
            scores = self.predictor.predict_scores(target, data['normalized'])
        similarity = self.predictor.last_similarity if self.method == 'finemoe' else None
        ranks, offered = candidates(self.method, scores, similarity) if scores is not None else ((), ())
        self.core_timing.append(perf_counter_ns() - begin)
        if ranks:
            self.sink(dict(request_id=self.rid, decode_step=packet.step, target_layer=target,
                           prefetch_ids=offered), ranks)
        ready = perf_counter_ns()
        self.results.append(dict(step=packet.step, layer=target, stage='first',
            enqueued_ns=packet.enqueue_ns, worker_started_ns=start, cpu_result_ready_ns=ready,
            ids=ranks, offered=offered, candidate=None,
            fallback_reason=None if ranks else 'history_unavailable'))


def observer_class():
    class Observer(previous.observer_class()):
        def _marker(self):
            # This adapter uses the shared native ID reader for timing. Its
            # own observer only validates the ordering of producer hooks.
            return None

        def _mark_initial(self, targets):
            for target in targets:
                self._seen_first.add(target)
                self.boundaries[self.step, target] = {'first_trigger_cpu_ns': perf_counter_ns()}

        def _submit(self, kind, **kwargs):
            super()._submit(kind, **kwargs)
            if kind == 'begin' and self.prepared.method == 'moe_infinity':
                self._mark_initial((1,))

        def _embedding(self, module, args, output):
            super()._embedding(module, args, output)
            if self.phase == 'decode':
                self._mark_initial(range(1, DISTANCE + 1))

        def _observe_gate(self, source):
            if self.prepared.method != 'finemoe':
                return super()._observe_gate(source)

            def observe(module, args, output):
                if self.phase != 'decode':
                    return
                logits = output[0]
                target = source + DISTANCE
                if target <= previous.ROUTED[-1]:
                    self._send_prediction(target, source=source, logits=logits)
                else:
                    self.actor.submit(self.pool.publish('gate', self.step, source, logits=logits))

            return observe

    return Observer


def submit(arbiter, data, ranked):
    from .residual_group_sweep_ours_runtime import submit as publish

    offered = data['prefetch_ids']
    if (len(ranked) != 6 or len(offered) > WIDTH or len(set(offered)) != len(offered)
            or tuple(offered[:6]) != tuple(ranked[:len(offered)])):
        raise ValueError('A paper forecast did not offer a capped prefix')
    return publish(arbiter, data, ranked)


run_request = _derive(previous.run_request, ((
    "_paper_core_timing=actor.core_timing)",
    "_paper_core_timing=actor.core_timing, predictor_transport=pool.stats())",
),), BaselineActor=PaperActor, observer_class=observer_class)


def measure(ctx, components, record, metadata, *, prepared, smoke):
    from paper80_single_inflight import policy as single

    from . import cpu_background_runtime, paper1600_prefill, prefetch_cache_fast
    from . import prefetch_full_policy, prefetch_hotpath, prefetch_native_h2d, prefetch_serial_prefill
    from . import prefetch_transfer_finish, prefetch_two_copy, warm_block_native_ids, wildchat_ready_schedule
    from .cpu_shared_completion import installed as shared_completion
    from .deepseek_shifted_groups import shifted_runner
    from .layer_ahead_13g import execution
    from .single_layer_gain_calibration import load

    guard, layout, memory, cap, move, compute, h2d, _ = components
    window = SharedWindow(load())
    original_observe = warm_block_native_ids.NativeIds.observe

    def observed_ids(reader, layer, ids, cpu_ids):
        original_observe(reader, layer, ids, cpu_ids)
        if reader.observer.phase == 'decode':
            step, timestamp = reader.observer.step, perf_counter_ns()
            window.native_ready[step, layer] = timestamp
            window.at_native_ids(step, layer, timestamp)

    observed = []
    scheduler = _derive(batch._run, (), _process=window.process)
    with ExitStack() as scopes:
        native = scopes.enter_context(warm_block_native_ids.dispatch(reuse=True))
        scopes.enter_context(execution('l1', ctx.torch))
        scopes.enter_context(shared_completion())
        scopes.enter_context(paper1600_prefill.installed())
        scopes.enter_context(prefetch_native_h2d.installed(ctx, module=h2d))
        scopes.enter_context(prefetch_transfer_finish.installed(True))
        scopes.enter_context(prefetch_cache_fast.installed(True))
        scopes.enter_context(prefetch_hotpath.installed(True))
        scopes.enter_context(prefetch_serial_prefill.installed(True))
        scopes.enter_context(batch.installed())
        scopes.enter_context(single.installed(observed))
        scopes.enter_context(patch.object(prefetch_two_copy, 'submit_reserved', submit_reserved))
        scopes.enter_context(patch.object(batch, '_run', scheduler))
        scopes.enter_context(prefetch_full_policy.installed(k=6, pipeline=True, score_order=False))
        scopes.enter_context(wildchat_ready_schedule.installed(
            enabled=True, score_order=True, gate_budget=False, copy_cap=2))
        scopes.enter_context(patch.object(cpu_background_runtime.BackgroundArbiter, 'submit', submit))
        scopes.enter_context(native.install_capture())
        scopes.enter_context(patch.object(warm_block_native_ids.NativeIds, 'observe', observed_ids))
        scopes.enter_context(compute.installed(audit=smoke))
        runner = shifted_runner(run_request) if prepared.method in MAP_METHODS else run_request
        result = runner(ctx, layout, memory, cap, move, guard, record, metadata,
                        prepared=prepared, maximum=9 if smoke else 65)
        result['shared_copy'] = compute.validate(result['decode_steps'])
    if observed != [int(any(e['new_prefetch_copies_started'] for e in result['gate_events']))]:
        raise ValueError('The one-copy pipeline did not reconcile')
    if len(window.native_ready) != result['decode_steps'] * 26:
        raise ValueError('The shared native Gate clock missed a layer')
    result['scheduling'] = dict(window.counts)
    return result
