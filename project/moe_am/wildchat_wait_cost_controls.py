"""Two ablations of the frozen warm WildChat CPU prefetch worker.

Keep the background expert-cache implementation, native model observer,
input producer, pinned input arena and D2H consumer. The input-only worker
discards prepared packets. The predict-only worker records its complete
forecasts and never submits speculative cache work.
"""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from paper80_v2 import batch, resident

from .cache_followup_live import require


KINDS = ('input_only', 'predict_only')


def consume_inputs(actor):
    """Consume the same causal packets through the real prepared D2H boundary."""
    import torch

    step, position = 0, 0
    actor.resident_matches = []
    with torch.inference_mode():
        while True:
            packet = actor.q.get()
            if packet is None:
                if position and actor.error is None:
                    actor.error = RuntimeError('Input-only worker stopped within a Token')
                actor.q.task_done()
                return
            try:
                if actor.error is not None:
                    continue
                expected = {0: 'begin', 1: 'first1', 27: 'finish'}.get(position, 'predict')
                if (packet.step != step or packet.kind != expected
                        or (expected == 'predict' and packet.layer != position)):
                    raise RuntimeError('Unexpected input-only packet position')
                actor.prepare(packet)
                position += 1
                if position == 28:
                    step, position = step + 1, 0
            except BaseException as error:
                with actor.lock:
                    if actor.error is None:
                        actor.error = error
            finally:
                with actor.lock:
                    actor.pending_bytes -= packet.snapshot_bytes + 512
                    actor.pending_count -= 1
                actor.q.task_done()


def _input_runner():
    from . import first_layer_prefetch_live as original, paper1600_live as live

    return resident._derive(original.run, (
        ('ctx.sink.release(expected_predictions=steps*26)', 'ctx.sink.release(expected_predictions=0)'),
        ("'prediction_events':rows,", "'resident_matches':actor.resident_matches,'prediction_events':rows,"),
        ("'decode_ms':(model_done-start_decode)/1e6", "'decode_ms':_decode_ms(model_done,start_decode)"),
        ("'prefill_ms':(start_decode-observer.prefill_start_ns)/1e6",
         "'prefill_ms':_prefill_ms(model_done,start_decode,observer.prefill_start_ns)"),
    ), _decode_ms=live.decode_ms, _prefill_ms=live.prefill_ms)


def _initialize_input_actor(actor, predictor, pool, *, lease_path):
    # The ordinary IncrementalActor.prepare reconstructs z after D2H. Use the
    # existing D2H-only parent prepare with the same lease and queue limits.
    from .cpu_incremental_actor import BackgroundActor

    actor.residual_audit_events = 0
    BackgroundActor.__init__(actor, predictor, pool, lease_path=lease_path)


@contextmanager
def installed(kind):
    """Enter before the frozen worker constructs its scoped scheduler and actor."""
    if kind not in KINDS:
        raise ValueError('Unknown prediction-cost control')
    record_only = resident._derive(batch._submit, (
        ("        self.pending.add(Batch(key, record))\n        self.condition.notify()",
         "        # The CPU sink has delivered the IDs. The scheduler stays idle."),
    ))
    with ExitStack() as scopes:
        scopes.enter_context(patch.object(batch, '_submit', record_only))
        if kind == 'input_only':
            from .cpu_incremental_actor import IncrementalActor

            scopes.enter_context(patch.object(IncrementalActor, '__init__', _initialize_input_actor))
            scopes.enter_context(patch.object(resident, '_packet_loop', lambda: consume_inputs))
            scopes.enter_context(patch.object(resident, '_runner', _input_runner))
        yield


def request_metrics(result, kind):
    """Verify D2H and forecasting coverage after the normal request drain."""
    require(kind in KINDS, 'Unknown prediction-cost control')
    steps, queue = result['decode_steps'], result['queue']
    regular, first = queue['inputs'], queue['first_layer_inputs']
    require(regular['d2h_packets'] == 26 * steps and first['packets'] == steps
            and regular['d2h_input_bytes'] + first['d2h_bytes'] == 55 * 4096 * steps,
            'D2H control did not consume the actual frozen input packets')
    predicted = steps * 25 if kind == 'predict_only' else 0
    require(len(result['prediction_events']) == len(result['gate_events'])
            == len(result['_paper_core_timing']) == predicted, 'Prediction control boundary changed')
    require(len(result['resident_matches']) == (steps if kind == 'predict_only' else 0),
            'First-layer match control boundary changed')
    require(all(copy['kind'] != 'prefetch' for copy in result['transfers']),
            'A no-prefetch control performed a speculative physical copy')
    return dict(
        input_packets_d2h=regular['d2h_packets'] + first['packets'],
        input_d2h_bytes=regular['d2h_input_bytes'] + first['d2h_bytes'],
        input_d2h_submit_ns=regular['worker_d2h_submit_ns'] + first['submit_ns'],
        input_d2h_wait_ns=regular['worker_d2h_wait_ns'] + first['wait_ns'],
    )
