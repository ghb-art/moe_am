"""Maintain layer-one history on a fully resident layer without predicting its IDs.

The model's native Gate still runs at every layer. The first-layer worker
produces two query keys and performs the ordinary, stateful LRU match. Only
layers 2..26 consume historical values, compose a forecast or deliver IDs.
"""
from contextlib import ExitStack, contextmanager
import inspect
from textwrap import dedent
from unittest.mock import patch

from moe_am import first_layer_prefetch_runtime as first
from moe_am import paper1600_local as local


def _derive(fn, edits, **globals_):
    """Reuse a frozen procedure; fail closed on any changed edit site."""
    source = dedent(inspect.getsource(fn))
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError(f'{fn.__qualname__}: frozen edit site changed: {before!r}')
        source = source.replace(before, after, 1)
    scope = dict(fn.__globals__, **globals_)
    exec(compile(source, f'{__file__}<{fn.__qualname__}>', 'exec'), scope)
    return scope[fn.__name__]


def resident_match(request):
    """Only the part of Request26.first(1) with effects on future predictions."""
    request.guard()
    if (request.step is None or request.predicted
            or set(request.current) != {('e', 0), ('a', 0)}):
        raise ValueError('Layer-one update requires only current e and a0, once')
    target = 1
    features = request.predictor.native.match(target, request.current['a', 0],
                                              request.current['e', 0], 0)
    q = features.keys.numpy()
    if tuple(q.shape) != (2, request.state.experts):
        raise ValueError('Invalid resident query keys')
    cutoff = request.state.sequence
    # The original match also touches a fine winner when query validity will
    # subsequently cause a fallback. Keep that order.
    matched = request.state.match(0, q[0], q[1], request_id=request.id,
                                  group=request.group, step=request.step, cutoff=cutoff)
    valid = tuple(bool(x) for x in features.valid)
    zero = tuple(bool(x) for x in features.zero)
    reason = next(('zero_query' if zero[i] else 'nonfinite_query'
                   for i in range(2) if not valid[i]), None) or matched['fallback_reason']
    selected = matched if reason is None and matched['coordinate'] is not None else None
    request.ka[0], request.km[0] = q[0], q[1]
    request.valid[0], request.zero[0] = valid, zero
    request.predicted.add(target)
    return dict(step=request.step, layer=target,
                candidate=selected['coordinate'] if selected is not None else None,
                candidate_source=selected['source'] if selected is not None else None,
                candidate_publish_seq=selected.get('publish_seq', 0) if selected is not None else None,
                score=selected['score'] if selected is not None else None,
                fallback_reason=reason, legal_publish_cutoff=cutoff)


class TwoInputs(local.DirectFirstInputs):
    """The request retains only real e and a0 until the same D2H fence."""
    def publish(self, step, e, a, z=None):
        if z is not None:
            raise ValueError('Resident-layer query takes exactly e and a0')
        packet = self._base.publish(step, e, a, None)
        object.__setattr__(packet, 'snapshot_bytes', 2 * 4096)
        return packet

    prepare = _derive(local.DirectFirstInputs.prepare, (
        ('sources = packet.m, packet.a, packet.z', 'sources = packet.m, packet.a'),
        ("enumerate(('m', 'a', 'z'))", "enumerate(('m', 'a'))"),
    ))


class TwoInputArena(local.DirectFirstArenaView):
    snapshot = _derive(local.DirectFirstArenaView.snapshot, (('>= 56', '>= 55'),))
    end_request = _derive(local.DirectFirstArenaView.end_request, (('[56] * steps', '[55] * steps'),))


def _packet_loop():
    return _derive(first.run_packets, (
        ('with torch.inference_mode():', 'self.resident_matches = []\n    with torch.inference_mode():'),
        ('                    else:\n                        if (p.step, target) in self._seen:',
         "                    elif p.kind == 'first1':\n"
         "                        self.resident_matches.append(resident_match(self.predictor.inner))\n"
         "                        self._next_target += 1\n"
         "                    else:\n                        if (p.step, target) in self._seen:"),
        ("fallback_reason=value.get('fallback_reason')))",
         "fallback_reason=value.get('fallback_reason'), candidate_source=value.get('source'), "
         "candidate_publish_seq=value.get('publish_seq'), legal_publish_cutoff=value.get('legal_publish_cutoff'), "
         "score=value.get('score')))"),
    ), resident_match=resident_match)


def _first_scope():
    """Use the installed incremental actor for layers 2..26 without modification."""
    return contextmanager(_derive(first.installed.__wrapped__, (
        ('@contextmanager\n', ''),
        ('    from .first_layer_prefetch_core import CombinedHistory\n', ''),
        ('ctx.cpu_history = CombinedHistory(old_history, ctx.first_history)', 'ctx.cpu_history = old_history'),
        ('ctx.sink.inner = ExtendedIdSink(old_sink);', 'ctx.sink.inner = old_sink;'),
        ('z = self._hold(self._hidden_input(args, kwargs))[0]', 'z = None'),
        ("                    expected = r['embeddings'][p.step]+r['a'][p.step, 0]\n", ''),
        ("if (_tensor_sha(p.z) != _tensor_sha(expected)\n                            or _tensor_sha(p.m)",
         "if (_tensor_sha(p.m)"),
        ('first_inputs.smoke_checks += 3', 'first_inputs._base.smoke_checks += 2'),
        ('len(first_inputs.used)*3*4096', 'len(first_inputs.used)*2*4096'),
    ), FirstArenaView=TwoInputArena, run_packets=_packet_loop()))


def verify_operational(events, reference, steps):
    if type(steps) is not int or not 0 <= steps <= 64 or len(events) != steps * 25:
        raise ValueError('Wrong operational forecast count')
    for i, event in enumerate(events):
        coord = i // 25, 2 + i % 25
        if (event['step'], event['layer']) != coord:
            raise ValueError('Missing, repeated or reordered operational forecast')
        wanted = reference[coord]
        if (event['ids'] != wanted['predicted_experts'] or
                any(event[k] != wanted[k] for k in ('candidate', 'fallback_reason', 'candidate_source',
                                                      'candidate_publish_seq', 'legal_publish_cutoff', 'score'))):
            raise ValueError(f'Operational prediction differs at {coord}')
    return len(events)


def verify_resident(matches, reference, steps):
    if len(matches) != steps:
        raise ValueError('Missing resident-layer history matches')
    for i, event in enumerate(matches):
        expected = reference[i, 1]
        if ((event['step'], event['layer']) != (i, 1)
                or any(event[k] != expected[k] for k in ('candidate', 'fallback_reason', 'candidate_source',
                                                        'candidate_publish_seq', 'legal_publish_cutoff', 'score'))):
            raise ValueError(f'Resident-layer selected history differs at step {i}')


def _runner():
    from moe_am import first_layer_prefetch_live as original, paper1600_live as live
    return _derive(original.run, (
        ('ctx.sink.release(expected_predictions=steps*26)', 'ctx.sink.release(expected_predictions=steps*25)'),
        ('audit_count!=steps*26', 'audit_count!=steps*25'),
        ("'prediction_events':rows,", "'resident_matches':actor.resident_matches,'prediction_events':rows,"),
        ("'decode_ms':(model_done-start_decode)/1e6", "'decode_ms':_decode_ms(model_done,start_decode)"),
        ("'prefill_ms':(start_decode-observer.prefill_start_ns)/1e6",
         "'prefill_ms':_prefill_ms(model_done,start_decode,observer.prefill_start_ns)"),
    ), _decode_ms=live.decode_ms, _prefill_ms=live.prefill_ms)


@contextmanager
def installed():
    """Install once in the isolated Local worker after scheduler and matcher setup."""
    from moe_am import paper1600_fate as fate, paper1600_live as live
    first_scope, base_runner = _first_scope(), _runner()

    def checked_runner(ctx, *args, **kwargs):
        result = base_runner(ctx, *args, **kwargs)
        verify_resident(result['resident_matches'], kwargs['reference'], result['decode_steps'])
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(local, 'DirectFirstInputs', TwoInputs))
        stack.enter_context(patch.object(local, '_adapt_first_layer_scope', lambda: first_scope))
        stack.enter_context(patch.object(live, 'prepare_local_runner', lambda: checked_runner))
        stack.enter_context(patch.object(fate, 'verify_prediction_events_26', verify_operational))
        yield
