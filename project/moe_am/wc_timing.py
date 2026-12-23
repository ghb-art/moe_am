"""WildChat response latency, starting from ready CPU input IDs.

All adapters use monotonic host timestamps at actual CPU token delivery. E2E
ends at the last token. Request time also covers the engine's final drain.
"""

from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter_ns
from unittest.mock import patch

from .common import digest
from .token_endpoint_timing import clock_scope, instrument_sample


def timing(start_ns, first_ns, last_ns, done_ns, count):
    if (type(count) is not int or count < 1
            or any(type(t) is not int for t in (start_ns, first_ns, last_ns, done_ns))
            or not start_ns < first_ns <= last_ns <= done_ns
            or (count == 1) != (first_ns == last_ns)):
        raise ValueError('Invalid WildChat token endpoints or generation count')
    ttft = first_ns - start_ns
    span = last_ns - first_ns
    e2e = last_ns - start_ns
    return dict(ttft_ns=ttft, token_span_ns=span, e2e_ns=e2e,
                ttft_ms=ttft / 1e6, tpot_ms=span / (count - 1) / 1e6 if count > 1 else None,
                e2e_ms=e2e / 1e6, drain_ms=(done_ns - last_ns) / 1e6,
                request_ms=(done_ns - start_ns) / 1e6,
                prefill_ms=ttft / 1e6, decode_ms=span / 1e6 if count > 1 else None)


class _Request:
    def __init__(self, clock):
        self.clock = clock
        self.done = None

    def finish(self, generated):
        if self.done is None:
            raise ValueError('Request is still active')
        # Verify CPU endpoint values against the returned sequence, including EOS.
        c = self.clock
        c.metrics(generated, self.done)
        return timing(c.start, c.first[0], c.last[0], self.done, len(generated))


# Build the instrumented sampler once per worker and outside request clocks.
_sampler = lru_cache(maxsize=1)(instrument_sample)


@contextmanager
def hf_request():
    from transformers.generation.utils import GenerationMixin

    with patch.object(GenerationMixin, '_sample', _sampler(GenerationMixin._sample)), clock_scope() as clock:
        request = _Request(clock)
        yield request
        request.done = perf_counter_ns()


def generate(model, ids, device, maximum, guard):
    """Common single-sequence HF execution for FATE and Mixtral Offloading."""
    import torch
    from .adapters import reset_request_state
    from .collector import generation_config

    calls = 0

    def forward(_module, _args):
        nonlocal calls
        calls += 1
        guard()

    hook = model.register_forward_pre_hook(forward, prepend=True)
    try:
        with hf_request() as request:
            reset_request_state(model)
            inputs = torch.tensor([ids], device=device, dtype=torch.long)
            config = generation_config(model, maximum)
            result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    generation_config=config)
            generated = result.sequences[0, len(ids):].tolist()
            torch.cuda.synchronize()
    finally:
        hook.remove()
    if calls != len(generated) or not 1 <= calls <= maximum:
        raise ValueError('WildChat generated token and forward counts differ')
    eos = config.eos_token_id
    eos = eos if isinstance(eos, (tuple, list)) else [eos]
    stop = 'eos' if generated[-1] in eos else 'max_new_tokens' if calls == maximum else 'other'
    return dict(generated_ids=generated, model_input_sha256=digest(ids), decode_steps=calls - 1,
                stop_reason=stop, **request.finish(generated))
