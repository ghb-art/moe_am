"""Measure the first and last generated IDs at the native generation boundary."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from inspect import getsource
import re
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive


_active = ContextVar("token_clock", default=None)


class TokenClock:
    def __init__(self):
        self.start = perf_counter_ns()
        self.first = self.last = None
        self.first_length = None

    def observe(self, token):
        point = (perf_counter_ns(), token)
        if self.first is None:
            self.first = point
        self.last = point

    def metrics(self, generated, done):
        if (not generated or self.first is None or self.last is None
                or (self.first[1], self.last[1]) != (generated[0], generated[-1])
                or not self.start <= self.first[0] <= self.last[0] <= done):
            raise ValueError("The CPU token timestamps differ from the real generated sequence")
        first = self.first[0] - self.start
        span = self.last[0] - self.first[0]
        if len(generated) == 1 and span != 0:
            raise ValueError("One output token must have one completion timestamp")
        return dict(ttft_ns=first, token_span_ns=span,
                    ttft_ms=first / 1e6,
                    tpot_ms=span / (len(generated) - 1) / 1e6 if len(generated) > 1 else None)


@contextmanager
def clock_scope():
    clock = TokenClock()
    marker = _active.set(clock)
    try:
        yield clock
    finally:
        _active.reset(marker)


def native_token(token):
    _active.get().observe(token)


def instrument_sample(original):
    """Reuse HF sampling and read one scalar at each of the two endpoints."""
    source = getsource(original)
    # The normal streamer copies every ID. Insert before those optional calls
    # so a benchmark can leave intermediate-token transfers as they were.
    token = re.search(r"(?m)^([ ]+)if streamer is not None:\n[ ]+streamer\.put\(next_tokens\.cpu\(\)\)", source)
    end = re.search(r"(?m)^([ ]+)if streamer is not None:\n[ ]+streamer\.end\(\)", source)
    if not token or not end or token.start() >= end.start():
        raise ValueError("The pinned Hugging Face token delivery sites changed")
    # _derive dedents a method by the first definition's leading indentation.
    prefix = re.match(r" *", source).group()
    first = "\n".join(line.removeprefix(prefix) for line in token[0].splitlines())
    last = "\n".join(line.removeprefix(prefix) for line in end[0].splitlines())
    ti = token[1].removeprefix(prefix)
    ei = end[1].removeprefix(prefix)
    return _derive(original, (
        (first, f"{ti}endpoint_clock = _active_token_clock.get()\n"
                f"{ti}if endpoint_clock is not None and endpoint_clock.first is None:\n"
                f"{ti}    endpoint_clock.first_length = input_ids.shape[-1]\n"
                f"{ti}    endpoint_clock.observe(int(next_tokens.item()))\n" + first),
        (last, f"{ei}endpoint_clock = _active_token_clock.get()\n"
               f"{ei}if endpoint_clock is not None and endpoint_clock.first is not None:\n"
               f"{ei}    final_id = int(input_ids[0, -1].item())\n"
               f"{ei}    if input_ids.shape[-1] > endpoint_clock.first_length:\n"
               f"{ei}        endpoint_clock.observe(final_id)\n"
               f"{ei}    elif endpoint_clock.first[1] != final_id:\n"
               f"{ei}        raise ValueError('Single-token output differs at delivery')\n" + last),
    ), _active_token_clock=_active)


@contextmanager
def hf_endpoints():
    from transformers.generation.utils import GenerationMixin

    with patch.object(GenerationMixin, "_sample", instrument_sample(GenerationMixin._sample)):
        yield


def timed_measure(original, *, direct_generate=False):
    @wraps(original)
    def measure(owner, *args, **kwargs):
        target = owner if direct_generate else owner.model
        generate = target.generate
        clock = None

        @wraps(generate)
        def with_clock(*pos, **options):
            nonlocal clock
            if clock is not None:
                raise ValueError("The engine entered generation twice for one timed request")
            with clock_scope() as clock:
                return generate(*pos, **options)

        with patch.object(target, "generate", with_clock):
            row = original(owner, *args, **kwargs)
        if clock is None:
            raise ValueError("The expected model generation entry point was not used")
        row.update(clock.metrics(row["generated_ids"], perf_counter_ns()))
        return row

    return measure
