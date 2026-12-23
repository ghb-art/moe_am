"""CPU-only checks for prompt admission, accounting and the worker bindings."""

from array import array
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition
from types import SimpleNamespace
import sys

from . import retrace_prefill_safe as safe
from . import retrace_prefill_safe_native as native_code
from .common import sha_file


def test_policy():
    history = safe.PromptHistory()
    capacities = [17] * 12 + [16] * 14
    slots = [(1 << count) - 1 for count in capacities]
    assert not history.plan(1, [0] * 26, capacities)
    assert not history.plan(16, slots, capacities)
    order = (0, 21, 22, 23, 24, 25)
    scores = array('f', [.01] * 64)
    for e, p in zip(order, (.12, .1, .08, .06, .04, .02), strict=True):
        scores[e] = p
    scores = scores.tobytes()
    empty = history.plan(17, [0] * 26, capacities)[0]
    _, _, candidates = safe.offer(empty, scores, order)
    assert [e for e, _ in candidates] == [0, 21, 22]
    history.observe(16, [[*range(2, 17), 3, 3]] * 26)
    assert not history.plan(17, slots, capacities)
    plan = history.plan(12, slots, capacities)[0]
    payload, mask, candidates = safe.offer(plan, scores, order)
    assert mask & 1 and not (mask & 2) and mask & (1 << 3)
    assert array('f', payload)[3] < 1 and [e for e, _ in candidates] == [21]
    history.observe(10, [[1, 2]] * 26)
    tied = history.plan(16, slots, capacities)[0]
    assert not tied[1] & 2 and safe.offer(tied, scores, order) is None
    assert safe.offer(empty, scores, tuple(range(6)))[1] == 63
    active = [{0, 1, 21}] * 26
    result = safe.account({(0, 21): 1, (0, 22): -1}, active)
    assert (result['unused'], result['reloaded'], result['net_demand_avoided_at_same_entry']) == (1, 1, 0)
    class Parent:
        def begin_request(self, step):
            self.first_decode, self._iteration, self._layer = step, step-1, -1
            self._closed, self._cv, self._pending = False, Condition(), {}
            self.cache = SimpleNamespace(_native=0, _indices={(0, i): i for i in range(64)})
        def prompt_live(self, iteration, layer):
            return iteration == self._iteration and layer > self._layer
        def submit_candidate(self, iteration, key):
            return 'decode'

    replies = iter(((0, -1), (2, -1), (2, -1), (2, -1)))
    native = SimpleNamespace(prefetch_prompt_safe=lambda *_: next(replies))
    scheduler = safe.scheduler_type(Parent, native)()
    scheduler.begin_request(4)
    scheduler.plans = {0: empty}
    assert scheduler.offer_prompt(3, 0, (scores, order))
    assert not scheduler.submit_candidate(3, (0, 0)) and not scheduler.prompt_started
    for expert in (0, 21, 22):
        key = 0, expert
        assert list(scheduler._pending) == [key]
        assert scheduler.submit_candidate(3, key)
        scheduler._pending.pop(key)
    assert not scheduler._pending and len(scheduler.prompt_started) == 3
    assert scheduler.submit_candidate(4, (0, 21)) == 'decode'
    scheduler._layer = 0
    assert not scheduler.offer_prompt(3, 0, (scores, order))
    scheduler.begin_request(6)
    assert not scheduler.prompt_started and not scheduler.plans


def build_and_check(source, output, author):
    import torch
    from . import retrace_prefill_contracts as old, finemoe_residual_copies
    from .retrace_unified_prefetch import install_deep
    from .retrace_prefill_inference_repair import rolling_prompt
    from . import retrace_prefill_runtime as runtime
    from unittest.mock import patch

    test_policy()
    sys.path.insert(0, str(author))
    torch.set_num_threads(1)
    binary = native_code.build(source, output)
    native = finemoe_residual_copies.install(binary)
    with TemporaryDirectory(dir=output) as path:
        old.check_dispatch(native, Path(path))
        checks = native_code.check(native, path)
    with ExitStack() as stack:
        stack.enter_context(patch.object(runtime, 'rolling_prompt', rolling_prompt))
        old.check_math(torch)
        install_deep(stack)
        from . import finemoe_residual_runtime as frontend, finemoe_timing_nodes_runtime as timing
        for arm in ('B', 'D'):
            with ExitStack() as lifetime:
                safe.install(lifetime, native, arm)
                runtime.expert_forward(frontend.author.DeepSeekMoE.forward, torch, native,
                                       dict(prefill_arm=arm, batch_gather=True, overlap_shared=True))
                scheduler = timing.FineMoETimingNodes._initialize.__globals__['GateCutoffScheduler']
                assert hasattr(scheduler, 'offer_prompt') == (arm == 'D')
                assert not torch.cuda.is_initialized()
    return dict(passed=True, binary=str(binary), binary_sha256=sha_file(binary),
                build_sha256=sha_file(output / 'build.json'), cpu_bf16_bitwise=True,
                cuda_initialized=False, checks=checks)
