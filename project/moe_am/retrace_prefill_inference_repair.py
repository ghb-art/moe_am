"""Resume rolling Prefill with the same expert inference context as the baseline."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import retrace_prefill_ablation as prefill, retrace_prefill_launch_repair as labels
from . import retrace_prefill_runtime as runtime, retrace_unified_recovery as previous
from .common import atomic_json, read_json, sha_file
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.retrace_prefill_inference_repair'
UNIT = 'moe-retrace-prefill-ablation-20261215-v4'
SOURCE = Path(__file__).resolve()
PROOF = prefill.ROOT / 'recovery/prefill_inference.json'
launch = rebind(labels.launch, ENTRY=ENTRY, UNIT=UNIT)
launch_stage = rebind(labels.run_stage, ENTRY=ENTRY)
execute_previous = rebind(previous.execute, ENTRY=ENTRY)

rolling_prompt = _derive(runtime.ordered.route_prompt, (
    ('shared_ffn, native)', 'shared_ffn, engine, native)'),
    ('    groups = sorted(Counter(flat_ids.tolist()).items())',
     '    ids = flat_ids.tolist()\n    engine.prompt_routes.append(ids)\n'
     '    groups = sorted(Counter(ids).items())'),
    ('native.acquire(cache._native, index, None, stream)', 'native.acquire_prompt(cache._native, index, stream)'),
    ('                value = cache.slots[slot].compute(packed[section])',
     '                with torch.inference_mode():\n'
     '                    value = cache.slots[slot].compute(packed[section])'),
))


def check_static_input():
    import torch

    from .finemoe_residual_copies import install
    from .qwen36_finemoe_cache import AUTHOR

    sys.path.insert(0, str(AUTHOR))
    install(Path(read_json(prefill.ROOT / 'native.json')['binary']))
    from finemoe.runtime.expert_cache import ExpertSlot

    torch.set_num_threads(1)
    flat = torch.arange(32, dtype=torch.bfloat16).view(2, 16) / 32
    selected = torch.tensor([[0, 1], [1, 2]])
    weights = torch.tensor([[.5, .25], [.5, .125]], dtype=torch.bfloat16)
    slots = []
    for expert in range(3):
        with torch.inference_mode():
            slot = ExpertSlot.__new__(ExpertSlot)
            slot.static_input = flat.new_empty((1, 16))
            slot.static_output = flat.new_empty((1, 16))
        slot.eager = lambda hidden, factor=expert + 1: hidden * factor
        slot.graph = SimpleNamespace(replay=lambda s=slot: s.static_output.copy_(s.eager(s.static_input)))
        slots.append(slot)

    @torch.inference_mode()
    def compute(key, hidden, next_key):
        return slots[key[1]].compute(hidden)

    cache = SimpleNamespace(_native=object(), _indices={(0, e): e for e in range(3)}, slots=slots,
                            device='cuda:0', compute=compute)
    native = SimpleNamespace(begin_prompt=lambda _, active: active[::-1],
                             acquire_prompt=lambda _, index, stream: index,
                             release_prompt=lambda *_: None, end_prompt=lambda _: None)
    args = (flat, selected, weights, cache, 0, 2, lambda hidden: hidden * .5)
    with patch.object(torch.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=1)):
        try:
            runtime.rolling_prompt(*args, SimpleNamespace(prompt_routes=[]), native)
        except RuntimeError as error:
            if 'outside InferenceMode' not in str(error):
                raise
        else:
            raise AssertionError('The original rolling Prefill did not reproduce the workspace error')
        a, b = (SimpleNamespace(prompt_routes=[]) for _ in range(2))
        expected = runtime.base_prompt(*args, a, gather=True, first_expert=None)
        actual = rolling_prompt(*args, b, native)
    if (a.prompt_routes != b.prompt_routes or not all(torch.equal(x.view(torch.uint16), y.view(torch.uint16))
            for x, y in zip(expected, actual, strict=True)) or torch.cuda.is_initialized()):
        raise AssertionError('The guarded expert invocation changed the CPU BF16 result')
    atomic_json(PROOF, dict(passed=True, source_sha256=sha_file(SOURCE), original_static_input_error=True,
                            bf16_bitwise=True, cuda_initialized=False))


def dispatch(phase, arm, cfg):
    return launch_stage(phase, arm, cfg)


def run():
    prefill.queue.require_controller_limits()
    prefill.budget(24 << 20)
    stage = rebind(prefill.queue.stage_attempt, ROOT=prefill.ROOT, EXECUTION=prefill.EXECUTION,
                   budget=prefill.budget, publish=prefill.progress)
    prefill.progress('checking_expert_inference_context')
    stage('prefill-inference-cpu', PROOF, ['python3', '-B', '-m', ENTRY, 'contracts'])
    if read_json(PROOF)['source_sha256'] != sha_file(SOURCE):
        raise ValueError('The Prefill regression proof does not cover the active adapter')
    with patch.object(prefill, 'run_stage', dispatch):
        rebind(previous.run_prefill, launch_command=lambda _: launch())()


def execute(action, path):
    if read_json(PROOF)['source_sha256'] != sha_file(SOURCE):
        raise ValueError('The Prefill inference adapter differs from the tested source')
    if action == 'engine' and read_json(path)['arm'] in ('B', 'C'):
        with patch.object(runtime, 'rolling_prompt', rolling_prompt):
            execute_previous(action, path)
    else:
        execute_previous(action, path)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'contracts', 'worker', 'engine'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'contracts':
        check_static_input()
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    else:
        try:
            run()
        except Exception as error:
            prefill.progress('interrupted', error=repr(error))
            raise
