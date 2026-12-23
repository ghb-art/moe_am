"""Submit all-ready experts in native order and release them behind one fence."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import cpu_native_expert
from .cpu_fast_cache import OrderedComputeFenceFactory
from .shared_during_copy import PreparedLeases


NAME = 'moe_warm_block_batch_experts_v1'
BINDING = 'PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {'


def translation_unit():
    source = Path(cpu_native_expert.__file__).with_suffix('.cpp').read_text()
    if source.count(BINDING) != 1:
        raise ValueError('The sealed native expert binding changed')
    batch = Path(__file__).with_suffix('.cpp').read_text()
    return source.replace(BINDING, batch + '\n' + BINDING +
                          '\n    module.def("expert_batch", &expert_batch, py::call_guard<py::gil_scoped_release>());')


def build(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / 'expert_batch.cpp'
    source.write_text(translation_unit(), encoding='utf8')
    build_extension = _derive(cpu_native_expert.build, (
        ("source=Path(__file__).with_suffix('.cpp');previous=Path.cwd()",
         "source=directory/'expert_batch.cpp';previous=Path.cwd()"),
    ), NAME=NAME)
    return build_extension(directory)


def load(directory):
    directory = Path(directory).resolve()
    if (directory / 'expert_batch.cpp').read_text() != translation_unit():
        raise ValueError('The batch no longer matches its expert implementation')
    load_extension = _derive(cpu_native_expert.load, (
        ("Path(__file__).with_suffix('.cpp')", "directory/'expert_batch.cpp'"),
    ), NAME=NAME)
    return load_extension(directory)


def check_math(directory):
    import torch

    torch.set_num_threads(1)
    reference = cpu_native_expert.load()
    module = load(directory)
    generator = torch.Generator().manual_seed(17)
    hidden = torch.randn(1, 16, generator=generator, dtype=torch.bfloat16)
    gate = [torch.randn(24, 16, generator=generator, dtype=hidden.dtype) for _ in range(6)]
    down = [torch.randn(16, 12, generator=generator, dtype=hidden.dtype) for _ in range(6)]
    index = torch.zeros(1, dtype=torch.int64)
    order = [4, 1, 2, 5, 0, 3]
    for dtype in (torch.bfloat16, torch.float32):
        weights = torch.randn(1, 6, generator=generator, dtype=dtype)
        expected, actual = torch.zeros_like(hidden), torch.zeros_like(hidden)
        for i, pos in enumerate(order):
            reference.expert(hidden, gate[i], down[i], weights[:, pos:pos+1], expected, index)
        module.expert_batch(hidden, gate, down, weights, order, actual, index)
        if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
            raise ValueError('Native expert batch changed the BF16 output')
    if torch.cuda.is_initialized():
        raise RuntimeError('Expert-batch contract initialized CUDA')


def batch_ready(prepared):
    return all((transfer := prepared.base._slots[lease._index].transfer) is None or transfer.query()
               for lease in prepared.leases)


def release_batch(base, leases, fence):
    lock = getattr(base, '_metadata_lock', None)
    if lock is None:
        base._check()
    else:
        base._model()
    with (lock if lock is not None else nullcontext()):
        if lock is not None:
            base._check_open_locked()
        for lease in leases:
            base._release(lease, fence)


@contextmanager
def installed(module):
    from .cpu_pooled_runner import record_compute_completion

    original = cpu_native_expert.decode_experts_forward
    stats = dict(batched_layers=0, batched_experts=0, batch_compute_fences=0)

    def decode(experts, layer, hidden, ids, weights, cache, cpu_ids, *,
               completion_factory=record_compute_completion, native_module):
        if (not isinstance(cache, PreparedLeases) or len(cpu_ids) != 6
                or not isinstance(completion_factory, OrderedComputeFenceFactory)
                or not batch_ready(cache)):
            return original(experts, layer, hidden, ids, weights, cache, cpu_ids,
                            completion_factory=completion_factory, native_module=native_module)

        import torch

        if (tuple(ids.shape) != (1, 6) or ids.dtype != torch.int64 or weights.shape != ids.shape
                or hidden.device != ids.device or weights.device != ids.device
                or len(set(cpu_ids)) != 6
                or any(type(i) is not int or not 0 <= i < experts.num_experts for i in cpu_ids)):
            raise ValueError('Expected six actual native Gate IDs')
        positions = sorted(range(6), key=cpu_ids.__getitem__)
        output, token_index = torch.zeros_like(hidden), ids.new_zeros(1)
        leases = [cache.acquire((layer, cpu_ids[pos])) for pos in positions]
        gate_up, down = zip(*(lease.slot for lease in leases), strict=True)
        # The outer demand owner holds all leases until this real fence is
        # recorded. Its original exception path drains any partial submission.
        module.expert_batch(hidden, gate_up, down, weights, positions, output, token_index)
        fence = OrderedComputeFenceFactory.__call__(completion_factory, hidden.device)
        release_batch(cache.base, leases, fence)
        stats['batched_layers'] += 1
        stats['batched_experts'] += len(leases)
        stats['batch_compute_fences'] += 1
        return output

    with patch.object(cpu_native_expert, 'decode_experts_forward', decode):
        yield stats


if __name__ == '__main__':
    import sys
    from .common import atomic_json, sha_file

    path, proof = map(Path, sys.argv[1:])
    receipt = build(path)
    check_math(path)
    atomic_json(proof, dict(passed=True, cpu_only=True, exact_bf16_weight_types=2,
                            build_sha256=sha_file(path / 'build.json'), **dict(
                                binary_sha256=receipt['extension_sha256'])))
