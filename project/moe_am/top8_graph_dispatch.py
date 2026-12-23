"""The existing native six-expert calculation in one batched graph dispatch."""

import ctypes as ct
from pathlib import Path
import subprocess

from .common import atomic_json, read_json, sha_file
from .cpu_fast_cache import _OrderedComputeFence
from .cpu_native_d2h import loaded_cudart_path
from .cpu_pooled_fences import PooledComputeFenceFactory
from .local_prefetch_13g_pinned import TimedTransferToken
from .shared_during_copy import PreparedLeases


SOURCE = Path(__file__).with_suffix('.cpp')
POINTER = ct.c_size_t


class Expert(ct.Structure):
    _fields_ = [('graph', POINTER), ('dependency', POINTER), ('completion', POINTER),
                ('timing_start', POINTER), ('gate_position', ct.c_uint)]


def build(directory):
    """Compile the small CUDA-runtime ABI wrapper in the measured image."""
    directory.mkdir(parents=True, exist_ok=True)
    binary, receipt = directory/'dispatch.so', directory/'build.json'
    source_sha = sha_file(SOURCE)
    if receipt.is_file():
        saved = read_json(receipt)
        if saved != dict(source_sha256=source_sha, binary_sha256=sha_file(binary)):
            raise ValueError('The native dispatcher build changed')
        return binary
    temporary = directory/'dispatch.building.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                    str(SOURCE), '-o', str(temporary), '-ldl'], check=True)
    temporary.replace(binary)
    atomic_json(receipt, dict(source_sha256=source_sha, binary_sha256=sha_file(binary)))
    return binary


class NativeBatch:
    def __init__(self, binary, stream, workspace):
        lib = self.library = ct.CDLL(str(binary))
        lib.open_expert_dispatch.argtypes = [ct.c_char_p, POINTER, POINTER, POINTER, POINTER,
                                            ct.c_char_p, ct.c_size_t]
        lib.open_expert_dispatch.restype = ct.c_void_p
        lib.queue_expert_batch.argtypes = [ct.c_void_p, POINTER, POINTER, ct.POINTER(Expert),
                                          ct.c_char_p, ct.c_size_t]
        lib.queue_expert_batch.restype = ct.c_int
        lib.close_expert_dispatch.argtypes = [ct.c_void_p]
        lib.close_expert_dispatch.restype = None
        self.error = ct.create_string_buffer(512)
        self.handle = lib.open_expert_dispatch(loaded_cudart_path().encode(), stream.cuda_stream,
                                               workspace.input.data_ptr(), workspace.weight.data_ptr(),
                                               workspace.output.data_ptr(), self.error, len(self.error))
        if not self.handle:
            raise RuntimeError(self.error.value.decode())

    def queue(self, hidden, weights, experts):
        waits = self.library.queue_expert_batch(self.handle, hidden.data_ptr(), weights.data_ptr(),
                                                experts, self.error, len(self.error))
        if waits < 0:
            raise RuntimeError(self.error.value.decode())
        return waits

    def close(self):
        if self.handle:
            self.library.close_expert_dispatch(self.handle)
            self.handle = None


class Workspace:
    def __init__(self, torch, gate_up):
        intermediate = gate_up.shape[0] // 2
        self.input = gate_up.new_zeros((1, gate_up.shape[1]))
        self.projection = gate_up.new_empty((1, 2 * intermediate))
        self.gate, self.up = self.projection.chunk(2, dim=-1)
        self.value = torch.empty_like(self.input)
        # Native Gate coefficients and the multiplication stay FP32. The
        # result is rounded to BF16 before each ordered index_add, as in eager.
        self.weight = torch.ones((1, 1), dtype=torch.float32, device=gate_up.device)
        self.weighted = torch.empty_like(self.input, dtype=torch.float32)
        self.rounded = torch.empty_like(self.input)
        self.output = torch.zeros_like(self.input)
        self.token = torch.zeros(1, dtype=torch.int64, device=gate_up.device)

    def run(self, torch, slot):
        from torch.nn import functional as F

        gate_up, down = slot
        torch.mm(self.input, gate_up.t(), out=self.projection)
        F.silu(self.gate, inplace=True)
        self.gate.mul_(self.up)
        torch.mm(self.gate, down.t(), out=self.value)
        torch.mul(self.value, self.weight, out=self.weighted)
        self.rounded.copy_(self.weighted)
        self.output.index_add_(0, self.token, self.rounded)


class GraphDispatch:
    def __init__(self, ctx, binary, guard):
        torch, self.stream = ctx.torch, ctx.model_stream
        self.torch = torch
        self.slots = ctx.expert_slot_engine.slots
        if ctx.model.config.hidden_act != 'silu' or len(self.slots) != 256:
            raise ValueError('Unexpected model activation or number of physical expert slots')
        self.graphs, self.fences = [], []
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            self.workspace = Workspace(torch, self.slots[0][0])
            capture_stream = torch.cuda.Stream(device=self.stream.device)
            capture_stream.wait_stream(self.stream)
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    self.workspace.run(torch, self.slots[0])
            capture_stream.synchronize()
            for index, slot in enumerate(self.slots):
                if index % 8 == 0:
                    guard()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    self.workspace.run(torch, slot)
                self.graphs.append(graph)
                fence = torch.cuda.Event(enable_timing=False)
                fence.record(self.stream)
                self.fences.append(fence)
            self.stream.synchronize()
        self.capture_stream = capture_stream
        self.graph_handles = tuple(graph.raw_cuda_graph_exec() for graph in self.graphs)
        self.fence_handles = tuple(fence.cuda_event for fence in self.fences)
        self.experts = (Expert * 6)()
        self.native = NativeBatch(binary, self.stream, self.workspace)
        self.reset_request()

    def reset_request(self, *, probe=None, audit=False):
        self.probe, self.audit = probe, audit
        self.batches = self.bitwise_checks = 0

    def check_output(self, experts, hidden, positions, leases, weights):
        from torch.nn import functional as F

        expected = self.torch.zeros_like(hidden)
        for position, lease in zip(positions, leases, strict=True):
            gate_up, down = lease.slot
            gate, up = F.linear(hidden, gate_up).chunk(2, dim=-1)
            value = F.linear(experts.act_fn(gate) * up, down)
            value = value * weights[:, position:position + 1]
            expected.index_add_(0, self.workspace.token, value.to(expected.dtype))
        if not self.torch.equal(expected.view(self.torch.int16), self.workspace.output.view(self.torch.int16)):
            raise ValueError('Native graph arithmetic changed the routed BF16 result')
        self.bitwise_checks += 1

    def forward(self, experts, layer, hidden, ids, weights, prepared, cpu_ids, *, completion_factory):
        torch = self.torch
        if (not isinstance(prepared, PreparedLeases) or prepared.offset or len(prepared.leases) != 6
                or not isinstance(completion_factory, PooledComputeFenceFactory) or completion_factory._failed
                or hidden.shape != (1, 2048) or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous()
                or weights.shape != (1, 6) or weights.dtype != torch.float32 or not weights.is_contiguous()
                or hidden.device != self.stream.device or weights.device != self.stream.device
                or torch.cuda.current_stream(hidden.device) != self.stream
                or completion_factory.stream_identity != (self.stream.device, self.stream.cuda_stream)
                or len(cpu_ids) != 6):
            raise ValueError('Expected the six real Gate experts, FP32 weights and prepared native cache leases')
        positions = []
        tokens, markers = [], []
        for i, (key, lease) in enumerate(zip(prepared.keys, prepared.leases, strict=True)):
            index = lease._index
            slot = prepared.base._slots[index]
            if (key[0] != layer or slot.key != key or lease.key != key or lease._owner is not prepared.base
                    or slot.generation != lease._generation or lease._released or slot.pins < 1
                    or slot.value is not self.slots[index]):
                raise RuntimeError('The prepared pinned slot does not match the graph weight addresses')
            position = cpu_ids.index(key[1])
            token = slot.transfer
            if token is not None and token.finished:
                token = None
            if token is not None and (type(token) is not TimedTransferToken or token.end.device != hidden.device):
                raise ValueError('Unexpected weight completion event')
            marker = None if token is None or self.probe is None else self.probe.reserve()
            spec = self.experts[i]
            spec.graph = self.graph_handles[index]
            spec.completion = self.fence_handles[index]
            spec.dependency = 0 if token is None else token.end.cuda_event
            spec.timing_start = 0 if marker is None else marker.cuda_event
            spec.gate_position = position
            positions.append(position)
            tokens.append(token)
            markers.append(marker)
        mask = self.native.queue(hidden, weights, self.experts)
        if self.audit:
            self.check_output(experts, hidden, positions, prepared.leases, weights)
        output = self.workspace.output.clone()
        for i, (lease, token, marker) in enumerate(zip(prepared.leases, tokens, markers, strict=True)):
            if mask & (1 << i):
                if self.probe is not None:
                    self.probe.note(layer, token, marker)
            elif token is not None:
                token.synchronize()  # CUDA already observed this event as complete.
            completion_factory.sequence += 1
            fence = _OrderedComputeFence(self.fences[lease._index], completion_factory,
                                         completion_factory.sequence)
            prepared.release(lease, fence)
        prepared.offset = 6
        prepared.dependency_events = mask.bit_count()
        prepared.base.stats['demand_gpu_wait_events'] += prepared.dependency_events
        self.batches += 1
        return output

    def close(self):
        self.stream.synchronize()
        self.native.close()
        self.graphs.clear()
        self.fences.clear()
