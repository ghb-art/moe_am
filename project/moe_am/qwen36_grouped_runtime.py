"""Native Qwen text decode with a fixed BF16 expert arena and CPU forecasts."""

from collections import OrderedDict, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Queue
from statistics import fmean
import threading
from time import perf_counter_ns
from types import MethodType

from .common import read_json, sha_file
from .cpu_stream_cache import StreamConcurrentExpertSlotCache
from .expert_cache_runtime import TorchBoundedPinnedTransfer, TorchTransferToken
from .layer_lru_13g_cache import LayerScopedLRU, allocate_arena_slots, validate_arena_slots
from .qwen36_grouped_cpu import CAPS, PREFIX_END, SOURCES, Prediction
from .qwen36_spec import EXPERTS, HIDDEN, LAYERS, TARGETS, TOP_K


MODEL_SOURCE = '688d9a8f2830d6729cd2945563f38b710100c086565b97c27c94c96bd9716b9f'
GPU_LIMIT = 24_000_000_000
ALLOCATOR_LIMIT = 22_000_000_000
EXPERT_BYTES = 6_291_456
PER_LAYER = 60
SLOT_COUNT = LAYERS * PER_LAYER
PINNED_STAGES = 8
MAX_STEPS = 64
TEXT_PREFIX = 'model.language_model.'


def load_model(root, guard):
    """Read each checkpoint tensor once, with mmap-backed CPU expert masters."""
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    import transformers
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, GenerationConfig
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as native

    from .cuda_driver_uuid import verify_current_cuda_uuid
    from .qwen36_collect import describe_model, parameter_placement

    if (torch.__version__ != '2.11.0+cu130' or transformers.__version__ != '5.14.1'
            or sha_file(native.__file__) != MODEL_SOURCE):
        raise ValueError('Pinned Qwen native weights and model code required')
    guard()
    properties = torch.cuda.get_device_properties(0)
    if ALLOCATOR_LIMIT > properties.total_memory:
        raise RuntimeError('The device cannot fit the configured allocator budget')
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_LIMIT / properties.total_memory, 0)
    device = torch.device('cuda', 0)
    torch.cuda.current_stream(device=device)
    torch.cuda.synchronize(device=device)
    binding = verify_current_cuda_uuid(torch, guard.latest['uuid'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = perf_counter_ns()
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16,
                                                        attn_implementation='eager', experts_implementation='eager')
    model.generation_config = GenerationConfig.from_pretrained(root, local_files_only=True)
    names = dict(model.named_parameters(remove_duplicate=False))
    fixed_paths = {name for name in names if name.startswith(TEXT_PREFIX) or name == 'lm_head.weight'}
    index = read_json(Path(root)/'model.safetensors.index.json')['weight_map']
    if not fixed_paths.issubset(index) or config.model_type != 'qwen3_5_moe':
        raise ValueError('Qwen checkpoint text tensors or topology differ')
    shards = defaultdict(list)
    for name in sorted(fixed_paths):
        shards[index[name]].append(name)
    cpu_bytes = gpu_bytes = 0
    for shard, members in sorted(shards.items()):
        guard()
        with safe_open(Path(root)/shard, framework='pt', device='cpu') as stream:
            for name in members:
                weight = stream.get_tensor(name)
                if weight.shape != names[name].shape or weight.dtype != torch.bfloat16:
                    raise ValueError(f'Unexpected Qwen checkpoint tensor {name}: {weight.shape} {weight.dtype}')
                if '.mlp.experts.' in name:
                    destination = 'cpu'
                    cpu_bytes += weight.nbytes
                else:
                    destination = device
                    gpu_bytes += weight.nbytes
                set_module_tensor_to_device(model, name, destination, value=weight, dtype=weight.dtype)
        del weight
        guard()
    for name, value in list(model.named_buffers(remove_duplicate=False)):
        if name.startswith(TEXT_PREFIX):
            if value.device.type == 'meta':
                raise ValueError(f'Uninitialized Qwen text buffer {name}')
            set_module_tensor_to_device(model, name, device, value=value)
    model.eval()
    spec, modules = describe_model(model)
    for layer, (_, _, mlp, _) in modules.items():
        if (mlp.experts.gate_up_proj.device.type != 'cpu' or mlp.experts.down_proj.device.type != 'cpu'
                or mlp.gate.weight.device != device or spec['layers'][layer]['ffn_type'] != 'moe'):
            raise ValueError('Qwen routed versus fixed placement changed')
    if cpu_bytes != LAYERS * EXPERTS * EXPERT_BYTES or gpu_bytes + SLOT_COUNT * EXPERT_BYTES >= ALLOCATOR_LIMIT:
        raise ValueError('Qwen expert bytes or remaining allocator headroom differ')
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    setup = dict(model_class=type(model).__name__, model_load_ms=(perf_counter_ns()-started)/1e6,
                 checkpoint_host_expert_bytes=cpu_bytes, checkpoint_fixed_gpu_bytes=gpu_bytes,
                 placement=parameter_placement(model), source_sha256=MODEL_SOURCE, native_eager=True,
                 device_binding=binding, allocator_limit=ALLOCATOR_LIMIT, gpu_target=GPU_LIMIT,
                 weights='original BF16', pinned_staging_bytes=PINNED_STAGES * EXPERT_BYTES)
    guard()
    return model, modules, tokenizer, setup


class ArenaTransfer(TorchBoundedPinnedTransfer):
    def validate_slots(self, slots, slot_bytes):
        validate_arena_slots(slots, slot_bytes, device=self.stream.device)
        # The staging tensors are separate owners, unlike the GPU arena views.
        TorchBoundedPinnedTransfer.validate_slots(self, [self.standalone_example], slot_bytes)


class QwenCache(LayerScopedLRU, StreamConcurrentExpertSlotCache):
    def _retain_or_finish_transfer(self, token):
        if type(token) is not TorchTransferToken:
            raise TypeError('Expected actual CUDA event from the pooled transfer')
        if token.query():
            token.synchronize()
            return False
        self.consumer_stream.wait_event(token.event)
        self.stats['demand_gpu_wait_events'] += 1
        return True

    def reset_stream(self):
        self.consumer_stream.synchronize()
        self.transport.stream.synchronize()
        with self._metadata_lock:
            if self._demand_active or self._starting or any(slot.pins for slot in self._slots):
                raise RuntimeError('Cannot clear live Qwen expert leases')
            for slot in self._slots:
                self._reap(slot)
                slot.key, slot.touched = None, 0
            self._by_key.clear()
            self._clock = 0
            self._speculative_token = None


def make_cache(modules):
    import torch

    model_stream = torch.cuda.current_stream()
    copy_stream = torch.cuda.Stream()
    masters = [(parts[2].experts.gate_up_proj.detach(), parts[2].experts.down_proj.detach())
               for parts in modules.values()]

    def lookup(key):
        partition, expert = key
        return tuple(weight[expert] for weight in masters[partition - 1])

    shapes = lookup((1, 0))
    slots = allocate_arena_slots(shapes, SLOT_COUNT, device=model_stream.device, torch=torch)
    pinned = [tuple(torch.empty_like(example, device='cpu', pin_memory=True) for example in shapes)
              for _ in range(PINNED_STAGES)]
    transfer = ArenaTransfer(lookup, copy_stream, pinned)
    transfer.standalone_example = tuple(torch.empty_like(x, device=model_stream.device) for x in shapes)
    cache = QwenCache(slots, consumer_stream=model_stream, slot_bytes=EXPERT_BYTES,
                      cache_budget_bytes=SLOT_COUNT * EXPERT_BYTES, transport=transfer,
                      layer_slot_counts={layer + 1: PER_LAYER for layer in range(LAYERS)})
    del transfer.standalone_example
    return cache


class AsyncCPU:
    """Handle legal CUDA→CPU snapshots and independent demand-prioritized prefetch."""
    def __init__(self, torch, method, model_stream, cache, predictor, guard):
        self.torch, self.method, self.model_stream = torch, method, model_stream
        self.cache, self.predictor, self.guard = cache, predictor, guard
        self.copy_stream = torch.cuda.Stream(device=model_stream.device)
        count = LAYERS + 2 * (PREFIX_END + 1) if method == 'ours' else LAYERS
        self.source = torch.empty((MAX_STEPS, count, HIDDEN), dtype=torch.bfloat16, device='cpu', pin_memory=True)
        self.tasks = Queue(maxsize=8192)
        self.condition = threading.Condition()
        self.pending = OrderedDict()
        self.gates = [-1] * MAX_STEPS
        self.rows, self.ready = {}, []
        self.predictions_ready_in_time = 0
        self.error = None
        self.closed = False
        self.work = threading.Thread(target=self.predict, name='qwen_cpu_predictor')
        self.prefetch = threading.Thread(target=self.transfer, name='qwen_prefetch')
        self.work.start()
        self.prefetch.start()

    def post(self, step, field, layer, data):
        if not 0 <= step < MAX_STEPS:
            raise ValueError('Qwen trace exceeded the declared decode length')
        index = layer if field == 'z' else LAYERS + layer + (PREFIX_END+1 if field == 'm' else 0)
        destination = self.source[step, index]
        if (data.dtype != self.torch.bfloat16 or data.shape != (1, 1, HIDDEN)
                or data.device != self.model_stream.device):
            raise ValueError(f'Unexpected Qwen branch or normalization shape {data.shape}')
        ready, copied = self.torch.cuda.Event(), self.torch.cuda.Event(blocking=True)
        queued = perf_counter_ns()
        ready.record(self.model_stream)
        with self.torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(ready)
            destination.copy_(data.detach().reshape(-1), non_blocking=True)
            data.record_stream(self.copy_stream)
            copied.record(self.copy_stream)
        triggers = field == 'z' and (layer in SOURCES if self.method == 'ours' else layer + 1 in TARGETS)
        if triggers:
            self.tasks.put_nowait((step, layer, copied, destination, queued))

    def finish_step(self, step):
        if self.method == 'ours':
            ready = self.torch.cuda.Event(blocking=True)
            ready.record(self.copy_stream)
            self.tasks.put_nowait((step, None, ready, None, None))

    def gate(self, step, layer):
        if layer != self.gates[step] + 1:
            raise ValueError('Qwen gates ran outside native layer order')
        with self.condition:
            self.gates[step] = layer
            if self.pending:
                self.condition.notify()

    def predict(self):
        try:
            with self.torch.inference_mode():
                while True:
                    task = self.tasks.get()
                    if task is None:
                        return
                    step, layer, event, value, queued = task
                    event.synchronize()
                    if layer is None:
                        values = self.source[step]
                        self.predictor.commit(step, values[:LAYERS],
                                              values[LAYERS:LAYERS+PREFIX_END+1], values[LAYERS+PREFIX_END+1:])
                    else:
                        predictions = self.predictor.forecast(step, layer, value)
                        ready = perf_counter_ns()
                        with self.condition:
                            for target, ids, coordinate in predictions:
                                key = step, target
                                if key in self.rows:
                                    raise ValueError('Qwen prediction was published twice')
                                self.rows[key] = ids, coordinate
                                self.ready.append((ready-queued)/1e6)
                                if self.gates[step] < target and not self.closed:
                                    self.predictions_ready_in_time += 1
                                    self.pending[key] = ids[:CAPS[target]]
                            self.condition.notify()
        except BaseException as problem:
            self.error = problem
            with self.condition:
                self.closed = True
                self.condition.notify()

    def transfer(self):
        token = None
        try:
            with self.torch.inference_mode():
                while True:
                    with self.condition:
                        if self.closed:
                            return
                        available = [(key, experts) for key, experts in self.pending.items()
                                     if self.gates[key[0]] < key[1]]
                        if len(available) != len(self.pending):
                            self.pending = OrderedDict(available)
                        if not available or token is not None and not token.query():
                            self.condition.wait(.0002 if available else None)
                            continue
                    issued = False
                    for key, experts in available:
                        step, target = key
                        missing = False
                        for expert in experts:
                            if self.gates[step] >= target or self.closed:
                                break
                            slot_key = target + 1, expert
                            if self.cache.resident(slot_key) != 'missing':
                                continue
                            missing = True
                            if self.cache.prefetch(slot_key, protected=tuple((target+1, e) for e in experts)):
                                _, _, token = self.cache.last_prefetch_submission
                                issued = True
                                break
                        if issued:
                            break
                        if not missing:
                            with self.condition:
                                self.pending.pop(key, None)
                    if not issued:
                        with self.condition:
                            self.condition.wait(.0002)
        except BaseException as problem:
            self.error = problem

    def finish(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.tasks.put_nowait(None)
        self.work.join(timeout=180)
        self.prefetch.join(timeout=180)
        if self.work.is_alive() or self.prefetch.is_alive():
            raise RuntimeError('Qwen background worker did not drain')
        self.copy_stream.synchronize()
        if self.error is not None:
            raise RuntimeError('Qwen prediction or prefetch failed') from self.error


class NativeDispatch:
    """Only replace packed expert weight lookup. Preserve native math and ordering."""
    def __init__(self, torch, model, modules, cache, actor, guard, audit=None):
        self.torch, self.model, self.modules, self.cache = torch, model, modules, cache
        self.actor, self.guard, self.audit = actor, guard, audit
        self.step = -2
        self.prefill_ns = self.decode_ns = None
        self.routes = []
        self.decode_copy_start = None
        self.zero_index = torch.zeros(1, device=cache.consumer_stream.device, dtype=torch.int64)

    def model_pre(self, module, args, kwargs):
        self.guard()
        self.step += 1
        if self.step == -1:
            self.prefill_ns = perf_counter_ns()
        elif self.step == 0:
            self.decode_ns = perf_counter_ns()
            self.decode_copy_start = self.cache.transport.started, self.cache.stats['prefetch_started']
        if self.step >= 0:
            self.routes.append([])

    def model_post(self, module, args, output):
        if self.step >= 0 and self.actor is not None:
            self.actor.finish_step(self.step)

    def tensor_hook(self, branch, layer):
        def run(module, args, output=None):
            if self.step < 0:
                return
            data = args[0] if output is None else output[0] if isinstance(output, tuple) else output
            if self.audit is not None and branch in self.audit:
                from .qwen36_collect import bitwise_equal

                wanted = self.audit[branch][self.step, layer]
                if not bitwise_equal(data.reshape(-1), wanted):
                    raise ValueError(f'Qwen real {branch} differs in smoke at {self.step}/{layer}')
            if self.actor is not None:
                if self.actor.method == 'ours' and (branch == 'z' or layer <= PREFIX_END):
                    self.actor.post(self.step, branch, layer, data)
                elif self.actor.method != 'ours' and branch == 'norm':
                    self.actor.post(self.step, 'z', layer, data)
        return run

    def forward(self, layer):
        def run(module, hidden_states, top_k_index, top_k_weights):
            torch, cache = self.torch, self.cache
            F = torch.nn.functional
            final = torch.zeros_like(hidden_states)
            positions = None
            if self.step >= 0:
                ids = top_k_index.detach().cpu().reshape(-1).tolist()
                if len(ids) != TOP_K or len(set(ids)) != TOP_K:
                    raise ValueError('Native Qwen route is not a single Top-8 selection')
                self.routes[self.step].append(ids)
                if self.actor is not None:
                    self.actor.gate(self.step, layer)
                positions = {expert: rank for rank, expert in enumerate(ids)}
                experts = sorted(ids)
                cache.begin_demand(tuple((layer + 1, expert) for expert in experts))
            else:
                mask = F.one_hot(top_k_index, num_classes=EXPERTS).permute(2, 1, 0)
                experts = mask.sum(dim=(-1, -2)).gt(0).nonzero().view(-1).cpu().tolist()
            try:
                for expert in experts:
                    lease = cache.acquire((layer+1, expert))
                    try:
                        if positions is None:
                            rank, token_idx = torch.where(mask[expert])
                            value = hidden_states[token_idx]
                            scores = top_k_weights[token_idx, rank, None]
                        else:
                            rank = positions[expert]
                            token_idx = self.zero_index
                            value = hidden_states
                            scores = top_k_weights[:, rank:rank+1]
                        gate, up = F.linear(value, lease.slot[0]).chunk(2, dim=-1)
                        activated = module.act_fn(gate) * up
                        expert_value = F.linear(activated, lease.slot[1]) * scores
                        final.index_add_(0, token_idx, expert_value.to(final.dtype))
                    finally:
                        event = torch.cuda.Event()
                        event.record(cache.consumer_stream)
                        if cache.poisoned:
                            cache.release_after_poison(lease, event)
                        else:
                            cache.release(lease, event)
            finally:
                if positions is not None:
                    cache.end_demand()
            return final
        return run

    @contextmanager
    def install(self):
        with ExitStack() as stack:
            stack.callback(self.model.register_forward_pre_hook(self.model_pre, with_kwargs=True).remove)
            stack.callback(self.model.register_forward_hook(self.model_post).remove)
            for layer, (_, attention, mlp, norm) in self.modules.items():
                experts = mlp.experts
                if 'forward' in vars(experts):
                    raise ValueError('An existing Qwen expert wrapper already owns forward')
                experts.forward = MethodType(self.forward(layer), experts)
                stack.callback(delattr, experts, 'forward')
                own = self.actor is not None and self.actor.method == 'ours'
                if own or self.audit is not None:
                    stack.callback(norm.register_forward_pre_hook(self.tensor_hook('z', layer)).remove)
                    if layer <= PREFIX_END or self.audit is not None:
                        stack.callback(attention.register_forward_hook(self.tensor_hook('a', layer)).remove)
                        stack.callback(mlp.register_forward_hook(self.tensor_hook('m', layer)).remove)
                if self.actor is not None and not own and layer + 1 in TARGETS:
                    stack.callback(norm.register_forward_hook(self.tensor_hook('norm', layer)).remove)
            yield


def measure(model, modules, tokenizer, cache, row, truth, metadata, method, scorer, history, correction,
            guard, *, maximum, smoke):
    import torch
    from .adapters import reset_request_state
    from .collector import generation_config
    from .grouped_budget_compare import forecast_quality
    from .local_cross_layer_request import _stop_reason

    started = perf_counter_ns()
    cached = cache.transport.started
    ids = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
    if ids != metadata['prefill_token_ids']:
        raise ValueError('Qwen tokenizer input differs from the stored trace')
    inputs = torch.tensor([ids], dtype=torch.int64, device=cache.consumer_stream.device)
    reset_request_state(model)
    torch.manual_seed(17)
    actor = None
    if method != 'demand':
        predictor = Prediction(method, scorer, history, correction, row['id'], row['document_group'])
        actor = AsyncCPU(torch, method, cache.consumer_stream, cache, predictor, guard)
    audit = {short: truth[long] for short, long in (('a', 'a'), ('m', 'ffn'), ('z', 'router_residual'))} if smoke else None
    dispatch = NativeDispatch(torch, model, modules, cache, actor, guard, audit)
    try:
        with torch.inference_mode(), dispatch.install():
            output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    generation_config=generation_config(model, maximum))
            generated = output.sequences[0, len(ids):].detach().cpu().tolist()
            cache.consumer_stream.synchronize()
            model_done = perf_counter_ns()
            tokenizer.decode(generated, skip_special_tokens=True)
            text_ready = perf_counter_ns()
        del output
    finally:
        if actor is not None:
            actor.finish()
        cache.consumer_stream.synchronize()
        cache.transport.stream.synchronize()
    ended = perf_counter_ns()
    steps = len(generated) - 1
    stop = _stop_reason(generated, model.generation_config.eos_token_id, maximum)
    if stop == 'max_new_tokens':
        stop = 'length'  # Name used by the original Qwen collector.
    expected = metadata['generated_token_ids'][:maximum]
    if generated != expected:
        mismatch = next((i for i, (a, b) in enumerate(zip(generated, expected)) if a != b),
                        min(len(generated), len(expected)))
        raise ValueError(f'Native Qwen tokens differ for {row["id"]}, first index {mismatch}, '
                         f'generated {len(generated)}, expected {len(expected)}')
    if maximum == 65 and stop != metadata['stop_reason']:
        raise ValueError(f'Native Qwen stop reason differs: {stop} vs {metadata["stop_reason"]}')
    if len(dispatch.routes) != steps or steps < 1:
        raise ValueError('Qwen did not capture the full native decode route grid')
    actual = torch.tensor(dispatch.routes, dtype=torch.int64)
    if not torch.equal(actual, truth['expert_ids'][:steps]):
        raise ValueError('Cached Qwen route differs from the original native labels')
    copies = cache.transport.started - dispatch.decode_copy_start[0]
    prefetch = cache.stats['prefetch_started'] - dispatch.decode_copy_start[1]
    import hashlib
    item = dict(id=row['id'], category='GSM8K', decode_steps=steps, generated_ids=generated, stop_reason=stop,
                native_sha256=hashlib.sha256(actual.numpy().tobytes()).hexdigest(),
                request_ms=(ended-started)/1e6, prefill_ms=(dispatch.decode_ns-dispatch.prefill_ns)/1e6,
                decode_ms_per_token=(model_done-dispatch.decode_ns)/1e6/steps, tail_ms=(ended-text_ready)/1e6,
                prefill_copies=dispatch.decode_copy_start[0]-cached, decode_demand_copies=copies-prefetch,
                decode_prefetch_copies=prefetch, gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    if actor is not None:
        predictions = {key: ids for key, (ids, _) in actor.rows.items()}
        item.update(forecast_quality(predictions, dispatch.routes, TARGETS, TOP_K))
        item['cpu_ready_ms'] = fmean(actor.ready)
        item['predictions_before_native_ids'] = actor.predictions_ready_in_time
        item['matching_rows'] = sum(coord is not None for _, coord in actor.rows.values())
        from .common import digest
        item['prediction_sha256'] = digest([(step, layer, ids, coord) for (step, layer), (ids, coord) in actor.rows.items()])
        if method == 'ours' and actor.predictor.done != steps:
            raise ValueError('The Qwen online history did not commit every complete token')
    return item
