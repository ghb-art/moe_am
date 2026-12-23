"""Independent Qwen frontends for the offloading baselines."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Event, Lock
from time import perf_counter_ns
from types import MethodType, SimpleNamespace

from .qwen36_spec import EXPERTS, HIDDEN, LAYERS, TOP_K


PROJECT = Path(__file__).resolve().parent.parent
FATE = Path('/opt/moe/data/execution/deepseek_native_baselines_13g_v1/upstream') / (
    'Fate_open-f7c0eebc9648b0335c2f18a85acf88a438096480')
DALI = PROJECT/'data/five_paper_author_13g_80_v1/execution/dali-release/ktransformers/dali'
INTERMEDIATE = 512
EXPERT_BYTES = 6_291_456
FATE_RUNTIME_RESERVE_BYTES = 3_500_000_000


def method_sources(method):
    paths = [Path(__file__)]
    if method == 'mixtral':
        paths.extend((PROJECT/'vendor/mixtral_offloading/expert_cache.py', PROJECT/'moe_am/native_mixtral_offloading.py'))
    elif method == 'fate':
        paths.extend(FATE / file for file in ('expert_ARC_cache.py', 'quantizer.py', 'utils/bit_pack.py',
                                             'models/DeepSeekMoE/modeling_deepseek.py'))
        paths.append(PROJECT/'moe_am/native_fate_13g.py')
    elif method == 'dali':
        paths.extend(DALI/'util'/file for file in ('prefetch_tool.py', 'cache_tool.py', 'find_exe_plan.py'))
        paths.append(PROJECT/'moe_am/native_dali_13g.py')
    elif method == 'infinity':
        from .qwen36_wildchat_infinity import provenance
        paths.extend(provenance())
    else:
        raise ValueError(f'Unknown standalone Qwen baseline {method}')
    return paths


def shared(block, hidden):
    return block.shared_expert_gate(hidden).sigmoid() * block.shared_expert(hidden)


def parts(torch, selected, weights):
    flat = selected.reshape(-1)
    counts = Counter(flat.tolist())
    order = flat.argsort(stable=True)
    token = order // TOP_K
    coeff = weights.reshape(-1).index_select(0, order).unsqueeze(1)
    offset = 0
    data = {}
    for expert, count in sorted(counts.items()):
        data[expert] = (token[offset:offset+count], coeff[offset:offset+count])
        offset += count
    return counts, data


def combine(flat, data, outputs):
    result = flat.new_zeros(flat.shape)
    for expert in sorted(outputs):
        token, coeff = data[expert]
        result.index_add_(0, token, (outputs[expert] * coeff).to(flat.dtype))
    return result


class Standalone:
    """Generation lifecycle and route collection shared by independent backends."""

    def __init__(self, model, modules, backend):
        self.model, self.modules, self.backend = model, modules, backend
        self.forecast = getattr(backend, 'early_forecast', None)
        self.cache = backend
        self.handle = model.register_forward_pre_hook(self._start, with_kwargs=True)
        for layer, (_, _, block, _) in modules.items():
            block.forward = MethodType(partial(self._forward, layer), block)

    def _start(self, _model, _args, _kwargs):
        self.guard()
        self.step += 1
        if self.step == 0:
            self.decode_start = perf_counter_ns(), self.cache.copies()
        if self.step >= 0:
            self.routes.append([])

    def _forward(self, layer, block, hidden_states):
        hidden = hidden_states.reshape(-1, HIDDEN)
        if self.forecast is not None:
            self.forecast(layer, hidden, self.step < 0)
        logits, weights, selected = block.gate(hidden)
        if self.step >= 0:
            self.routes[self.step].append(selected[0].tolist())
        output = self.backend.forward(layer, block, hidden, logits, weights, selected, self.step < 0)
        return output.reshape_as(hidden_states)

    def begin(self, _row, _scorer, _history, guard):
        self.guard = guard
        self.step, self.decode_start, self.routes = -2, None, []
        self.copies_start = self.cache.copies()

    def end(self):
        self.backend.finish()

    def close(self):
        try:
            self.backend.close()
        finally:
            self.handle.remove()
            for _, _, block, _ in self.modules.values():
                del block.forward


class Mixtral:
    """Author eviction groups and four exchange buffers, with native Qwen Gate."""

    def __init__(self, torch, modules, guard):
        from .native_mixtral_offloading import BUFFER_COUNT, DemandCache, PackedExpert, UPSTREAM_COMMIT

        self.torch = torch
        self.width = 59
        self.cache = DemandCache(partial(PackedExpert, HIDDEN, INTERMEDIATE, 'cuda:0'),
                                 main_size=LAYERS*self.width, offload_size=0, buffer_size=BUFFER_COUNT)
        stage = PackedExpert(HIDDEN, INTERMEDIATE, 'cpu')
        for layer, (_, _, block, _) in modules.items():
            guard()
            self.add_host_slots((layer+1)*(EXPERTS-self.width))
            for expert, (gate, down) in enumerate(zip(block.experts.gate_up_proj, block.experts.down_proj, strict=True)):
                stage.gate_up.copy_(gate)
                stage.down.copy_(down)
                self.cache.add_expert_storage((layer, expert), stage.storage, eviction_group=layer,
                                              offload=expert < EXPERTS-self.width)
            del gate, down, block.experts
        self.setup = dict(engine='Mixtral Offloading author ExpertCache, Qwen BF16 weight adapter',
                          upstream_commit=UPSTREAM_COMMIT, slots=LAYERS*self.width + BUFFER_COUNT,
                          temporary_expert_slots=BUFFER_COUNT, expert_bytes=EXPERT_BYTES,
                          pinned_cpu_payload_bytes=(LAYERS*(EXPERTS-self.width)+BUFFER_COUNT)*EXPERT_BYTES,
                          pinned_host_arenas_bytes=sum(a.nbytes for a in self.cache.host_arenas),
                          copies_include='one H2D per author exchange; one additional D2H per exchange')

    def add_host_slots(self, needed):
        # PyTorch rounds every pinned allocation to a power of two. Use fixed
        # slabs so a layer's 197 experts do not reserve a 2 GiB block.
        slab_bytes = 128 << 20
        remaining = LAYERS*(EXPERTS-self.width) - len(self.cache.offloaded_storages)
        while len(self.cache.offloaded_storages) < needed:
            count = min(remaining, slab_bytes//EXPERT_BYTES)
            slab = self.torch.empty(slab_bytes, dtype=self.torch.uint8, pin_memory=True)
            storage = slab.untyped_storage()
            self.cache.host_arenas.append(slab)
            for expert in range(count):
                start = expert*EXPERT_BYTES
                self.cache.offloaded_storages.append(storage[start:start+EXPERT_BYTES])
                self.cache.offloaded_infos.append(None)
            remaining -= count

    def forward(self, layer, block, hidden, _logits, weights, selected, _prefill):
        _, data = parts(self.torch, selected, weights)
        active = tuple((layer, expert) for expert in data)
        outputs = {expert: module(hidden.index_select(0, data[expert][0]))
                   for (_, expert), module in self.cache.load_experts(*active, unordered=True)}
        return combine(hidden, data, outputs) + shared(block, hidden)

    def copies(self):
        return self.cache.swaps, 0

    def finish(self):
        if self.cache.active:
            raise RuntimeError('The author Mixtral cache still owns exchange buffers')
        self.torch.cuda.synchronize()

    def clear(self):
        # Restore the author startup inventory so the first formal request starts identically.
        for layer in range(LAYERS):
            group = self.cache.group_infos[layer]
            wanted = {(layer, i) for i in range(EXPERTS-self.width, EXPERTS)}
            into = sorted(wanted - group.main_infos.keys())
            out = sorted(group.main_infos.keys() - wanted)
            for a, b in zip(into, out, strict=True):
                self.cache._swap(group.offloaded_infos[a], group.main_infos[b])
            for expert in sorted(group.main_infos):
                group.main_infos.move_to_end(expert)
        self.finish()

    close = finish


class StagedWeights:
    """Bounded BF16 staging for DALI's GPU copies from immutable Qwen masters."""

    def __init__(self, torch):
        self.torch = torch
        self.stream = torch.cuda.Stream()
        self.arena = torch.empty((16, EXPERT_BYTES//2), dtype=torch.bfloat16, pin_memory=True)
        self.events = [None] * len(self.arena)
        self.next = self.demand = self.speculative = 0

    def stage(self, weights, speculative, target=None):
        torch = self.torch
        index = self.next
        self.next = (index + 1) % len(self.arena)
        event = self.events[index]
        if event is not None and not event.query():
            event.synchronize()
        stage = self.arena[index]
        split = weights[0].numel()
        stage[:split].copy_(weights[0].reshape(-1))
        stage[split:].copy_(weights[1].reshape(-1))
        with torch.cuda.stream(self.stream):
            if target is None:
                target = torch.empty_like(stage, device='cuda:0')
            target.copy_(stage, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        self.events[index] = event
        if speculative:
            self.speculative += 1
        else:
            self.demand += 1
        return target, event


class Dali:
    """DALI calibrated residual forecast and paper Algorithms 1 and 2 for Qwen."""

    def __init__(self, torch, model, modules, history, guard):
        from . import native_dali_13g as algorithm, qwen36_grouped_cpu as trace
        from safetensors import safe_open
        from .common import sha_file

        self.torch, self.modules, self.algorithm = torch, modules, algorithm
        self.host = [(block.experts.gate_up_proj.detach(), block.experts.down_proj.detach())
                     for _, _, block, _ in modules.values()]
        gains = trace.Scorer(modules, epsilon=model.config.text_config.rms_norm_eps)
        total = torch.zeros((LAYERS, HIDDEN), dtype=torch.float64)
        frequency = torch.zeros((LAYERS, EXPERTS), dtype=torch.int64)
        count = 0
        for row in history:
            guard()
            if sha_file(row['trace_path']) != row['trace_sha256']:
                raise ValueError('DALI calibration trajectory changed')
            with safe_open(row['trace_path'], framework='pt', device='cpu') as source:
                res = gains.normalized(source.get_tensor('router_residual')[1:]).float()
                total[1:] += (res[:, 1:] - res[:, :-1]).sum(dim=0, dtype=torch.float64)
                for layer, ids in enumerate(source.get_tensor('expert_ids')[1:].transpose(0, 1)):
                    frequency[layer].add_(ids.flatten().bincount(minlength=EXPERTS))
                count += len(res)
        if not count or not bool(total.isfinite().all()):
            raise ValueError('DALI calibration requires finite real trajectories')
        self.delta = (total/count).to('cuda:0', torch.bfloat16)
        self.transfer = StagedWeights(torch)
        self.costs, self.transfer_ns = algorithm.profile(tuple(w.pin_memory() for w in self.weights(0, 0)))
        self.width = 58
        self.initial = frequency.argsort(dim=1, descending=True, stable=True)[:, :self.width].tolist()
        self.resident = [dict() for _ in range(LAYERS)]
        self.prefetched = [dict() for _ in range(LAYERS)]
        self.counts = [Counter() for _ in range(LAYERS)]
        self.steps = [0] * LAYERS
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='qwen-dali-experts')
        for layer, experts in enumerate(self.initial):
            guard()
            for expert in experts:
                self.resident[layer][expert] = self.transfer.stage(self.weights(layer, expert), False)
        self.finish()
        self.setup = dict(engine='Independent DALI Algorithms 1/2; Qwen hybrid attention uses native HF',
                          calibration_tokens=count, slots=self.width*LAYERS, expert_bytes=EXPERT_BYTES,
                          transfer_ns=self.transfer_ns, cached_expert_costs_ns=self.costs,
                          pinned_staging_bytes=self.transfer.arena.nbytes,
                          overlap_forecast_limit=algorithm.PREFETCH)

    def weights(self, layer, expert):
        return tuple(weight[expert] for weight in self.host[layer])

    def resident_weights(self, record):
        packed, event = record
        stream = self.torch.cuda.current_stream()
        stream.wait_event(event)
        packed.record_stream(stream)
        cut = 2*INTERMEDIATE*HIDDEN
        return packed[:cut].view(2*INTERMEDIATE, HIDDEN), packed[cut:].view(HIDDEN, INTERMEDIATE)

    def forward(self, layer, block, hidden, _logits, probabilities, selected, prefill):
        torch, algorithm = self.torch, self.algorithm
        counts, data = parts(torch, selected, probabilities)
        cache, arrived = self.resident[layer], self.prefetched[layer]
        cpu, gpu = algorithm.assign(counts, cache.keys() | arrived.keys(), self.costs, self.transfer_ns)
        if not prefill and layer + 1 < LAYERS:
            target = layer + 1
            gate = self.modules[target][2].gate
            _, weights, ids = gate(hidden + self.delta[target])
            ranked = ids.gather(-1, weights.argsort(descending=True, stable=True))[0].tolist()
            for expert in ranked[:algorithm.PREFETCH]:
                if expert not in self.resident[target] and expert not in self.prefetched[target]:
                    self.prefetched[target][expert] = self.transfer.stage(self.weights(target, expert), True)

        def cpu_compute(value, indices):
            with torch.inference_mode():
                return {e: algorithm.ffn(value.index_select(0, indices[e]), self.weights(layer, e)) for e in cpu}

        future = self.pool.submit(cpu_compute, hidden.cpu(), {e: data[e][0].cpu() for e in cpu}) if cpu else None
        out = {}
        for expert in gpu:
            record = cache.get(expert, arrived.get(expert))
            if record is None:
                record = self.transfer.stage(self.weights(layer, expert), False)
            out[expert] = algorithm.ffn(hidden.index_select(0, data[expert][0]), self.resident_weights(record))
        value = shared(block, hidden)
        if future is not None:
            out.update({expert: result.to(hidden.device) for expert, result in future.result().items()})
        arrived.clear()
        if not prefill:
            self.counts[layer].update(counts)
            self.steps[layer] += 1
            if self.steps[layer] % algorithm.WINDOW == 0:
                replacements = algorithm.replacements(cache, self.counts[layer])
                self.counts[layer].clear()
                if replacements:
                    self.transfer.stream.wait_stream(torch.cuda.current_stream())
                    for old, new in replacements:
                        cache[new] = self.transfer.stage(self.weights(layer, new), False, cache.pop(old)[0])
        return combine(hidden, data, out) + value

    def copies(self):
        return self.transfer.demand, self.transfer.speculative

    def finish(self):
        self.torch.cuda.synchronize()
        for staging in self.prefetched:
            staging.clear()

    def clear(self):
        self.finish()
        for layer, wanted in enumerate(self.initial):
            cache = self.resident[layer]
            for old, new in zip(sorted(cache.keys()-set(wanted)), sorted(set(wanted)-cache.keys()), strict=True):
                cache[new] = self.transfer.stage(self.weights(layer, new), False, cache.pop(old)[0])
            self.steps[layer] = 0
            self.counts[layer].clear()
        self.finish()

    def close(self):
        self.pool.shutdown(wait=True)
        self.finish()


class Fate:
    """Fate author ARC, INT4/INT2, percentile and source-Norm prediction."""

    def __init__(self, torch, model, modules, guard):
        import sys
        from statistics import median

        from .qwen36_grouped_runtime import ALLOCATOR_LIMIT

        sys.path.insert(0, str(FATE))
        from . import native_fate_13g as vendor

        self.torch, self.vendor = torch, vendor
        self.stream, self.input = torch.cuda.Stream(), torch.cuda.Stream()
        self.cpu_gate = [block.gate.weight.detach().cpu().contiguous() for _, _, block, _ in modules.values()]
        self.mutex = Lock()
        self.demand = self.speculative = 0
        options = SimpleNamespace(device='cuda:0', quan_map=[4]*LAYERS, hidden_act='silu')
        self.compute = vendor.expert_class(FATE)(options, 0, False, self.stream)
        self.host = []
        for layer, (_, _, block, _) in modules.items():
            guard()
            packed = []
            for gate, down in zip(block.experts.gate_up_proj, block.experts.down_proj, strict=True):
                projections = (*gate.detach().chunk(2, dim=0), down.detach())
                packed.append({bits: tuple(self.compute.pin_weights(vendor.quantize(w, bits)) for w in projections)
                               for bits in (2, 4)})
            self.host.append(packed)
            del projections, gate, down, block.experts
            print(f'Fate author quantization {layer+1}/{LAYERS}', flush=True)
        sample = self.host[0][0]
        self.payload = sum(part[key].nbytes for item in sample.values() for part in item for key in ('W_q', 'scale_zero'))
        packed_bytes = sum(part[key].nbytes for part in sample[4] for key in ('W_q', 'scale_zero'))
        available = ALLOCATOR_LIMIT - torch.cuda.memory_reserved() - FATE_RUNTIME_RESERVE_BYTES
        total_count = min(LAYERS * EXPERTS, available // packed_bytes)
        width, extra = divmod(total_count-3*EXPERTS, LAYERS-3)
        if not TOP_K <= width <= EXPERTS:
            raise ValueError('The author Fate resident layout does not fit the GPU allocator budget')
        self.widths = [EXPERTS]*3 + [width+(i<extra) for i in range(LAYERS-3)]
        self.arcs, self.cache = [], []
        self.futures = [None]*LAYERS
        self.retired = []
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='qwen-fate-gate')
        for layer, width in enumerate(self.widths):
            guard()
            self.arcs.append(vendor.ARC_Cache(width))
            self.cache.append({expert: self.copy(layer, expert, 4, False) for expert in range(width)})
        packed = self.cache[3][0]
        row = torch.zeros((1, HIDDEN), dtype=torch.bfloat16, device='cuda:0')
        position = torch.zeros((3, 1, 1), dtype=torch.long, device=row.device)
        embedding = model.model.language_model.rotary_emb(row.unsqueeze(0), position)
        costs = {}
        for name, fn in (('compute', lambda: self.expert(row, packed)),
                         ('gate', lambda: modules[3][2].gate(row)),
                         ('attention', lambda: modules[3][1](row.unsqueeze(0), position_embeddings=embedding,
                                                             attention_mask=None)),
                         ('transfer', lambda: self.copy(3, 0, 4, False))):
            times = []
            for _ in range(6):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            costs[name] = median(times[1:])
        # Keep the author's time-dependent cap and percentile on the Qwen expert width.
        window = TOP_K*costs['compute'] + costs['attention'] + costs['gate']
        self.limit = min(EXPERTS, int(window/costs['transfer']))
        self.setup = dict(engine='Fate author ARC and quantizer with native Qwen attention/router',
                          slots=sum(self.widths), layer_slots=self.widths, gpu_expert_bytes=packed_bytes,
                          gpu_runtime_reserve_bytes=FATE_RUNTIME_RESERVE_BYTES,
                          source_norm_one_layer=True, percentile=.75, decode_limit=self.limit,
                          timing_profile_ms=costs, cache_expert_bits=4, prefill_low_workload_bits=2,
                          pinned_cpu_payload_bytes=self.payload*LAYERS*EXPERTS, native_equivalence=False)

    def expert(self, hidden, packed):
        self.compute.gate, self.compute.up, self.compute.down = packed
        stream = self.torch.cuda.current_stream()
        try:
            for part in packed:
                part['W_q'].record_stream(stream)
                part['scale_zero'].record_stream(stream)
            self.compute.dequan_experts()
            return self.compute(hidden)
        finally:
            self.compute.clear()

    def copy(self, layer, expert, bits, prefetch):
        with self.mutex:
            weights = tuple(self.compute.load_from_cpu(w) for w in self.host[layer][expert][bits])
            if prefetch:
                self.speculative += 1
            else:
                self.demand += 1
        return weights

    def forecast(self, target, hidden, prefill):
        if self.widths[target] == EXPERTS:
            return
        torch = self.torch
        dst = torch.empty_like(hidden, device='cpu', pin_memory=True)
        self.input.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.input):
            dst.copy_(hidden, non_blocking=True)
            hidden.record_stream(self.input)
            ready = torch.cuda.Event()
            ready.record()
        obsolete = Event()
        resident = set(self.cache[target])

        def run():
            ready.synchronize()
            if obsolete.is_set():
                return {}, None
            with torch.inference_mode():
                probs = torch.nn.functional.linear(dst, self.cpu_gate[target]).softmax(-1)
                low = set()
                if prefill:
                    counts = Counter(probs.topk(TOP_K, dim=-1).indices.flatten().tolist())
                    order = sorted(counts, key=lambda e: (-counts[e], e))
                    limit, used = sum(counts.values()) * self.vendor.PREFILL_INT2_RATIO, 0
                    for e in reversed(order):
                        if used + counts[e] > limit:
                            break
                        used += counts[e]
                        low.add(e)
                else:
                    order = self.vendor.decode_candidates(probs, self.limit)
                staged = {}
                with torch.cuda.stream(self.stream):
                    for e in order:
                        if obsolete.is_set():
                            break
                        if e not in resident:
                            bits = 2 if e in low else 4
                            staged[e] = (bits, self.copy(target, e, bits, True))
                    if obsolete.is_set():
                        # These buffers belong to the copy stream and will not be
                        # consumed by the model after the target layer passed.
                        return {}, None
                    event = torch.cuda.Event()
                    event.record()
                return staged, event

        self.futures[target] = self.pool.submit(run), obsolete

    def arrivals(self, layer):
        task, self.futures[layer] = self.futures[layer], None
        if task is None:
            return {}
        future, expired = task
        if not future.done():
            expired.set()
            if not future.cancel():
                self.retired.append(future)
            return {}
        staged, event = future.result()
        if event is not None:
            self.torch.cuda.current_stream().wait_event(event)
        return staged

    def early_forecast(self, layer, hidden, prefill):
        self.reap_retired()
        if layer + 1 < LAYERS:
            self.forecast(layer + 1, hidden, prefill)

    def reap_retired(self, *, drain=False):
        # A finished Future owns its GPU results until its last reference dies.
        for index in reversed(range(len(self.retired))):
            if drain or self.retired[index].done():
                self.retired.pop(index).result()

    def forward(self, layer, block, hidden, _logits, weights, selected, prefill):
        counts, data = parts(self.torch, selected, weights)
        ready = self.arrivals(layer)
        previous = self.cache[layer]
        arc = self.arcs[layer]
        arc.update_list(list(dict.fromkeys(selected.flatten().tolist())))
        resident = set(arc.T1) | set(arc.T2)
        cache = self.cache[layer] = {expert: weights for expert, weights in previous.items() if expert in resident}
        previous = {expert: previous[expert] for expert in data if expert in previous}
        output = {}
        for expert in sorted(data, key=lambda e: (e not in ready and e not in previous, -counts[e], e)):
            if expert in previous:
                bits, packed = 4, previous[expert]
            elif expert in ready:
                bits, packed = ready[expert]
            else:
                bits = 2 if prefill else 4
                packed = self.copy(layer, expert, bits, False)
            output[expert] = self.expert(hidden.index_select(0, data[expert][0]), packed)
            if expert in resident and expert not in cache:
                cache[expert] = packed if bits == 4 else self.copy(layer, expert, 4, False)
        return combine(hidden, data, output) + shared(block, hidden)

    def copies(self):
        with self.mutex:
            return self.demand, self.speculative

    def finish(self):
        for layer, task in enumerate(self.futures):
            if task is not None:
                future, expired = task
                expired.set()
                if not future.cancel():
                    self.retired.append(future)
                self.futures[layer] = None
        try:
            self.reap_retired(drain=True)
        finally:
            self.torch.cuda.synchronize()

    def clear(self):
        self.finish()
        for layer, width in enumerate(self.widths):
            cache = self.cache[layer]
            self.arcs[layer] = self.vendor.ARC_Cache(width)
            for e in tuple(cache):
                if e >= width:
                    del cache[e]
            for e in range(width):
                if e not in cache:
                    cache[e] = self.copy(layer, e, 4, False)
        self.finish()

    def close(self):
        self.pool.shutdown(wait=True)
        self.finish()


def build_baseline(model, modules, method, attempt, guard, history):
    import torch

    if method == 'mixtral':
        backend = Mixtral(torch, modules, guard)
    elif method == 'dali':
        backend = Dali(torch, model, modules, history, guard)
    elif method == 'fate':
        backend = Fate(torch, model, modules, guard)
    else:
        raise ValueError(f'Unknown Qwen baseline {method}')
    return Standalone(model, modules, backend), None, None, backend.setup
