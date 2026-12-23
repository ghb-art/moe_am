"""Read-only safetensor view for the author's Qwen MoE-Infinity engine."""

from pathlib import Path
from struct import pack, unpack
from time import perf_counter_ns
import json
import re
from unittest.mock import patch

from paper80_v2.resident import _derive

from .common import atomic_json, read_json, sha_file
from .qwen36_spec import EXPERTS, HIDDEN, LAYERS, MODEL_PATH, TOP_K


UPSTREAM = 'a306c25df26f0669d3d3636cf1e417e48bf057c1'
REVIEW = Path('/dev/shm/moe_inf_a306c25_1127')
STORE = REVIEW/'store-source/moe-store-b39cffc69e92132b52831398af4f3dc76e2a5640'
PINNED_BUILD = Path('/opt/moe/data/execution/qwen36_wildchat_24g_v1/infinity-pinned-build-v3')
BINARY = PINNED_BUILD/'_store.cpython-312-x86_64-linux-gnu.so'
EXPERT = re.compile(r'model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)')
EXPERT_BYTES = 6_291_456
NATIVE_BUDGET = 2400 * EXPERT_BYTES
EVICTION_POLICY = 'lfu'


def provenance():
    from . import native_baselines_80, qwen36_infinity_pinned

    return (Path(__file__), Path(qwen36_infinity_pinned.__file__), BINARY, PINNED_BUILD/'build.json',
            PINNED_BUILD/'py_archer_prefetch.cpp', Path(native_baselines_80.__file__),
            REVIEW/'mmap-build-input/model_topology.cpp',
            REVIEW/'core/aio/archer_tensor_index.cpp', REVIEW/'moe_infinity/runtime/model_offload.py',
            STORE/'moe_store/wrappers/qwen3_5_moe.py')


def expert_index(checkpoint, dest):
    """Register views of original expert slices in the legacy binary store format."""
    source = read_json(checkpoint/'model.safetensors.index.json')['weight_map']
    expert_names = {name: filename for name, filename in source.items() if EXPERT.fullmatch(name)}
    if len(expert_names) != 2*LAYERS:
        raise ValueError('Qwen must have both expert tensors in every physical layer')
    dest.mkdir()
    offsets = {}
    shards = sorted(set(expert_names.values()))
    for file_id, filename in enumerate(shards):
        shard = (checkpoint/filename).resolve(strict=True)
        if not shard.is_relative_to(checkpoint.resolve()):
            raise ValueError('Expert store shard is outside the Qwen model')
        with shard.open('rb') as fp:
            size, = unpack('<Q', fp.read(8))
            if size > 1<<20:
                raise ValueError('Unexpected Qwen expert safetensors header size')
            header = json.loads(fp.read(size))
        (dest/f'archer_param_{file_id}').symlink_to(shard)
        for name, meta in header.items():
            if expert_names.get(name) != filename:
                continue
            layer, kind = EXPERT.fullmatch(name).groups()
            final = (1024, HIDDEN) if kind == 'gate_up_proj' else (HIDDEN, 512)
            a, b = meta['data_offsets']
            if (meta['dtype'] != 'BF16' or tuple(meta['shape']) != (EXPERTS, *final)
                    or 0 > a or b - a != EXPERTS * 2 * final[0] * final[1] or b+size+8 > shard.stat().st_size):
                raise ValueError(f'Unexpected Qwen expert file extent {name}')
            offsets[int(layer), kind] = file_id, size+8+a
    index = {}
    num = LAYERS*EXPERTS*3
    with (dest/'archer_index').open('wb') as output:
        output.write(pack('<I', num))
        for layer in range(LAYERS):
            for expert in range(EXPERTS):
                prefix = f'model.language_model.layers.{layer}.mlp.experts.{expert}'
                gate_file, gate_offset = offsets[layer, 'gate_up_proj']
                down_file, down_offset = offsets[layer, 'down_proj']
                width = 512*HIDDEN*2
                gate_offset += expert*2*width
                down_offset += expert*width
                for projection, file_id, offset, shape in (
                        ('gate_proj', gate_file, gate_offset, (512, HIDDEN)),
                        ('up_proj', gate_file, gate_offset+width, (512, HIDDEN)),
                        ('down_proj', down_file, down_offset, (HIDDEN, 512))):
                    number = len(index)
                    index[f'{prefix}.{projection}.weight'] = number
                    output.write(pack('<IIqQqqqBBbbbb', number, file_id, offset, width, 2, *shape,
                                      0, 0, 15, -1, 0, 0))
    if len(index) != num or (dest/'archer_index').stat().st_size != 4+54*num:
        raise ValueError('Failed to write the full original Qwen expert inventory')
    atomic_json(dest/'name_id_map.json', index)
    return dict(tensors=num, shards=len(shards), index_sha256=sha_file(dest/'archer_index'),
                zero_copy_checkpoint_ranges=True)


class InfinityEngine:
    def __init__(self, moe, torch, storage):
        from .native_baselines_80 import infinity_eam_prefetch

        self.moe, self.model, self.torch = moe, moe.model, torch
        self.storage = storage
        self.cache = self
        self.native = moe.engine.archer_engine
        self.tracer = moe.engine.expert_tracer
        self.prefetcher = moe.engine.expert_prefetcher
        self.prefetch_eam = infinity_eam_prefetch(type(self.prefetcher).prefetch_experts)
        self.history = self.tracer.trace_collection
        self.size = self.predictions = 0
        moe.engine.expert_tracer.trace_collection = self.history[:0]
        self.dispatch = moe.engine.expert_executor.dispatch_local
        moe.engine.expert_executor.dispatch_local = self._dispatch
        self.handles = [self.model.register_forward_pre_hook(self._start, prepend=True, with_kwargs=True)]
        for layer, block in enumerate(moe.engine.expert_layer_modules):
            self.handles.append(block.gate.register_forward_hook(self._observe(layer)))
        expected = {(layer, e) for layer in range(LAYERS) for e in range(EXPERTS)}
        if len(moe.engine.expert_layer_modules) != LAYERS or set(moe.engine.expert_tensor_map) != expected:
            raise ValueError('The author dispatcher did not register all 40 Qwen MoE layers')

    def _observe(self, layer):
        def observe(_module, _args, value):
            if self.step >= 0:
                self.routes[self.step].append(value[2][0].tolist())
        return observe

    def _start(self, _model, _args, _kwargs):
        self.guard()
        self.step += 1
        if self.step == 0:
            self.decode_start = perf_counter_ns(), self.copies()
        if self.step >= 0:
            self.routes.append([])

    def _dispatch(self, layer, hidden, mask, *args, **kwargs):
        seq, = self.moe.seq_id_list
        ids = mask.nonzero(as_tuple=True)[1].cpu().numpy()
        if self.size and self.step >= 0 and layer < LAYERS-1:
            matrix = self.moe.engine.expert_predictor.predict(seq, ids, layer)
            self.prefetch_eam(self.prefetcher, layer+1, matrix)
            self.predictions += 1
        else:
            self.tracer.update_entry(seq, ids, layer)
        return self.dispatch(layer, hidden, mask, *args, **kwargs)

    def copies(self):
        # Published native counter is total H2D; no demand/prefetch split.
        return self.native.get_expert_h2d_bytes_total()//EXPERT_BYTES, 0

    def begin(self, _row, _scorer, _history, guard):
        self.guard = guard
        self.step, self.decode_start, self.routes = -2, None, []
        self.copies_start = self.copies()
        self.predictions_start = self.predictions

    def end(self):
        seq, = self.moe.seq_id_list
        entry = self.tracer.trace.pop(seq)
        index = self.size if self.size < self.history.shape[0] else int(self.tracer.collection_access.argmin())
        self.size = min(self.size+1, self.history.shape[0])
        self.history[index].copy_(self.torch.from_numpy(entry.matrix))
        self.tracer.collection_access[index] = 1
        self.tracer.trace_collection = self.history[:self.size]
        self.tracer.capacity = self.size
        self.native.reset_cache()
        self.torch.cuda.synchronize()

    def close(self):
        try:
            for handle in reversed(self.handles):
                handle.remove()
            self.moe.engine.expert_executor.dispatch_local = self.dispatch
            self.torch.cuda.synchronize()
            self.native.clean_up_resources()
        finally:
            self.storage.cleanup()


def resident_text_loader(enter):
    # Qwen has an untied lm_head, and both dense weights are loaded by
    # _load_resident_shared_experts. An expert-only index omits both names.
    return _derive(enter, ((
        'if "lm_head.weight" not in self.name_id_map:',
        'if ("lm_head.weight" not in self.name_id_map\n'
        '                    and self.config.model_type != "qwen3_5_moe"):',
    ),))


def load(guard):
    import importlib.util
    import sys
    from tempfile import TemporaryDirectory
    import torch
    from transformers import AutoTokenizer
    from .cuda_driver_uuid import verify_current_cuda_uuid

    binary_sha = sha_file(BINARY)
    if binary_sha != read_json(PINNED_BUILD/'build.json')['binary_sha256']:
        raise ValueError('The author mmap extension does not match the Qwen host-allocation build')
    sys.path[:0] = [str(REVIEW), str(STORE), str(REVIEW/'stage')]
    from moe_infinity import MoE

    name = 'moe_infinity._store'
    loader = importlib.util.spec_from_file_location(name, BINARY)
    extension = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(extension)
    sys.modules[name] = extension
    from moe_infinity.runtime.model_offload import OffloadEngine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(22_000_000_000/total, 0)
    binding = verify_current_cuda_uuid(torch, guard.latest['uuid'])
    storage = TemporaryDirectory(prefix='moe-qwen-infinity-')
    try:
        path = Path(storage.name)/'offload'
        indexing = expert_index(MODEL_PATH, path)
        guard()
        with patch.object(OffloadEngine, '__enter__', resident_text_loader(OffloadEngine.__enter__)):
            moe = MoE(str(MODEL_PATH), dict(offload_path=str(path), device_memory_ratio=NATIVE_BUDGET/total,
                num_threads=4, use_native_engine=False, expert_eviction_policy=EVICTION_POLICY, prefetch=True,
                speculative_prefetch=False, overlap_prefetch_policy='off', trace_capacity=1000))
        moe.model.eval()
        if moe.engine.archer_engine.get_eviction_policy() != EVICTION_POLICY:
            raise ValueError('MoE-Infinity demand and prefetch must use the same native LFU cache')
        embedding = moe.model.get_input_embeddings().weight
        head = moe.model.get_output_embeddings().weight
        if (any(w.device.type != 'cuda' or not getattr(w, '_moe_infinity_resident', False) for w in (embedding, head))
                or embedding.data_ptr() == head.data_ptr()):
            raise ValueError('The Qwen text embedding and untied lm_head must be loaded from their resident weights')
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, trust_remote_code=False)
        engine = InfinityEngine(moe, torch, storage)
        setup = dict(engine='MoE-Infinity author Qwen3.5 adapter with EAM and prebuilt native mmap host loader',
                     upstream_commit=UPSTREAM, native_sha256=binary_sha, native_equivalence=False, placement='author',
                     expert_eviction_policy=EVICTION_POLICY,
                     native_expert_cache_limit_bytes=engine.native.get_expert_cache_limit(0),
                     native_expert_budget_bytes=NATIVE_BUDGET, device_binding=binding, index=indexing,
                     copies_include='native total physical expert H2D; split not exposed')
        return moe.model, tokenizer, setup, engine
    except BaseException:
        storage.cleanup()
        raise
