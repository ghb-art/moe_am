"""Time the author MoE-Infinity engine on the fixed DeepSeek workload."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import json

from .common import atomic_json, check_lease, read_json, sha_file


def inputs(config):
    path = Path(config['input_path'])
    if sha_file(path) != config['input_sha256']:
        raise ValueError('Frozen input file changed')
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != 1600 or len({row['id'] for row in rows}) != 1600
            or sorted(Counter(row['category'] for row in rows).values()) != [200] * 8):
        raise ValueError('Expected the fixed eight-category, 1600-request stream')
    for row in rows:
        ids = row['input_ids']
        if not 0 < len(ids) <= 512 or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f'Invalid frozen input for {row["id"]}')
    return rows


class ExpertActivationHistory:
    """Reconnect the released EAM predictor to the DeepSeek v2 dispatcher."""

    def __init__(self, moe):
        self.moe = moe
        self.engine = moe.engine
        self.tracer = self.engine.expert_tracer
        self.collection = self.tracer.trace_collection
        self.size = 0
        self.predictions = 0
        self.dispatch = self.engine.expert_executor.dispatch_local
        self.physical = {block.mlp.layer_id: index for index, block in enumerate(moe.model.model.layers)
                         if hasattr(block.mlp, 'expert_executor') and hasattr(block.mlp, 'layer_id')}
        if sorted(self.physical.values()) != list(range(1, 27)):
            raise ValueError('Unexpected DeepSeek expert layer geometry')
        if set(self.engine.expert_tensor_map) != {(l, e) for l in range(1, 27) for e in range(64)}:
            raise ValueError('The prefetch map does not address physical DeepSeek layers')

    def dispatch_with_eam(self, layer, hidden, router_mask, *args, **kwargs):
        seq, = self.moe.seq_id_list
        physical = self.physical[layer]
        per_expert = router_mask.nonzero(as_tuple=True)[1].cpu().numpy()
        if self.size and physical < self.tracer.num_layers - 1:
            matrix = self.engine.expert_predictor.predict(seq, per_expert, physical)
            self.engine.expert_prefetcher.prefetch_experts(physical + 1, matrix)
            self.predictions += 1
        else:
            self.tracer.update_entry(seq, per_expert, physical)
        return self.dispatch(layer, hidden, router_mask, *args, **kwargs)

    def finish(self):
        import torch

        seq, = self.moe.seq_id_list
        entry = self.tracer.trace.pop(seq)
        capacity = self.collection.shape[0]
        if self.size < capacity:
            index = self.size
            self.size += 1
        else:
            # The released finish_entry uses least-accessed replacement.
            index = int(self.tracer.collection_access.argmin())
        self.collection[index].copy_(torch.from_numpy(entry.matrix))
        self.tracer.collection_access[index] = 1
        # Omit unpopulated CUDA rows from the author matcher's denominator.
        self.tracer.trace_collection = self.collection[:self.size]
        self.tracer.capacity = self.size


def align_rotary(_module, args, kwargs):
    """Portability glue for Transformers position IDs entering the vendor model."""
    hidden = args[0] if args else kwargs['x']
    positions = args[1] if len(args) >= 2 else kwargs.get('position_ids')
    if positions is None or positions.device == hidden.device:
        return None
    if len(args) >= 2:
        return (args[0], positions.to(hidden.device), *args[2:]), kwargs
    return args, dict(kwargs, position_ids=positions.to(hidden.device))


def measure(moe, history, row, maximum):
    import torch

    ids = torch.tensor([row['input_ids']], dtype=torch.int64, device='cuda:0')
    mask = torch.ones_like(ids)
    cfg = moe.model.generation_config
    eos = cfg.eos_token_id
    eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
    pad = cfg.pad_token_id if cfg.pad_token_id is not None else eos_ids[0]
    first_decode = None
    calls = 0

    def stamp(_model, _args):
        nonlocal first_decode, calls
        if calls == 1:
            first_decode = perf_counter_ns()
        calls += 1

    hook = moe.model.register_forward_pre_hook(stamp)
    before_predictions = history.predictions
    try:
        started = perf_counter_ns()
        with torch.no_grad():
            output = moe.generate(ids, attention_mask=mask, max_new_tokens=maximum,
                                  do_sample=False, use_cache=True, return_dict_in_generate=False,
                                  pad_token_id=pad)
        torch.cuda.synchronize()
        done = perf_counter_ns()
    finally:
        hook.remove()
    generated = output[0, ids.shape[1]:].cpu().tolist()
    steps = len(generated) - 1
    if not 1 <= len(generated) <= maximum or calls != len(generated) or bool(steps) != bool(first_decode):
        raise RuntimeError('Native generation and the measured forward count disagree')
    stop = 'eos' if generated[-1] in eos_ids else 'max_new_tokens'
    if stop != 'eos' and len(generated) != maximum:
        stop = 'other'
    publish_start = perf_counter_ns()
    history.finish()
    return dict(id=row['id'], request_id=row['id'], category=row['category'],
                generated_ids=generated, stop_reason=stop, decode_steps=steps,
                decode_ms=(done - first_decode) / 1e6 if steps else None,
                prefill_ms=((first_decode or done) - started) / 1e6,
                request_ms=(done - started) / 1e6,
                history_publish_ms=(perf_counter_ns() - publish_start) / 1e6,
                native_eam_calls=history.predictions - before_predictions,
                completed_eam_entries=history.size)


def run(args):
    import torch
    from moe_infinity import MoE, _store

    config = read_json(args.config)
    if sha_file(Path(_store.__file__)) != config['infinity_store_sha256']:
        raise ValueError('The author engine extension differs from the frozen build')
    rows = inputs(config)
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    ratio = config['allocator_bytes'] / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(ratio, 0)
    # Keep the original global eviction. The DeepSeek v2 public wrapper uses
    # its own HF generation loop and native C++ dispatch.
    options = dict(offload_path=str(args.offload), device_memory_ratio=ratio, num_threads=4,
                   use_native_engine=False, expert_eviction_policy='legacy',
                   prefetch=True, speculative_prefetch=False,
                   overlap_prefetch_policy='off', trace_capacity=1000)
    started = perf_counter_ns()
    moe = MoE(str(args.model), options)
    moe.model.eval()
    history = ExpertActivationHistory(moe)
    setup_ms = (perf_counter_ns() - started) / 1e6
    args.output.mkdir(parents=True, exist_ok=True)
    selected = rows[:2] if args.smoke else rows
    rotary = moe.model.model.rotary_emb.register_forward_pre_hook(align_rotary, with_kwargs=True)
    try:
        with patch.object(moe.engine.expert_executor, 'dispatch_local', history.dispatch_with_eam):
            for index, row in enumerate(selected):
                check_lease(args.lease)
                item = measure(moe, history, row, 9 if args.smoke else 65)
                item['input_ids_sha256'] = row['input_ids_sha256']
                atomic_json(args.output / f'{index:04d}.json', item)
                if (index + 1) % 20 == 0:
                    print(f'MoE-Infinity {index + 1}/{len(selected)}', flush=True)
        if history.predictions == 0 or not args.smoke and history.size != 1000:
            raise ValueError('The native EAM lookup was not exercised')
    finally:
        rotary.remove()
    torch.cuda.synchronize()
    atomic_json(args.output / 'complete.json',
                dict(passed=True, requests=len(selected), setup_ms=setup_ms,
                     native_eam_calls=history.predictions, settings=options,
                     allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                     reserved_peak_bytes=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('config', 'output', 'lease', 'model', 'offload'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
