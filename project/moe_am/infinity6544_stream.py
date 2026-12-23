"""Generate the fixed WildChat stream in the native MoE-Infinity runtime."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, load_requests, read_json, sha_file
from .official_infinity_worker import INPUT_SHA, PAPER, PAYLOAD, SLOTS, RotaryInputAlignment

BUDGET = SLOTS * PAYLOAD


def forbid_builtin_prefetch(*args, **kwargs):
    raise RuntimeError('Unexpected MoE-Infinity built-in speculative prefetch')


def ns_ms(ns):
    return ns / 1e6


def modes(phase):
    return (2, 9) if phase == 'smoke' else (80, 65)


def one_request(moe, tokenizer, native, row, maximum, predictor, pool, guard, lease, smoke):
    import torch

    from .collector import generation_config
    from .history_live_b import PureDecodeObserver
    from .infinity6544_capture import Capture
    from .infinity6544_transport import Transport
    from .local_cross_layer_request import _stop_reason

    engine, model = moe.engine, moe.model
    handle, executor = engine.archer_engine, engine.expert_executor
    before = dict(handle.get_expert_policy_stats())
    if handle.get_inflight_prefetch_bytes() or handle.drain_prefetch_samples():
        raise RuntimeError('Prior request left active prefetch work')
    handle.reset_expert_transfer_stats()

    class Observer(PureDecodeObserver):
        prefill_all_bytes = None
        prefill_routed_bytes = None

        def pre(self, module, args, kwargs):
            super().pre(module, args, kwargs)
            if self.calls == 2:
                self.prefill_all_bytes = int(handle.get_expert_h2d_bytes_total())
                self.prefill_routed_bytes = int(native.routed_h2d_bytes_total())

    observer = Observer(model, lease)
    start = perf_counter_ns()
    rotary = RotaryInputAlignment()
    native_trace = []
    physical = {int(block.mlp.layer_id): i for i, block in enumerate(model.model.layers)
                if hasattr(block.mlp, 'expert_executor') and hasattr(block.mlp, 'layer_id')}
    if set(physical.values()) != set(range(1, 27)):
        raise ValueError('Native routed layer geometry differs')

    intercept = None
    transport = None
    dispatch, wait = executor.dispatch_local, executor.wait_dispatch_local

    def dispatch_local(layer_id, hidden, mask, *args, **kwargs):
        if observer.phase == 'decode':
            if smoke:
                native_trace.append((physical[int(layer_id)], mask.reshape(-1, 64)[0].clone()))
            if transport is not None:
                native.set_6544_demand_active(True)
        return dispatch(layer_id, hidden, mask, *args, **kwargs)

    def wait_dispatch_local(*args, **kwargs):
        try:
            return wait(*args, **kwargs)
        finally:
            if observer.phase == 'decode':
                native.set_6544_demand_active(False)

    outcomes = {}
    with ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        stack.enter_context(observer)
        stack.callback(model.model.rotary_emb.register_forward_pre_hook(rotary, with_kwargs=True).remove)
        if predictor is not None:
            transport = Transport(model, executor, engine.expert_prefetcher, handle, native, engine.name_id_map)
            intercept = Capture(model, observer, pool, predictor, row, transport, guard, smoke)
            intercept.install(stack)
            stack.enter_context(patch.object(executor, 'wait_dispatch_local', wait_dispatch_local))
        if predictor is not None or smoke:
            stack.enter_context(patch.object(executor, 'dispatch_local', dispatch_local))
        tokens = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
        if tokens != row['input_ids']:
            raise ValueError('Tokenizer output differs from the frozen WildChat input')
        input_ids = torch.tensor([tokens], dtype=torch.int64, device='cuda:0')
        if intercept is not None:
            intercept.start()
        good = False
        try:
            output = moe.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                                  generation_config=generation_config(model, maximum))
            seq = output.sequences if hasattr(output, 'sequences') else output
            generated = seq[0, len(tokens):].detach().cpu().tolist()
            torch.cuda.current_stream().synchronize()
            model_done = perf_counter_ns()
            tokenizer.decode(generated, skip_special_tokens=True)
            text_ready = perf_counter_ns()
            steps = len(generated) - 1
            if not 0 <= steps < maximum or observer.calls != len(generated):
                raise ValueError('Unobserved native decode or invalid generation length')
            good = True
        finally:
            if intercept is not None:
                native.set_6544_demand_active(False)
                intercept.finish(observer.calls - 1, verify=good)
                outcomes = transport.finish(guard)
            # Request completion includes native copy drain and the remaining
            # device work. This also orders hook/arena reuse across requests.
            torch.cuda.synchronize()
            complete = perf_counter_ns()

    after = dict(handle.get_expert_policy_stats())
    total_bytes = int(handle.get_expert_h2d_bytes_total())
    routed_bytes = int(native.routed_h2d_bytes_total())
    prefill_all = total_bytes if observer.prefill_all_bytes is None else observer.prefill_all_bytes
    prefill_routed = routed_bytes if observer.prefill_routed_bytes is None else observer.prefill_routed_bytes
    prefetch = outcomes.get('copy_bytes', 0)
    native_routed_decode = routed_bytes - prefill_routed
    demand_decode = native_routed_decode - prefetch
    if (not after['eviction_policy_active'] or after['capacity_bytes'] != BUDGET
            or after['resident_bytes'] > BUDGET or after['pending_tickets'] or after['active_leases']
            or any(value < 0 or value % PAYLOAD for value in (prefill_routed, demand_decode, prefetch))
            or not 0 <= prefill_routed <= prefill_all <= total_bytes or routed_bytes > total_bytes
            or outcomes.get('offered', 0) != sum(outcomes.get(k, 0) for k in
                ('late', 'admitted', 'budget_rejected', 'already_resident'))):
        raise ValueError('Native residency, route lookahead or physical H2D counter mismatch')
    decode = ns_ms(model_done - observer.decode_start_ns) if steps else None
    result = dict(id=row['id'], category=row['category'], decode_steps=steps,
                  generated_ids=generated, generated_sha256=digest(generated),
                  stop_reason=_stop_reason(generated, model.generation_config.eos_token_id, maximum),
                  prefill_ms=ns_ms((observer.decode_start_ns or model_done) - observer.prefill_start_ns),
                  decode_ms=decode, decode_ms_per_token=decode / steps if steps else None,
                  text_ready_ms=ns_ms(text_ready-start), request_ms=ns_ms(complete-start),
                  tail_ms=ns_ms(complete-text_ready), router_hits=after.get('policy_routed_hits', 0) - before.get('policy_routed_hits', 0),
                  router_misses=after.get('policy_routed_misses', 0) - before.get('policy_routed_misses', 0),
                  before_resident_bytes=before['resident_bytes'], after_resident_bytes=after['resident_bytes'],
                  prefill_routed_copies=prefill_routed // PAYLOAD,
                  decode_demand_copies=demand_decode // PAYLOAD,
                  decode_prefetch_copies=prefetch // PAYLOAD, total_h2d_bytes=total_bytes,
                  routed_h2d_bytes=routed_bytes, decode_h2d_bytes=total_bytes - prefill_all,
                  nonrouted_h2d_bytes=total_bytes - routed_bytes,
                  rotary_position_device_copies=rotary.copies, prefetch=outcomes,
                  gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                  gpu_peak_reserved=torch.cuda.max_memory_reserved())
    if intercept is not None:
        times = intercept.request.anchor_core_ns
        result.update(anchor_queries=len(times), anchor_cpu_core_mean_us=fmean(times)/1e3 if times else None,
                      input_d2h_bytes=intercept.d2h_bytes,
                      input_publish_ms=ns_ms(intercept.publish_ns),
                      queue_and_d2h_ms=ns_ms(intercept.queue_ns),
                      history_commit_ms=ns_ms(intercept.request.commit_ns))
    if smoke:
        if len(native_trace) != 26 * steps or [layer for layer, _ in native_trace] != list(range(1,27)) * steps:
            raise ValueError('Incomplete true expert masks in validation')
        actual = torch.stack([mask for _, mask in native_trace]).cpu() if native_trace else None
        native_ids = [mask.nonzero(as_tuple=True)[0].tolist() for mask in actual] if len(native_trace) else []
        if any(len(ids) != 6 for ids in native_ids):
            raise ValueError('Unexpected native routing cardinality')
        result['native_ids'] = native_ids
        if intercept is not None:
            result['bf16_residual_checks'] = intercept.request.residual_checks
            result['forecasts'] = intercept.request.forecasts
    return result


def run(args):
    # Seat the same numerical settings as the prior official engine. Both arms
    # use the identical native extension and private v2 store.
    import gc
    import torch
    from transformers import AutoTokenizer
    from moe_infinity import MoE, _store
    from .infinity6544 import budget
    from .infinity6544_capture import Buffers
    from .infinity6544_predictor import load_predictor
    from .paper1600_run_control import MODEL_PATH

    guard = lambda: check_lease(args.lease)
    guard()
    cfg = read_json(args.config)
    inputs = PAPER / 'inputs/repeat80.jsonl'
    if sha_file(inputs) != INPUT_SHA or torch.__version__ != '2.11.0+cu130':
        raise ValueError('Model environment or WildChat80 identity changed')
    prompts = load_requests(inputs)
    if len(prompts) != 80 or [row['id'] for row in prompts] != cfg['full_ids']:
        raise ValueError('Expected the same ordered WildChat requests')
    artifact = Path(_store.__file__)
    if cfg['native_sha256'] != sha_file(artifact):
        raise ValueError('Incorrect MoE-Infinity extension')
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(22_000_000_000 / total, 0)
    model_path = Path('/work/model-overlay')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    settings = dict(offload_path='/dev/shm/official-store', device_memory_ratio=22_000_000_000 / total,
                    adaptive_hbm_budget_bytes=BUDGET, prefetch=False, num_threads=4,
                    use_native_engine=False, expert_eviction_policy='lru',
                    speculative_prefetch=False, speculative_prefetch_overlap=False,
                    overlap_prefetch_policy='off', phase_specific_expert_policy=False)
    limit, maximum = modes(args.phase)
    with ExitStack() as stack:
        predictor = pool = None
        start = perf_counter_ns()
        if args.arm == 'prefetch6544':
            pool = Buffers(torch, args.phase == 'smoke')
            predictor = stack.enter_context(load_predictor(cfg['predictor'], Path(MODEL_PATH), guard, budget, prompts))
            gc.collect()
        history_ms = ns_ms(perf_counter_ns()-start)
        guard()
        start = perf_counter_ns()
        moe = MoE(str(model_path), settings)
        moe.model.eval()
        handle = moe.engine.archer_engine
        if (moe.engine.expert_executor.prefetcher is not None or moe.engine_config.speculative_prefetch
                or not handle.set_adaptive_hbm_budget_bytes(BUDGET)):
            raise ValueError('Native engine eviction or prefetch settings differ')
        init = dict(handle.get_expert_policy_stats())
        if not init['eviction_policy_active'] or init['resident_count'] or init['resident_bytes']:
            raise ValueError('Each method stream must start with an empty native cache')
        model_ms = ns_ms(perf_counter_ns()-start)
        for name in ('prefetch_experts', 'prefetch_experts_list', 'prefetch_expert_variants'):
            if hasattr(moe.engine.expert_prefetcher, name):
                stack.enter_context(patch.object(moe.engine.expert_prefetcher, name, forbid_builtin_prefetch))
        args.output.mkdir(parents=True)
        atomic_json(args.output/'setup.json', dict(model_setup_ms=model_ms, history_setup_ms=history_ms,
                    attention_implementation=moe.model.config._attn_implementation, engine_settings=settings,
                    initial_residency=init, pinned_prediction_bytes=0 if pool is None else pool.values.nbytes))
        for index, row in enumerate(prompts[:limit]):
            guard()
            result = one_request(moe, tokenizer, _store, row, maximum, predictor, pool,
                                 guard, args.lease, args.phase == 'smoke')
            atomic_json(args.output/f'{index:03d}.json', dict(result, index=index, arm=args.arm,
                        phase=args.phase, binding=digest(cfg)))
            print(f'{args.phase} {args.arm} {index+1}/{limit}', flush=True)
    atomic_json(args.output/'complete.json', dict(passed=True, rows=limit, binding=digest(cfg)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--arm', choices=('lru', 'prefetch6544'), required=True)
    for name in ('config', 'output', 'lease'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
