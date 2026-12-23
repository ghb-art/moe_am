"""One cold WildChat request in the upstream MoE-Infinity GPU offload engine."""
import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from .cache_followup_live import fingerprint, require
from .common import atomic_json, check_lease, sha_file
from .paper1600_reference import request_folder
from .paper_wildchat_events import unpack

REVISION = 'a306c25df26f0669d3d3636cf1e417e48bf057c1'
PAYLOAD = 17_301_504
SLOTS = 895
INPUT_SHA = 'e664d135fc67b1e224b52130e5fac974c7153e77c88af32fb69681948ac098e1'
RESULTS = Path('/opt/moe/data/results')
OLD = RESULTS/'deepseek_wildchat_paired67_v1'
PAPER = RESULTS/'deepseek_paper_wildchat1600_v1'


def reference(args):
    require(sha_file(args.inputs) == INPUT_SHA, 'WildChat80 input stream changed')
    rows = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    row = rows[args.index]
    with args.reference.open(newline='') as f:
        prior = next(r for r in csv.DictReader(f) if r['method'] == 'lru' and r['id'] == row['id'])
    request = request_folder(args.truth, row['id'], args.index, len(rows))
    meta = json.loads((request/'metadata.json').read_bytes())
    require(meta['id'] == row['id'] and meta['input_ids'] == row['input_ids']
            and fingerprint(meta['generated_token_ids']) == prior['generated_sha256']
            and meta['stop_reason'] == prior['stop_reason'], 'Generation reference mismatch')
    return row, request, meta


def audit_native_routes(folder, meta, observed, steps, shared_prefix):
    trace = folder/'local.pwc'
    require(sha_file(trace) == meta['local_pwc_sha256'], 'Native route reference changed')
    rid, _, events = unpack(trace.read_bytes())
    require(rid == meta['id'], 'Wrong native routing reference')
    require(len(observed) == 26*steps and len(events) == 26*meta['decode_steps'],
            'Incomplete native route capture')
    first_difference = None
    mismatches = 0
    actual_sets = []
    compared = 0
    for n, (layer, mask) in enumerate(observed):
        step = n // 26
        require(layer == n % 26 + 1, 'Physical layer numbering differs')
        actual = mask.nonzero(as_tuple=True)[0].cpu().tolist()
        actual_sets.append(actual)
        if step >= min(shared_prefix, meta['decode_steps']):
            continue
        ref = events[n]
        require((ref['decode_step'], ref['target_layer']) == (step, layer), 'Route reference order differs')
        compared += 1
        wanted = sorted(ref['native_selected_experts'])
        if actual != wanted:
            mismatches += 1
            if first_difference is None:
                first_difference = dict(step=ref['decode_step'], layer=layer,
                                        observed=actual, reference=wanted)
    return dict(equal_input_prefix_compared=compared, mismatches=mismatches,
                first_difference=first_difference, observed_expert_sets=actual_sets)


class RotaryInputAlignment:
    """Keep the public HF position-ID tensor on the same device as the real hidden input."""
    def __init__(self):
        self.copies = 0
        self.bytes = 0

    def __call__(self, _module, args, kwargs):
        hidden = args[0] if args else kwargs['x']
        positions = kwargs.get('position_ids') if len(args) < 2 else args[1]
        if positions is None or positions.device == hidden.device:
            return None
        moved = positions.to(device=hidden.device)
        self.copies += 1
        self.bytes += positions.numel() * positions.element_size()
        if len(args) >= 2:
            return (args[0], moved, *args[2:]), kwargs
        return args, dict(kwargs, position_ids=moved)


def run(args):
    check_lease(args.lease)
    row, folder, meta = reference(args)
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    from transformers import AutoTokenizer
    from moe_infinity import MoE
    from .collector import generation_config
    from .history_live_b import PureDecodeObserver
    from .local_cross_layer_request import _stop_reason

    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    total_gpu = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(22_000_000_000 / total_gpu, 0)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    settings = dict(offload_path=str(args.offload), device_memory_ratio=22_000_000_000/total_gpu,
                    adaptive_hbm_budget_bytes=SLOTS*PAYLOAD, prefetch=False, num_threads=4,
                    use_native_engine=False, expert_eviction_policy='lru',
                    speculative_prefetch=False, speculative_prefetch_overlap=False,
                    overlap_prefetch_policy='off', phase_specific_expert_policy=False)
    prepare_start = perf_counter_ns()
    moe = MoE(str(args.model), settings)
    model, engine = moe.model, moe.engine
    model.eval()
    handle = engine.archer_engine
    executor = engine.expert_executor
    require(executor.prefetcher is None and not moe.engine_config.speculative_prefetch,
            'Official dispatcher has a speculative prefetcher attached')
    require(handle.set_adaptive_hbm_budget_bytes(SLOTS*PAYLOAD), 'Setting native capacity failed')
    before = dict(handle.get_expert_policy_stats())
    require(before['eviction_policy_active'] and before['capacity_bytes'] == SLOTS*PAYLOAD
            and before['resident_count'] == before['resident_bytes'] == 0,
            'Expected cold native LRU with exact capacity')
    handle.reset_expert_transfer_stats()
    prepare_ms = (perf_counter_ns()-prepare_start)/1e6
    check_lease(args.lease)

    maximum = 9 if args.smoke else 65
    observer = PureDecodeObserver(model, args.lease)
    rotary_input = RotaryInputAlignment()
    capture = []
    dispatch = executor.dispatch_local
    # Use the dispatcher identifiers wired on the live model, which can be
    # numbered relative to the sparse stack or to the physical block stack.
    physical = {int(block.mlp.layer_id): index for index, block in enumerate(model.model.layers)
                if hasattr(block.mlp, 'expert_executor') and hasattr(block.mlp, 'layer_id')}
    require(len(physical) == 26 and set(physical.values()) == set(range(1, 27)),
            'Cannot identify the 26 live MoE blocks')

    def audited(layer_id, hidden, router_mask, *rest, **kw):
        if observer.phase == 'decode':
            capture.append((physical[int(layer_id)], router_mask.reshape(-1, 64)[0].clone()))
        return dispatch(layer_id, hidden, router_mask, *rest, **kw)

    def disallow_speculation(*unused, **unused_kw):
        raise RuntimeError('The native run attempted speculative expert prefetch')

    # Bound only on speculative paths. Demand dispatch and all real copies remain upstream.
    from contextlib import ExitStack
    with ExitStack() as stack:
        rotary_hook = model.model.rotary_emb.register_forward_pre_hook(rotary_input, with_kwargs=True)
        stack.callback(rotary_hook.remove)
        prefetcher = engine.expert_prefetcher
        for name in ('prefetch_experts', 'prefetch_experts_list', 'prefetch_expert_variants'):
            if hasattr(prefetcher, name):
                stack.enter_context(patch.object(prefetcher, name, disallow_speculation))
        stack.enter_context(patch.object(executor, 'dispatch_local', audited) if args.smoke else nullcontext())
        # The native dispatcher writes the output on its own worker threads.
        # They do not inherit Python's thread-local inference mode.
        stack.enter_context(torch.no_grad())
        stack.enter_context(observer)
        start = perf_counter_ns()
        actual_input = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
        require(actual_input == row['input_ids'], 'Tokenizer output changed')
        ids = torch.tensor([actual_input], dtype=torch.int64, device='cuda:0')
        result = moe.generate(ids, attention_mask=torch.ones_like(ids),
                              generation_config=generation_config(model, maximum))
        seq = result.sequences if hasattr(result, 'sequences') else result
        generated = seq[0, len(actual_input):].detach().cpu().tolist()
        torch.cuda.synchronize()
        model_done = perf_counter_ns()
        tokenizer.decode(generated, skip_special_tokens=True)
        text_ready = perf_counter_ns()

    after = dict(handle.get_expert_policy_stats())
    samples = handle.drain_prefetch_samples()
    inflight = handle.get_inflight_prefetch_bytes()
    require(after['eviction_policy_slots'] == SLOTS and after['capacity_bytes'] == SLOTS*PAYLOAD
            and after['resident_count'] <= SLOTS and after.get('policy_routed_misses', 0) > 0,
            'Native global-LRU capacity and demand dispatch were not observed')
    require(not samples and not inflight, 'Unexpected native prefetch activity')
    steps = len(generated)-1
    stop = _stop_reason(generated, model.generation_config.eos_token_id, maximum)
    expected = meta['generated_token_ids'][:maximum]
    shared_prefix = next((n for n, (ours, ref) in enumerate(zip(generated, expected)) if ours != ref),
                         min(len(generated), len(expected)))
    record = dict(index=args.index, id=row['id'], method='upstream_global_demand_lru',
                  upstream_commit=REVISION, model_path=str(args.model), settings=settings,
                  generated_ids=generated, expected_generated_ids=expected, common_generated_prefix=shared_prefix,
                  stop_reason=stop, decode_steps=steps, setup_ms=prepare_ms,
                  request_ms=(text_ready-start)/1e6, text_ready_ns=text_ready,
                  decode_ms=(model_done-observer.decode_start_ns)/1e6 if steps else None,
                  prefill_ms=((observer.decode_start_ns or model_done)-observer.prefill_start_ns)/1e6,
                  gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                  gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                  initial_stats=before, final_stats=after,
                  actual_gpu_h2d_expert_bytes=handle.get_expert_h2d_bytes_total(),
                  dispatcher_to_physical_layer=physical,
                  rotary_position_device_copies=rotary_input.copies,
                  rotary_position_device_copy_bytes=rotary_input.bytes,
                  seed=17, router_math='fp32_linear_softmax_topk', real_expert_bank='bf16',
                  attention_implementation=getattr(model.config, '_attn_implementation', None),
                  sampled_prefetch_events=len(samples), inflight_prefetch_bytes=inflight)
    try:
        if args.smoke:
            record['native_audit'] = audit_native_routes(folder, meta, capture, steps, shared_prefix)
        require(0 < len(generated) <= maximum and observer.calls == len(generated),
                'Incomplete generated sequence or decode-step observation')
        record.update(generated_matches_reference=generated == expected,
                      stop_matches_reference=None if args.smoke else stop == meta['stop_reason'],
                      independent_engine=args.standalone)
        if not args.standalone:
            require(generated == expected and (args.smoke or stop == meta['stop_reason']),
                    'Native generation changed')
            require(not args.smoke or record['native_audit']['mismatches'] == 0, 'Native expert sets changed')
    except Exception as exc:
        atomic_json(args.output, dict(record, passed=False, reason=str(exc)))
        raise
    atomic_json(args.output, dict(record, passed=True, audited_native_events=len(capture)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--offload', required=True, type=Path)
    p.add_argument('--inputs', type=Path, default=PAPER/'inputs/repeat80.jsonl')
    p.add_argument('--reference', type=Path, default=OLD/'run/timing.csv')
    p.add_argument('--truth', type=Path, default=PAPER/'accuracy/repeat80')
    p.add_argument('--index', required=True, type=int, choices=range(80))
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--lease', required=True, type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--standalone', action='store_true',
                   help='Keep differences from the project native model for this whole-engine measurement')
    run(p.parse_args())


if __name__ == '__main__':
    main()
