"""Validate the author Mixtral Offloading demand cache on native DeepSeek BF16."""

from argparse import ArgumentParser
from pathlib import Path
import shlex

from paper80_v2.resident import _derive

from . import native_author_recheck_80 as reference
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .paper1600_run_control import MODEL_PATH, MODEL_REVISION, require_controller_limits
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.mixtral_offloading_smoke'
UNIT = 'moe-mixtral-offloading-demand-smoke-v1'
BASE = Path('/opt/moe/project/data/mixtral_offloading_demand_smoke_v1')
ROOT, EXECUTION = BASE / 'results', BASE / 'execution'
STAGE = 'mixtral-offloading-demand-smoke'
SLOTS_PER_LAYER = 10
MAX_NEW_TOKENS = 9
ALLOCATOR_BYTES = 11_000_000_000
DEVICE_BYTES = 13_000_000_000
budget = rebind(reference.budget, BASE=BASE)
launch = rebind(reference.launch, UNIT=UNIT, ENTRY=ENTRY)
publish = rebind(reference.publish_outer, ROOT=ROOT)


def configuration():
    cohort = reference.workload_config()
    rows = reference.previous.load_cohort(cohort)
    longest = max(rows, key=lambda row: len(row['input_ids']))
    first = next(row for row in rows if row['id'] != longest['id'])
    module = Path(__file__).resolve().parent
    vendor = module.parent / 'vendor/mixtral_offloading'
    paths = (Path(__file__).resolve(), module / 'native_mixtral_offloading.py',
             module / 'native_author_workload.py', vendor / 'expert_cache.py', vendor / 'LICENSE',
             MODEL_PATH / 'model.safetensors.index.json')
    return dict(cohort, selected_ids=[first['id'], longest['id']], model_revision=MODEL_REVISION,
                max_new_tokens=MAX_NEW_TOKENS, slots_per_layer=SLOTS_PER_LAYER, attention='eager',
                allocator_bytes=ALLOCATOR_BYTES, device_bytes=DEVICE_BYTES,
                sources={str(path.relative_to('/')): sha_file(path) for path in paths})


def exchange_probe(torch):
    from .native_mixtral_offloading import BUFFER_COUNT, DemandCache, PackedExpert

    cache = DemandCache(lambda: PackedExpert(2, 1, 'cuda:0'), main_size=4, offload_size=0,
                        buffer_size=BUFFER_COUNT)
    staging = PackedExpert(2, 1, 'cpu')
    for layer in (1, 2):
        cache.add_host_slots(6)
        for expert in range(8):
            staging.gate_up.fill_(16 * layer + expert)
            staging.down.fill_(-16 * layer - expert)
            cache.add_expert_storage((layer, expert), staging.storage, eviction_group=layer, offload=expert < 6)

    def visit(ids, expected_order):
        observed = [(key, expert.gate_up.clone(), expert.down.clone())
                    for key, expert in cache.load_experts(*((1, index) for index in ids), unordered=True)]
        torch.cuda.synchronize()
        if [key[1] for key, _, _ in observed] != expected_order:
            raise ValueError('The author iterator did not execute cache hits before demand misses')
        for (_, expert), gate_up, down in observed:
            if not (torch.all(gate_up == 16 + expert) and torch.all(down == -16 - expert)):
                raise ValueError('An exchange buffer was reused before its expert executed')

    visit([6], [6])
    visit([0, 6], [6, 0])
    evicted = cache.registered_experts[1, 7]
    if not evicted.offloaded:
        raise ValueError('The least recently used expert was not evicted')
    evicted_weight = torch.empty(0, dtype=torch.bfloat16).set_(
        cache.offloaded_storages[evicted.index], 0, (6,), (1,))
    if evicted_weight.tolist() != [23] * 4 + [-23] * 2:
        raise ValueError('The evicted GPU expert was not written back to pinned CPU storage')
    visit(list(range(8)), [0, 6, 1, 2, 3, 4, 5, 7])
    if list(cache.group_infos[2].main_infos) != [(2, 6), (2, 7)] or cache.swaps != 7:
        raise ValueError('The swaps escaped the layer LRU or the demand set')
    return dict(swaps=cache.swaps, d2h_payload_verified=True, hit_first_verified=True,
                full_prefill_window_verified=True, separate_layer_lru_verified=True)


def verify_request(row, expected, events, routes, maximum):
    steps = row['decode_steps']
    tokens = expected['generated_token_ids']
    expected_stop = expected['stop_reason'] if len(tokens) <= maximum else 'max_new_tokens'
    native = [(event['target_layer'], event['native_selected_experts']) for event in events[:steps * 26]]
    if row['generated_ids'] != tokens[:maximum] or row['stop_reason'] != expected_stop or routes != native:
        raise ValueError(f'The independent demand engine changed generation or true Gate IDs for {row["id"]}')
    return dict(native_gate_checks=len(native), native_generation_verified=True)


def worker(job_path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch

    from . import cache_transfer_probe as memory, native_author_workload as workload
    from .cache_ablation_gpu import _apply_precision
    from .cache_followup_live import original_inputs
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .native_mixtral_offloading import DeepSeekMixtralOffloading
    from .paper1600_system_worker import _reference_for

    job, cfg = read_json(job_path), read_json(ROOT / 'config.json')
    if digest(cfg) != job['binding'] or torch.__version__ != '2.11.0+cu130':
        raise ValueError('The admitted workload or model runtime changed')
    checked_outputs(Path('/'), cfg['sources'])
    rows = reference.previous.load_cohort(cfg)
    chosen = [next(row for row in rows if row['id'] == rid) for rid in cfg['selected_ids']]
    lease = job['lease_path']
    check_lease(lease)
    model_job, (_, expected, refroot, _) = original_inputs('demand', 'mixtral_demand_smoke', lease)
    if model_job['rows_sha256'] != cfg['input_sha256']:
        raise ValueError('The native reference uses a different dataset')
    folder = ROOT / 'attempts' / job['attempt_nonce']
    folder.mkdir(parents=True)
    sampler = SampledMemoryGuard(memory.nvml_snapshot, memory.enforce_device_limit, lease,
                                 fault_path=folder / 'memory_fault.json').start()
    files, routes = {}, []
    engine = None
    try:
        workload.setup_gpu(cfg)
        _apply_precision(torch)
        probe = exchange_probe(torch)
        torch.cuda.empty_cache()
        publish('assembling')
        model = workload.load_deepseek(MODEL_PATH)
        model.set_attn_implementation(cfg['attention'])
        engine = DeepSeekMixtralOffloading(model, cfg, observe=lambda layer, ids: routes.append((layer, ids)),
                                         check=sampler)
        for index, row in enumerate(chosen):
            sampler()
            truth = expected[row['id']]
            _, _, events = _reference_for(row, truth, refroot, 'demand', torch)
            routes.clear()
            item = workload.measure(engine, row, cfg['max_new_tokens'])
            item.update(verify_request(item, truth, events, routes, cfg['max_new_tokens']))
            path = folder / f'{index:02d}.json'
            atomic_json(path, item)
            files[str(path.relative_to(ROOT))] = sha_file(path)
            publish('verifying', completed=index + 1, requests=len(chosen))
        settings = engine.receipt()
        reserved = torch.cuda.max_memory_reserved()
        if (not settings['cache_hits'] or not settings['swaps'] or settings['cache_misses'] != settings['swaps']
                or reserved > cfg['allocator_bytes']):
            raise ValueError('The real workload did not exercise the bounded author demand cache')
    finally:
        try:
            if engine is not None:
                engine.close()
        finally:
            peak = sampler.stop()['max_sampled_device_used_bytes']
    metadata = {key: job[key] for key in ('stage', 'arm', 'policy', 'round', 'binding')}
    atomic_json(ROOT / 'measurement.json', dict(metadata, passed=True, requests=len(chosen), files=files,
                reserved_peak_bytes=reserved, peak_sample_bytes=peak, synthetic_swap=probe, settings=settings))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=len(chosen), at=now()))


def run():
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    budget(4 << 20)
    cfg = configuration()
    atomic_json(ROOT / 'config.json', cfg)
    stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
    publish('waiting_for_idle_gpu')
    job = dict(stage=STAGE, arm='mixtral_offloading', policy='demand_layer_lru', round=0, binding=digest(cfg))
    try:
        result = stage(STAGE, ROOT / 'measurement.json', None, gpu=True, job=job)
        publish('complete', requests=result['requests'], peak_sample_bytes=result['peak_sample_bytes'])
    except BaseException as exc:
        publish('interrupted', error=repr(exc))
        raise


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'worker':
        worker(args.job)
    else:
        run()
