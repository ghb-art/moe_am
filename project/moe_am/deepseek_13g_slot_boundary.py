"""Verify the largest BF16 slot arena admitted by the audited 13 GB budget."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from shutil import disk_usage
from unittest.mock import patch
import shlex

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g as layout
from . import paper_predictors_shared_13g_80 as baseline
from . import paper_predictors_shared_80 as shared
from . import prefetch_fused_grid_cache as accounts
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_13gb_assembly_v2 import ALLOCATOR_HEADROOM_BYTES
from .paper1600_run_control import require_controller_limits
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.deepseek_13g_slot_boundary'
UNIT = 'moe-deepseek-13g-slot-boundary-v1'
BASE = Path('/opt/moe/project/data/deepseek_13g_slot_boundary_v1')
ROOT, EXECUTION = BASE / 'results', BASE / 'execution'
ARM, FORMAT = baseline.ARM, baseline.FORMAT
STAGE = 'bf16-cache-slot-boundary'
DIRECTORY = ROOT / FORMAT / ARM
METHODS = ('demand', 'ours')
REQUESTS = 8
SLOT_BYTES = accounts.SLOT_BYTES


def boundary():
    plan = accounts.memory_plan(3)
    fixed = plan.planned_allocator_bytes - plan.cache_payload_bytes
    capacity = (plan.allocator_limit - ALLOCATOR_HEADROOM_BYTES - fixed) // SLOT_BYTES
    return replace(plan, expert_slots=capacity)


def configuration():
    from . import native_baselines_80

    proof = read_json(baseline.DIRECTORY / 'measurement.json')
    path = baseline.DIRECTORY / 'config.json'
    previous = read_json(path)
    if not proof['passed'] or proof['binding'] != digest(previous):
        raise ValueError('Expected the accepted 13 GB Top8 and demand benchmark')
    checked_outputs(baseline.DIRECTORY, proof['files'])
    checked_outputs(Path(__file__).parent, previous['sources'])
    case = previous['cases'][FORMAT]
    rows = native_baselines_80.load_cohort(native_baselines_80.workload_config())
    if [row['id'] for row in rows] != case['ids']:
        raise ValueError('The capacity probe must use the original paired cohort')
    longest = set(sorted(range(len(rows)), key=lambda i: (-len(rows[i]['input_ids']), i))[:REQUESTS])
    chosen = [row for i, row in enumerate(rows) if i in longest]
    plan = boundary()
    width, extra = divmod(plan.expert_slots, 26)
    counts = {str(layer): width + (layer <= extra) for layer in range(1, 27)}
    if (plan.allocator_limit, plan.total_gpu_limit) != (case['allocator_bytes'], case['gpu_sample_bytes']):
        raise ValueError('The original allocator and device limits must be retained')
    return dict(previous,
                cases={FORMAT: dict(case, ids=[row['id'] for row in chosen], expert_slots=plan.expert_slots,
                                    layer_slots=counts)},
                sources={**previous['sources'], Path(__file__).name: sha_file(Path(__file__))},
                frozen_references={**previous['frozen_references'], str(path): sha_file(path),
                                   **accounts.memory_evidence()['source_hashes']},
                slot_verification={'plan': vars(plan), 'input_lengths': [len(row['input_ids']) for row in chosen],
                                   'methods': METHODS})


def budget(additional=0):
    if disk_usage('/opt/moe/data').free - additional < (41 << 29):
        raise RuntimeError('The common 20.5 GiB /data reserve is unavailable')
    return rebind(shared.ROOT_BUDGET, BASE=BASE)(additional)


def publish(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **fields))


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == baseline.ENTRY else arg
            for arg in baseline.launch()]


def layout_bindings(case, stack):
    from . import gamma_13g_experiment_v2 as gamma
    from . import layer_lru_13g_cache as layer
    from . import paper1600_model

    plan = boundary()
    slots = plan.expert_slots
    counts = {int(k): v for k, v in case['layer_slots'].items()}
    if sum(counts.values()) != slots or slots != case['expert_slots']:
        raise ValueError('The probe differs from the audited capacity boundary')

    def validate_plan(actual):
        if type(actual) is not type(plan) or actual != plan:
            raise ValueError('Unexpected slot boundary memory plan')
        return True

    model = _derive(paper1600_model.build, (
        ('slot_count != 895', 'slot_count != N'),
        ('plan.cache_payload_bytes != 15_484_846_080', 'plan.cache_payload_bytes != PAYLOAD'),
        ('resident_layers=[1], expert_slots=895', 'resident_layers=[], expert_slots=N'),
        ('expert_payload_bytes=15_484_846_080', 'expert_payload_bytes=PAYLOAD'),
    ), N=slots, PAYLOAD=plan.cache_payload_bytes)
    stack.enter_context(patch.multiple(layout, SLOT_COUNT=slots, model_builder=lambda: model))
    stack.enter_context(patch.multiple(layer, SLOT_COUNT=slots, LAYER_SLOT_COUNTS=counts))
    stack.enter_context(patch.multiple(gamma, memory_plan=lambda: plan, validate_plan=validate_plan))


def suite(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, folder, job, guard):
    from . import native_author_recheck_80, native_baselines_80, paper1600_system_worker
    from . import top8_graph_dispatch
    from .grouped_budget_compare import verify_native

    sampler, torch = components[0], ctx.torch
    pool, _ = buffers
    # Same predictor snapshots and CUDA Graph dispatch as the sealed Top8 run.
    shared.latest.prior.accepted.harness.base.original.cost.runtime.capture_base(pool)
    pool.history_completion = [torch.cuda.Event(blocking=True) for _ in range(64)]
    for event in pool.history_completion:
        event.record(ctx.model_stream)
    ctx.model_stream.synchronize()
    binary = top8_graph_dispatch.build(folder / 'native')
    count = cfg['cases'][FORMAT]['expert_slots']

    class GraphDispatch(top8_graph_dispatch.GraphDispatch):
        __init__ = _derive(top8_graph_dispatch.GraphDispatch.__init__, (
            ('or len(self.slots) != 256', 'or len(self.slots) != SLOTS'),
        ), SLOTS=count)

    graph = GraphDispatch(ctx, binary, guard)
    graph.forward = rebind(shared.latest.batched_forward, release_leases=shared.release_leases).__get__(graph)
    all_rows = native_baselines_80.load_cohort(native_baselines_80.workload_config())
    expected = {row['id']: row for row in native_author_recheck_80.native_reference(all_rows)}
    proofs, body = {}, {}
    try:
        for method in METHODS:
            sampler.select(method)
            ctx.last_gpu_actor = None
            ctx.expert_slot_engine.reset_stream()
            predictor, history = fresh() if method == 'ours' else (None, None)
            for i, row in enumerate(chosen):
                guard()
                rid = row['id']
                record, _, _ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', torch)
                result = shared.collect(ctx, components, record, metadata[rid], method, predictor,
                                        None, buffers, graph, None, smoke=False)
                verify_native(result, expected[rid])
                if history is not None:
                    history.completed_requests[rid] = result['decode_steps']
                path = folder / method / f'{i:02d}.json'
                atomic_json(path, result)
                proofs[str(path.relative_to(folder))] = sha_file(path)
                publish('running', method=method, completed=i+1, requests=len(chosen))
            body[method] = dict(requests=len(chosen), sample_peak_bytes=sampler.by_method[method])
    finally:
        sampler.select(None)
        graph.close()
    return body, proofs


def worker(path):
    from . import deepseek_13gb_native_smoke_v5 as memory

    cfg = read_json(DIRECTORY / 'config.json')
    stage = rebind(shared.worker_run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
                   budget=budget, suite=suite)
    with ExitStack() as stack:
        layout_bindings(cfg['cases'][FORMAT], stack)
        stack.enter_context(patch.object(memory, 'SampledMemoryGuard', shared.ArmMemoryGuard))
        stage(path)


def run():
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    budget(4 << 20)
    cfg = configuration()
    atomic_json(DIRECTORY / 'config.json', cfg)
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
    publish('waiting_for_idle_gpu')
    try:
        job = dict(stage=STAGE, arm=ARM, policy='capacity_boundary', trial=FORMAT, round=0, binding=digest(cfg))
        result = attempt(STAGE, DIRECTORY / 'measurement.json', None, gpu=True, job=job)
        peak = result['peak_sample_bytes']
        if peak > accounts.GPU_LIMIT or any(result['stream'][m]['requests'] != REQUESTS for m in METHODS):
            raise ValueError('The sampled GPU peak or verified request count differs')
        publish('complete', expert_slots=boundary().expert_slots, peak_sample_bytes=peak)
    except BaseException as exc:
        publish('interrupted', error=repr(exc))
        raise


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'launch', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'worker':
        worker(args.job)
    else:
        run()
