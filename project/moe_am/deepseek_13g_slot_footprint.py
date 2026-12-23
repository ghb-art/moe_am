"""Verify a BF16 slot plan sized from the measured full-engine footprint."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import cache
from pathlib import Path
import shlex

from paper80_v2.resident import _derive

from . import deepseek_13g_slot_boundary as conservative
from . import paper_predictors_shared_80 as archived
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, now, read_json, sha_file
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.deepseek_13g_slot_footprint'
UNIT = 'moe-deepseek-13g-slot-footprint-v1'
BASE = Path('/opt/moe/project/data/deepseek_13g_slot_footprint_v1')
ROOT, EXECUTION = BASE / 'results', BASE / 'execution'
DIRECTORY = ROOT / conservative.FORMAT / conservative.ARM
STAGE = 'bf16-cache-slot-footprint'
MARGIN = 32 << 20
budget = rebind(conservative.budget, BASE=BASE)


def receipt(directory):
    config, proof = (read_json(directory / name) for name in ('config.json', 'measurement.json'))
    if not proof['passed'] or proof['binding'] != digest(config):
        raise ValueError('Expected a verified shared-engine measurement')
    checked_outputs(directory, proof['files'])
    return config, proof


@cache
def observed():
    large_config, large = receipt(archived.DIRECTORY)
    small_config, small = receipt(conservative.DIRECTORY)
    large_case = large_config['cases'][archived.FORMAT]
    small_case = small_config['cases'][conservative.FORMAT]
    ids = large_case['ids']
    large_rows = [row for method in conservative.METHODS for row in archived.load_pass('timing', method, ids)]
    small_rows = [read_json(conservative.DIRECTORY / path) for path in small['files']
                  if path.split('/')[0] in conservative.METHODS]
    if len(small_rows) != 2 * conservative.REQUESTS:
        raise ValueError('Expected both conservative memory probe arms')
    fixed = conservative.accounts.FIXED_NONROUTED_BYTES
    samples = []
    for slots, rows, proof in ((large_case['expert_slots'], large_rows, large),
                               (small_case['expert_slots'], small_rows, small)):
        reserved = max(row['gpu_peak_reserved_bytes'] for row in rows)
        whole = proof['peak_sample_bytes']
        samples.append(dict(expert_slots=slots, torch_reserved=reserved, sampled_whole=whole,
                            non_torch_difference=whole-reserved,
                            extra_reserved=reserved-fixed-slots*conservative.SLOT_BYTES))
    return samples


def boundary():
    base = conservative.boundary()
    samples = observed()
    external = max(row['non_torch_difference'] for row in samples) + MARGIN
    additional = max(row['extra_reserved'] for row in samples) + MARGIN
    kv = conservative.accounts.memory_accounting(3)['expanded_KV_max_bytes']
    slots = ((base.total_gpu_limit - external - base.fixed_nonrouted_bytes - additional
              - conservative.ALLOCATOR_HEADROOM_BYTES) // conservative.SLOT_BYTES)
    return replace(base, expert_slots=slots, external_context_reserve=external, kv_reserve=kv,
                   workspace_reserve=additional-kv-base.prediction_reserve-MARGIN, allocator_slack=MARGIN)


base_configuration = _derive(conservative.configuration, (
    ("(plan.allocator_limit, plan.total_gpu_limit) != (case['allocator_bytes'], case['gpu_sample_bytes'])",
     "plan.total_gpu_limit != case['gpu_sample_bytes']"),
    ('The original allocator and device limits must be retained', 'Expected the original device limit'),
    ('layer_slots=counts)', 'layer_slots=counts, allocator_bytes=plan.allocator_limit)'),
), boundary=boundary)


def configuration():
    cfg = base_configuration()
    cfg['sources'][Path(__file__).name] = sha_file(Path(__file__))
    for source in (conservative.DIRECTORY, archived.DIRECTORY):
        for name in ('config.json', 'measurement.json'):
            path = source / name
            cfg['frozen_references'][str(path)] = sha_file(path)
    cfg['slot_verification']['observed_footprints'] = observed()
    return cfg


def publish(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **fields))


launch = rebind(conservative.launch, UNIT=UNIT, ENTRY=ENTRY)
worker = rebind(conservative.worker, ROOT=ROOT, EXECUTION=EXECUTION, DIRECTORY=DIRECTORY, budget=budget,
                layout_bindings=rebind(conservative.layout_bindings, boundary=boundary),
                suite=rebind(conservative.suite, publish=publish))
run = rebind(conservative.run, ROOT=ROOT, EXECUTION=EXECUTION, DIRECTORY=DIRECTORY,
             budget=budget, configuration=configuration, publish=publish, boundary=boundary,
             STAGE=STAGE, ENTRY=ENTRY)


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
