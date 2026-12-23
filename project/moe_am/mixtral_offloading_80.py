"""Time the validated Mixtral Offloading demand engine on the frozen WildChat 80."""

from argparse import ArgumentParser
from pathlib import Path
import shlex

from paper80_v2.resident import _derive

from . import mixtral_offloading_smoke as smoke
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, digest, read_json, sha_file
from .native_baselines_report import statistics
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.mixtral_offloading_80'
UNIT = 'moe-mixtral-offloading-demand-13g-80-v1'
BASE = Path('/opt/moe/project/data/mixtral_offloading_demand_13g_80_v1')
ROOT, EXECUTION = BASE / 'results', BASE / 'execution'
STAGE = 'mixtral-offloading-demand-80'
MAX_NEW_TOKENS = 65
budget = rebind(smoke.budget, BASE=BASE)
launch = rebind(smoke.launch, UNIT=UNIT, ENTRY=ENTRY)
publish = rebind(smoke.publish, ROOT=ROOT)


def configuration():
    smoke_config_path, smoke_path = (smoke.ROOT / name for name in ('config.json', 'measurement.json'))
    cfg, proof = read_json(smoke_config_path), read_json(smoke_path)
    if (not proof['passed'] or proof['binding'] != digest(cfg) or cfg != smoke.configuration()
            or (proof['settings']['resident_slots'], proof['settings']['temporary_slots']) != (260, 4)):
        raise ValueError('Expected the validated Mixtral Offloading demand setup')
    checked_outputs(smoke.ROOT, proof['files'])
    sources = {**cfg['sources'], **{str(p.relative_to('/')): sha_file(p) for p in
                                  (Path(__file__).resolve(), smoke_config_path, smoke_path)}}
    return dict(cfg, selected_ids=cfg['request_ids'], max_new_tokens=MAX_NEW_TOKENS, sources=sources)


def compare_native(row, expected, events, routes, maximum):
    # Route IDs are already read back for cache lookup. Capture adds no CUDA
    # calls or synchronization to the measured path.
    steps = row['decode_steps']
    if len(expected['input_ids']) == 1:
        routes = routes[26:]
    if len(routes) != steps * 26:
        raise ValueError(f'Missing native Gate calls for {row["id"]}')
    tokens = expected['generated_token_ids']
    stop = expected['stop_reason'] if len(tokens) <= maximum else 'max_new_tokens'
    native = [(event['target_layer'], event['native_selected_experts']) for event in events[:steps * 26]]
    equal_layers = sum(a == b for a, b in zip(routes, native))
    return dict(native_generation_verified=(row['generated_ids'] == tokens[:maximum] and row['stop_reason'] == stop),
                native_gate_checks=len(routes), native_gate_matches=equal_layers,
                native_gate_verified=(len(routes) == len(native) == equal_layers))


worker = rebind(smoke.worker, ROOT=ROOT, publish=publish, verify_request=compare_native)


def report():
    cfg, proof = (read_json(ROOT / name) for name in ('config.json', 'measurement.json'))
    owner = read_json(ROOT / 'owners' / f'{STAGE}.json')
    attempt = Path(owner['attempt'])
    if (not proof['passed'] or proof['binding'] != digest(cfg) or owner['sha256'] != sha_file(ROOT / 'measurement.json')
            or not usable(attempt, True) or proof['peak_sample_bytes'] > cfg['device_bytes']):
        raise ValueError('The 80-request GPU measurement is incomplete or exceeded its budget')
    checked_outputs(ROOT, proof['files'])
    items = [read_json(ROOT / name) for name in sorted(proof['files'])]
    expected = smoke.reference.previous.load_cohort(cfg)
    fields = ('id', 'category', 'input_ids_sha256')
    if (proof['requests'] != len(items) or any(any(item[k] != source[k] for k in fields)
            for item, source in zip(items, expected, strict=True))):
        raise ValueError('The measured requests do not match the frozen workload')
    stats = statistics(items)
    stats.update(equal_request_tokens_per_second=1000 / stats['decode_ms_per_token'],
                 exact_generation_requests=sum(row['native_generation_verified'] for row in items),
                 exact_gate_requests=sum(row['native_gate_verified'] for row in items),
                 gate_calls=sum(row['native_gate_checks'] for row in items),
                 matching_gate_calls=sum(row['native_gate_matches'] for row in items),
                 peak_sample_bytes=proof['peak_sample_bytes'], reserved_peak_bytes=proof['reserved_peak_bytes'],
                 settings=proof['settings'], measurement_sha256=owner['sha256'])
    atomic_json(ROOT / 'summary.json', stats)
    return stats


run = _derive(smoke.run, (
    ("        publish('complete', requests=result['requests'], peak_sample_bytes=result['peak_sample_bytes'])",
     "        summary = report()\n"
     "        publish('complete', requests=result['requests'], peak_sample_bytes=result['peak_sample_bytes'],\n"
     "                decode_ms_per_token=summary['decode_ms_per_token'])"),
), ROOT=ROOT, EXECUTION=EXECUTION, STAGE=STAGE, ENTRY=ENTRY, budget=budget,
    configuration=configuration, publish=publish, report=report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'report':
        report()
    else:
        run()
