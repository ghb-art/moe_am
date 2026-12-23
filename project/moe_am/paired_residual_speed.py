"""Run single and combined residual algorithm ablations on the sealed CPU traces."""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import random
import shutil
import time
from unittest.mock import patch

from . import paired_residual_validation as previous
from .common import atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as project_budget

NAME = 'deepseek_paired_residual_speed_v1'
ROOT = previous.ROOT.with_name(NAME)
EXECUTION = previous.EXECUTION.with_name(NAME)
FILES = ('paired_residual_speed.py', 'paired_residual_speed_core.py',
         'paired_residual_speed.cpp', 'paired_residual_speed_report.py')
LIMIT = 32 << 20


def budget(additional=0):
    result = project_budget(additional, root=ROOT, execution=EXECUTION)
    if result['new_bytes'] + additional > LIMIT:
        raise RuntimeError('The residual speed study exceeded its 32 MiB budget')
    return result


def publish(phase, **fields):
    atomic_json(ROOT/'status.json', dict(phase=phase, time=now(), **fields))
    print(phase, fields, flush=True)


def configuration():
    old, dev, confirm = previous.configuration()
    root = previous.ROOT
    complete = read_json(root/'complete.json')
    worker = read_json(root/'worker_complete.json')
    if (complete['worker_sha256'] != sha_file(root/'worker_complete.json')
            or worker['config_sha256'] != sha_file(root/'config.json')
            or read_json(root/'config.json') != old
            or any(sha_file(root/name) != worker['files'][name] for name in ('counts.npz', 'scales.json'))):
        raise ValueError('Prior paired residual reference or data identity changed')
    directory = Path(__file__).parent
    return dict(
        model_revision=old['model_revision'], device='cpu', torch_threads=1, blas_threads=1,
        coarse=384, fine=64, fine_policy='lru', layers=list(range(2, 27)), attention_weight=.4,
        widths=[64, 48, 32], direction_rule='coarse-only variance; prefer lower expert ID on ties',
        pruning=dict(tile=8, min_dot_margin=2e-5, maximum_bank_key_norm=1.0001),
        shrink=dict(scales='reuse per-layer coefficients from the sealed study',
                    threshold='recalibrate only the 25th percentile for each changed key on the same 80 development requests'),
        projected=dict(anchor='native BF16 gamma then FP32 Gate',
                       delta='FP32 Gate of FP32 gamma times sum of BF16 paired values in FP32',
                       fine_publication='project every inserted true Token before the next prediction'),
        timing=dict(old['timing'], method_order_seed=17), bootstrap_seed=17, bootstrap_draws=2000,
        scope='CPU replay of sealed development and confirmation WildChat traces',
        development=old['development'], confirmation=old['confirmation'],
        baseline_sha256=worker['files']['counts.npz'], scales_sha256=worker['files']['scales.json'],
        sealed_config_sha256=worker['config_sha256'], previous_receipt_sha256=sha_file(root/'complete.json'),
        sources={str(directory/name): sha_file(directory/name) for name in FILES},
    ), dev, confirm


def load_extension():
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CppExtension

    source = Path(__file__).with_suffix('.cpp')
    sha = sha_file(source)
    module_name = f'moe_paired_residual_speed_{sha[:12]}'
    directory = EXECUTION/'build'/sha[:12]
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory/'build.json'
    if not receipt.exists():
        cwd = Path.cwd()
        try:
            os.chdir(directory)
            setup(name=module_name, packages=[], py_modules=[],
                  ext_modules=[CppExtension(module_name, [str(source)],
                                extra_compile_args=['-O2', '-g0', '-ffp-contract=off'])],
                  cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
                  script_args=['build_ext', '--build-lib', str(directory),
                               '--build-temp', str(directory/'objects')])
        finally:
            os.chdir(cwd)
        paths = list(directory.glob(module_name+'*.so'))
        if len(paths) != 1:
            raise ValueError('Build did not produce exactly one CPU extension')
        path = paths[0]
        atomic_json(receipt, dict(source_sha256=sha, binary=path.name,
                                 binary_sha256=sha_file(path), torch=torch.__version__))
    build = read_json(receipt)
    path = directory/build['binary']
    if (path.parent != directory or build['torch'] != torch.__version__ or
            build['source_sha256'] != sha or sha_file(path) != build['binary_sha256']):
        raise ValueError('CPU extension identity differs')
    spec = importlib.util.spec_from_file_location(module_name, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native, build


def calibration(rows, shared, load, baseline):
    import numpy as np
    from . import paired_residual_replay as replay, paired_residual_speed_core as core

    searches = [core.Variant(*search) for search in core.SEARCHES]
    predictors = {variant: shared.predictor(variant) for variant in searches}
    scores = {variant: [] for variant in searches}
    for i, row in enumerate(rows, 1):
        trace, supp = load('development', row)
        for variant, predictor in predictors.items():
            events = replay.replay(predictor, row, trace, supp, audit=True)['events']
            values = np.array([np.nan if e['score'] is None else e['score'] for e in events])
            scores[variant].append(values.reshape(-1, len(replay.LAYERS))[1:])
        if i % 10 == 0:
            publish('calibrating', completed=i, total=len(rows))

    rules = {}
    for variant, results in scores.items():
        thresholds = np.nanquantile(np.concatenate(results), .25, axis=0)
        if not np.isfinite(thresholds).all():
            raise ValueError('An entire layer lacks valid development scores')
        if variant == core.BASELINE and not np.array_equal(
                thresholds, [baseline[str(l)]['threshold'] for l in replay.LAYERS]):
            raise ValueError('The retained baseline changed the confidence thresholds')
        rules[variant.search] = tuple((float(threshold), baseline[str(l)]['scale'])
                                     for l, threshold in zip(replay.LAYERS, thresholds, strict=True))
    return rules


def accuracy(rows, shared, load, rules, *, reference=None, full=False):
    import numpy as np
    import torch
    from . import paired_residual_replay as replay, paired_residual_speed_core as core

    predictors = {v: shared.predictor(v, rules[v.search], observe=full) for v in core.VARIANTS}
    fields = ('candidate', 'score', 'source', 'publish_seq', 'fallback_reason', 'legal_publish_cutoff',
              'raw_candidates', 'valid_candidates', 'scale')
    exact_fields = (*fields, 'ids', 'schedule_ids', 'prediction_scores')
    by_request = []
    pairs = {v: np.zeros((2, len(replay.LAYERS), 5), dtype=np.int64)
             for v in core.VARIANTS if v.projected}
    pruning_checks = 0

    def compare_exact(events, expected, description, fields):
        for event_index, (actual, original) in enumerate(zip(events, expected, strict=True)):
            changed = [name for name in fields if actual[name] != original[name]]
            if changed:
                raise ValueError(f'{description} differs on event {event_index} ({changed}): '
                                 f'{[(k, actual[k], original[k]) for k in changed]}')

    for i, row in enumerate(rows, 1):
        trace, supp = load('confirmation' if full else 'development', row)
        steps = row['n_decode']
        truth = trace['expert_ids'][:, 1:].tolist()
        ready = replay.decode_lru(truth)
        results = {}
        for v, p in predictors.items():
            results[v] = replay.replay(p, row, trace, supp, audit=True)['events']
        if reference is not None:
            original = replay.replay(reference, row, trace, supp, audit=True)['events']
            baseline = results[core.BASELINE]
            compare_exact(baseline, original, 'Retained baseline', exact_fields)
            if not replay.bitwise_equal(torch.stack([e['state'] for e in baseline]),
                                        torch.stack([e['state'] for e in original])):
                raise ValueError('The retained baseline changed BF16 predicted states')
        for variant, events in results.items():
            if variant.prune:
                dense = core.Variant(*variant.search, projected=variant.projected)
                compare_exact(events, results[dense], f'{row["id"]}/{variant.name}', exact_fields)
                pruning_checks += len(events)
            if variant.projected:
                raw = core.Variant(*variant.search, prune=variant.prune)
                compare_exact(events, results[raw], f'{row["id"]}/{variant.name} history', fields)
                observations = []
                for event, original in zip(events, results[raw], strict=True):
                    overlap = len(set(event['ids']).intersection(original['ids']))
                    order_equal = event['schedule_ids'] == original['schedule_ids']
                    zero = event['scale'] == 0. or event['candidate'] is None
                    if zero and (not order_equal or event['ids'] != original['ids']):
                        raise ValueError(f'{row["id"]}/{variant.name} changed its exact anchor-only route')
                    observations.append((1, overlap < 6, not order_equal, zero, event['projected_fallback']))
                matrix = np.asarray(observations, dtype=np.int64).reshape(steps, len(replay.LAYERS), 5)
                pairs[variant][0] += matrix[:1].sum(axis=0)
                pairs[variant][1] += matrix[1:].sum(axis=0)
        by_request.append(np.stack([replay.score_request(results[v], truth, ready) for v in core.VARIANTS]))
        if full and i % 10 == 0:
            publish('accuracy', completed=i, total=len(rows), variants=len(core.VARIANTS))
    pruning = {v: p.state.pruning[1:].copy() for v, p in predictors.items() if v.prune}
    return np.stack(by_request), pairs, pruning, pruning_checks


def benchmark(rows, shared, load, rules, cfg):
    import numpy as np
    from . import paired_residual_replay as replay, paired_residual_speed_core as core

    ids = set(cfg['timing']['request_ids'])
    subset = [row for row in rows if row['id'] in ids]
    if len(subset) != 5:
        raise ValueError('Missing one of the five sealed timing requests')
    traces = [load('development', row) for row in subset]
    base = list(core.VARIANTS)
    random.Random(cfg['timing']['method_order_seed']).shuffle(base)
    output, samples = [], {v.name: [] for v in base}
    for round_no in range(cfg['timing']['rounds']):
        predictors = {}
        for variant in base:
            warm = shared.predictor(variant, rules[variant.search])
            count = cfg['timing']['warmup_tokens']
            if subset[0]['n_decode'] < count:
                raise ValueError('Warm-up trace is shorter than expected')
            replay.replay(warm, dict(subset[0], n_decode=count), *traces[0])
            del warm
            predictors[variant] = shared.predictor(variant, rules[variant.search])
        for i, (row, trace) in enumerate(zip(subset, traces, strict=True)):
            offset = (round_no * len(subset) + i) % len(base)
            order = base[offset:] + base[:offset]
            for position, variant in enumerate(order, 1):
                result = replay.replay(predictors[variant], row, *trace, timing=True)
                output.append(dict(replay.timing_row(variant.name, row, round_no+1, result), position=position))
                samples[variant.name].extend(result['prediction_ns'])
            publish('timing', round=round_no+1, completed_requests=i+1, requests_per_round=len(subset))
    quantiles = {arm: (np.quantile(values, (.5, .95))/1e3).tolist() for arm, values in samples.items()}
    return output, quantiles


def checked_magnitudes(a, m):
    """For these traces, two BF16 adds with scale at most 1 cannot overflow."""
    import torch
    import numpy as np

    for branch in (a, m):
        bits = branch.view(torch.uint16).numpy()
        if np.any((bits & np.uint16(0x7fff)) >= np.uint16(0x7e80)):
            raise ValueError('Input exceeds the verified magnitude domain for projected routing')


def worker(lease):
    import numpy as np
    import torch
    from . import history_bank_capacity as capacity, paired_residual_replay as replay
    from . import paired_residual_speed_core as core, paired_residual_speed_report as report
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks
    from .residual_increment_replay import request_input
    from .wildchat_ready_cpu import load as scored_load

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError('Expected the CPU-only experiment owner')
    torch.set_num_threads(1)
    cfg, dev, confirm = configuration()
    if cfg != read_json(ROOT/'config.json'):
        raise ValueError('Worker inputs changed before replay')

    def guard():
        check_lease(lease)

    def load(scope, row):
        trace, supp = request_input(scope, row, embedding, guard)
        replay.audit_trace(row, trace, supp)
        checked_magnitudes(trace['a'], trace['ffn'])
        checked_magnitudes(trace['dense_m0'], trace['router_residual'])
        checked_magnitudes(supp['attention_a0'], supp['residual_z0'])
        return trace, supp

    started = time.monotonic()
    publish('building_cpu_extension')
    native, extension = load_extension()
    guard()
    publish('loading_history')
    with torch.inference_mode(), core.installed(), load_banks(guard=guard, budget=budget) as (
            loaded, build, _, _, embedding):
        arrays, coords, _ = loaded['candidate']
        ranked = read_json(capacity.previous.SELECTION)['representatives']
        bank = capacity.prefix(arrays, coords, ranked, 384)
        for field, coordinate_field in (('id', 'request_id'), ('document_group', 'document_group')):
            if {row[field] for row in (*dev, *confirm)} & {c[coordinate_field] for c in bank[1]}:
                raise ValueError('Evaluation requests overlap the fixed coarse bank')
        checked_magnitudes(torch.from_numpy(bank[0]['values_a']).view(torch.bfloat16),
                           torch.from_numpy(bank[0]['values_m']).view(torch.bfloat16))
        params = (*context(str(MODEL)), scored_load())
        shared = core.Shared(native, params, bank, build['traces'], embedding, guard)
        contracts = core.native_contracts(shared)
        baseline = read_json(previous.ROOT/'scales.json')['rules']
        use_original_thresholds = tuple((baseline[str(l)]['threshold'], baseline[str(l)]['scale'])
                                        for l in replay.LAYERS)
        original = replay.predictor_for('scaled_increments', bank, params, calibration=baseline)
        publish('running_real_trace_smoke', native_contracts=contracts)
        _, _, _, smoke_checks = accuracy(dev[:2], shared, load,
            {key: use_original_thresholds for key in core.SEARCHES}, reference=original)
        del original

        rules = calibration(dev, shared, load, baseline)
        atomic_json(ROOT/'calibration.json', {v.name: rules[v.search] for v in core.VARIANTS})
        atomic_json(ROOT/'directions.json', {f'{basis}{width}': rows
                                            for (basis, width), rows in shared.directions.items()})
        publish('accuracy', completed=0, total=len(confirm), variants=len(core.VARIANTS))
        counts, pairs, pruning, checks = accuracy(confirm, shared, load, rules, full=True)
        with np.load(previous.ROOT/'counts.npz', allow_pickle=False) as archive:
            expected = archive['counts'][:, list(archive['arms']).index('scaled_increments')]
        if not np.array_equal(expected, counts[:, 0]):
            raise ValueError('New baseline differs from the sealed 200-request scaled result')
        with (ROOT/'counts.npz').open('wb') as stream:
            np.savez_compressed(stream, counts=counts, fields=replay.FIELDS,
                                arms=[v.name for v in core.VARIANTS])

        timing, quantiles = benchmark(dev, shared, load, rules, cfg)
        evidence = dict(model_revision=cfg['model_revision'], development=len(dev), confirmation=len(confirm),
                        variants=len(core.VARIANTS), baseline_request_layer_counts_exact=True,
                        build=extension, contracts=contracts, smoke_pruning_event_checks=smoke_checks,
                        full_pruning_event_checks=checks, index_setup_seconds=shared.index_seconds,
                        coarse_delta_setup_seconds=shared.delta_seconds, torch=torch.__version__,
                        numpy=np.__version__, cuda_initialized=torch.cuda.is_initialized(),
                        elapsed_seconds=time.monotonic()-started)
        if evidence['cuda_initialized']:
            raise ValueError('CPU replay unexpectedly initialized CUDA')
        budget(8 << 20)
        names = report.write(ROOT, confirm, counts, pairs, pruning, timing, quantiles, evidence)
        guard()
    atomic_json(ROOT/'worker_complete.json', dict(passed=True, config_sha256=sha_file(ROOT/'config.json'),
        files={name: sha_file(ROOT/name) for name in (*names, 'counts.npz', 'calibration.json', 'directions.json')}))


def run():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    (EXECUTION/'source').mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        cfg, _, _ = configuration()
        path = ROOT/'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('Previously frozen inputs changed')
        budget(20 << 20)
        atomic_json(path, cfg)
        for name in FILES:
            shutil.copyfile(Path(__file__).with_name(name), EXECUTION/'source'/name)
        try:
            publish('waiting_for_cpu_admission')
            with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget):
                attempt = runtime.run_cpu(lambda lease: [
                    'env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'python3', '-B', '-m', 'moe_am.paired_residual_speed', 'worker', '--lease', lease],
                    label='wildchat-paired-residual-speed')
            stamp = ROOT/'worker_complete.json'
            result = read_json(stamp)
            if (result['passed'] is not True or result['config_sha256'] != sha_file(path)
                    or any(sha_file(ROOT/name) != value for name, value in result['files'].items())):
                raise ValueError('Worker outputs failed digest readback')
            atomic_json(ROOT/'complete.json', dict(passed=True, worker_sha256=sha_file(stamp), attempt=str(attempt)))
            publish('complete', report=str(ROOT/'summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--lease')
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.lease)
    else:
        status = ROOT/'status.json'
        print(status.read_text() if status.exists() else 'not started')


if __name__ == '__main__':
    main()
