"""Guarded 80-request comparison of demand LRU and paired Top-6/7 prefetch."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import csv
import fcntl
import gzip
import json
from pathlib import Path
import shlex
import shutil
from statistics import fmean
from time import perf_counter
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import paired67_cache as cache, paired67_runtime as prediction
from . import paired_residual_6788 as previous, projected_progress
from .cache_followup_live import fingerprint, original_inputs, require, write_csv
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file

ROOT = previous.ROOT.with_name('deepseek_wildchat_paired67_v1')
EXEC = previous.EXECUTION.with_name(ROOT.name)
PROJECT = projected_progress.PROJECT
UNIT = 'moe-wildchat-paired67-v1'
ENTRY = 'moe_am.paired67'
METHODS = ('lru', 'paired67')
# Use one entry from each of the eight category runs in the same original order.
DIAGNOSTIC = tuple(range(0, 80, 10))
FILES = tuple('moe_am/' + name for name in (
    'paired67.py', 'paired67_cache.py', 'paired67_runtime.py', 'paired67_timeline.py',
    'paired67_report.py')) + ('tests/test_paired67.py',)
NATIVE = previous.NATIVE

publish = _derive(previous.retained.publish, (), ROOT=ROOT)
budget = _derive(projected_progress.budget, (), ROOT=ROOT, EXECUTION=EXEC)


def command():
    return [f'--unit={UNIT}' if item.startswith('--unit=') else ENTRY
            if item == projected_progress.ENTRY else item for item in projected_progress.launch_command()]


def configuration():
    source = previous.ROOT / 'config.json'
    cfg = read_json(source)
    receipt = read_json(previous.ROOT / 'complete.json')
    require(receipt['passed'] and receipt['config_sha256'] == sha_file(source)
            and len(set(cfg['full_ids'])) == 80, 'Retained input or model configuration changed')
    previous.verify_rank(cfg)
    for name, value in cfg['sources'].items():
        require(sha_file(PROJECT / name) == value, 'Retained source changed: ' + name)
    budget(32 << 20)
    return dict(cfg, order=list(METHODS), methods=list(METHODS),
        anchors=list(prediction.ANCHORS), prediction_caps=[6, 7], sample_bytes=24_000_000_000,
        resident_layers=[], slots=895, counts={str(k): v for k, v in cache.COUNTS.items()},
        cold_expert_start_each_request=True, minimum_ready=5, secondary_capacity_per_layer=3,
        prediction='source residual64, scaled projected paired contributions, same historical row',
        threshold='All ranked first five completed and present before any new native demand',
        diagnostic_indices=list(DIAGNOSTIC), artifact_limit_bytes=128 << 20,
        parent_config_sha256=sha_file(source),
        sources={**cfg['sources'], **{name: sha_file(PROJECT/name) for name in FILES}})


def contract():
    import os
    import torch
    import unittest

    cfg = read_json(ROOT/'config.json')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(),
            'Use the CUDA-hidden contract worker')
    torch.set_num_threads(1)
    tests = unittest.defaultTestLoader.discover(str(PROJECT/'tests'), pattern='test_paired67.py')
    passed = unittest.TextTestRunner(verbosity=2).run(tests)
    require(passed.wasSuccessful(), 'Paired prefetch contract tests failed')
    from .paired_residual_live_runtime import load_native
    native = load_native(cfg['extension'])
    count = previous.rank.check_native(native, previous.rank.load(previous.BUILD))
    require(not torch.cuda.is_initialized(), 'CPU contracts initialized CUDA')
    atomic_json(ROOT/'contract.json', dict(passed=True, cases=passed.testsRun, rank_checks=count,
                                          cuda_initialized=False, binding=digest(cfg)))


def references():
    folder = previous.ROOT/'full/r0/lru'
    files = read_json(folder/'complete.json')['files']
    checked_outputs(folder, files)
    with (folder/'requests.csv').open(newline='') as f:
        return list(csv.DictReader(f)), read_json(folder/'diagnostic.json')


def check_native(row, expected):
    require(all(str(row[name]) == str(expected[name]) for name in NATIVE),
            f"Native generation, route or stopping changed for {row['method']} {row['id']}")


def request_row(ctx, method, index, row, result, prefill):
    from .paper1600_system_worker import _cpu_memory

    steps = result['decode_steps']
    ranked = result['gate_events']
    require(len(ranked) == (steps*26 if method == 'paired67' else 0),
            'Incomplete prediction or LRU native coverage')
    decode_copies = [r for r in result['transfers'] if r['phase'] == 'decode']
    physical = Counter(r['kind'] for r in decode_copies)
    assert sum(physical.values()) == physical['demand'] + physical['prefetch']
    lookup = result['prediction_events']
    require([(r['step'], r['layer']) for r in lookup] == [
        (step, l) for step in range(steps) for l in prediction.ANCHORS
    ] if method == 'paired67' else not lookup, 'Prediction lookup coverage differs')
    series = defaultdict(Counter)
    total = Counter()
    for r in ranked:
        group = series[r['target'], int(r['step'] > 0)]
        actual = set(r['actual'])
        five = set(r['prefix'])
        forced = r['forced_copies']
        id_wait = max(0, min(r['cpu_ready_ns'], r['wait_end_ns'] or r['ids_ns'])
                      - (r['wait_start_ns'] or r['ids_ns'])) if r['wait_start_ns'] else 0
        quota_wait = (r['wait_end_ns'] or 0) - (r['wait_start_ns'] or 0)
        require(id_wait <= quota_wait and five == set(r['schedule_ids'][:5])
                and r['finish_ns'] is not None and len(actual) == 6,
                'The quota, forecast order or CPU timing is inconsistent')
        stats = dict(events=1, hits=len(actual.intersection(r['predicted_ids'])),
                     coverage=len(actual.intersection(r['schedule_ids'])),
                     exact=int(actual == set(r['predicted_ids'])),
                     fallback=int(r['fallback_reason'] is not None),
                     true_ready=len(r['true_ready']), true_all_ready=int(len(r['true_ready']) == 6),
                     natural_top5=int(r['natural_ready'] == 5), natural_ids=int(r['natural_forecast']),
                     quota_reached=1, quota_wait_ns=quota_wait, quota_id_wait_ns=id_wait,
                     quota_after_id_ns=quota_wait-id_wait, shared_moved=int(r['forced_shared']),
                     forced=len(forced), forced_wrong=sum(not selected for selected in forced.values()),
                     natural_predicted_ready=r['natural_ready'])
        group.update(stats)
        total.update(stats)
    if method == 'paired67':
        require(sum(len(r['started_generations']) for r in ranked) == physical['prefetch']
                and 0 <= total['forced_wrong'] <= total['forced'] <= physical['prefetch'],
                'Physical prefetch and quota counts differ')
    else:
        require(not physical['prefetch'], 'The demand LRU performed a speculative transfer')
    layers = [dict(index=index, id=row['id'], category=row['category'], layer=l,
                   main=bool(main), **counts) for (l, main), counts in sorted(series.items())]
    proof = dict(index=index, id=row['id'], category=row['category'], method=method, decode_steps=steps,
                 input_count=len(row['input_ids']), generated_sha256=fingerprint(result['generated_token_ids']),
                 native_expert_sha256=result['native_expert_sha256'], stop_reason=result['stop_reason'],
                 prefill_lru_sha256=fingerprint(prefill), prefill_resident=sum(map(len, prefill)),
                 request_ms=result['request_ms'], decode_ms=result['decode_ms'],
                 prefill_ms=result['prefill_ms'], text_ready_ms=result['text_ready_ms'],
                 tail_drain_ms=result['tail_drain_ms'],
                 decode_demand_copies=physical['demand'], decode_prefetch_copies=physical['prefetch'],
                 decode_transfer_bytes=sum(physical.values())*retained_payload(),
                 prefill_copies=len(result['transfers'])-len(decode_copies),
                 demand_h2d_ms=sum(r['gpu_stream_ms'] for r in decode_copies if r['kind'] == 'demand'),
                 prefetch_h2d_ms=sum(r['gpu_stream_ms'] for r in decode_copies if r['kind'] == 'prefetch'),
                 matches=len(lookup),
                 near_ready_ms=fmean((r['cpu_ready_ns'] - r['ids_ns'])/1e6 for r in ranked if r['target']%2)
                    if ranked else None,
                 far_ready_ms=fmean((r['cpu_ready_ns'] - r['ids_ns'])/1e6 for r in ranked if not r['target']%2)
                    if ranked else None,
                 group_worker_ms=sum(r['cpu_result_ready_ns']-r['worker_started_ns'] for r in lookup)/1e6,
                 far_core_ms=sum(r['far_core_ns'] for r in lookup)/1e6,
                 gpu_allocated_bytes=result['gpu_allocated_bytes'],
                 gpu_reserved_bytes=result['gpu_reserved_bytes'],
                 gpu_peak_allocated_bytes=result['gpu_peak_allocated_bytes'],
                 gpu_peak_reserved_bytes=result['gpu_peak_reserved_bytes'],
                 device_sample_peak=result['_paper_gpu_sample']['cumulative_device_peak_bytes'],
                 **_cpu_memory())
    for field in ('secondary_promoted', 'secondary_trimmed', 'secondary_evicted', 'secondary_peak'):
        proof[field] = result['cache_stats'].get(field, 0)
    for field in ('events','natural_top5','natural_ids','true_ready','true_all_ready','quota_reached',
                  'quota_wait_ns','quota_id_wait_ns','quota_after_id_ns','shared_moved','forced','forced_wrong'):
        proof[field] = total[field] if ranked else None
    require(proof['device_sample_peak'] <= 24_000_000_000, 'GPU sampling limit was exceeded')
    return proof, layers


def retained_payload():
    return cache.retained.SLOT_BYTES


def archive(path, value):
    raw = gzip.compress(json.dumps(value, allow_nan=False, separators=(',', ':')).encode(), mtime=0)
    budget(len(raw) + (64 << 10))
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(raw)
    tmp.replace(path)


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch

    from . import paper1600_cache, paper1600_model, paper1600_live, paper1600_stream
    from . import paper1600_system_worker as system, paper_wildchat_supervisor as limits
    from . import shared_during_copy, warm_block_native_ids, wildchat_ready_schedule
    from . import paired67_timeline as timeline
    from .warm_block_layer_timeline import system_runner
    from .paired_residual_live_runtime import collect_smoke
    from .paired_residual_replay import bitwise_equal

    job = read_json(path)
    cfg = read_json(ROOT/'config.json')
    binding = digest(cfg)
    require(path.resolve().is_relative_to(EXEC.resolve()) and job['binding'] == binding
            and job['config_sha256'] == sha_file(ROOT/'config.json')
            and all(sha_file(PROJECT/name) == value for name, value in cfg['sources'].items())
            and digest(cfg) == read_json(ROOT/'contract.json')['binding'],
            'Worker source or contract identity changed')
    stage = ROOT/'run'
    stage.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    source, inputs = original_inputs('local', 'paired67_' + job['attempt_nonce'][:12], job['lease_path'])
    rows, _, _, order = inputs
    require([r['id'] for r in rows] == cfg['full_ids'] and order == cfg['order_sha256'],
            'Independent WildChat order changed')
    full_ref, smoke_ref = references()
    rank = previous.rank.load(previous.BUILD).rank_wide
    active = dict(method='lru')
    holder = {}
    files = {}

    def guard():
        check_lease(job['lease_path'])

    def check_actor():
        guard()
        actor = holder['ctx'].last_gpu_actor
        if actor is not None and actor.error is not None:
            raise RuntimeError('The predictor failed before publishing the quota') from actor.error

    old_build, old_request = paper1600_model.build, paper1600_live.run

    def build(*args, **kwargs):
        result = old_build(*args, **kwargs)
        ctx, plan, setup = result[0], result[2], result[-1]
        holder['ctx'] = ctx
        require(ctx.expert_slot_engine.slot_count == 895 and plan.cache_payload_bytes == retained_payload()*895
                and setup['allocation']['resident_layers'] == [], 'Incorrect expert placement')
        setup.update(resident_layers=[], layer_slot_counts=cfg['counts'], cold_expert_start_each_request=True,
                     dataset='fixed independent WildChat80')
        setup['prior']['history'] = '384 coarse + 64 cross-request LRU, paired projected residuals'
        return result

    def method():
        return 'demand' if active['method'] == 'lru' else 'local'

    smoke_capture = contextmanager(_derive(collect_smoke.__wrapped__, (
        ('@contextmanager\n', ''), ('range(2, 27)', 'range(1, 27)'),
    )))

    def dispatch(ctx, *args, arm, maximum, reference, audit):
        maximum = 9 if active['short'] else maximum
        with ExitStack() as scopes:
            scopes.enter_context(active['ids'].install_capture())
            trace = scopes.enter_context(timeline.capture(ctx)) if active['trace'] else None
            truth = scopes.enter_context(smoke_capture(ctx)) if active['smoke'] and arm == 'local' else None
            if truth is not None:
                scopes.enter_context(patch.object(ctx.cpu_history.predictor, 'audit_pairs', {}, create=True))
            if arm == 'demand':
                result = old_request(ctx, *args, arm=arm, maximum=maximum, reference=None, audit=False)
            else:
                result = prediction.run(ctx, *args, maximum=maximum)
            if truth is not None:
                result['_smoke'] = verify_smoke(ctx, truth, result, bitwise_equal, torch)
        if trace is not None:
            # The enclosing system worker adds these same counters after return.
            result['shared_copy'] = holder['compute'].validate(result['decode_steps'])
            result['_timeline'] = trace.finish(result)
        return result

    def compute_factory(*args):
        model = cache.SharedAndQuota(*args)
        holder['compute'] = model
        model.check_actor = check_actor
        return model

    def stream(_folder, seq, *, arm, run_one, guard, **kwargs):
        begin = perf_counter()

        def measure(name, index, *, phase, short=False):
            active.update(method=name, short=short, trace=phase=='diagnostic', smoke=phase=='smoke')
            bank = holder['ctx'].cpu_history
            with warm_block_native_ids.dispatch(reuse=True) as scope:
                active['ids'] = scope
                result = run_one(seq[index], index)
            # History persists only within an ordered measured method stream.
            if name == 'lru':
                require(bank._request is None or bank._request.closed, 'LRU touched an active predictor')
            prefill = holder['compute'].prefill
            item, layers = request_row(holder['ctx'], name, index, seq[index], result, prefill)
            expected = smoke_ref[index]['native'] if short else full_ref[index]
            check_native(item, expected)
            if phase == 'smoke' and name == 'paired67':
                require(result['_smoke'] == result['decode_steps']*26, 'Incomplete independent score audit')
            return item, layers, result

        def progress(phase, count, target):
            atomic_json(stage/'progress.json', dict(phase=phase, completed=count, total=target,
                                                   attempt=job['attempt_nonce'], updated=now()))

        def save(name, table):
            write_csv(stage/name, table)
            files[name] = sha_file(stage/name)

        def paired(indices, phase):
            result_rows, layer_rows = [], []
            progress(phase, 0, len(indices)*2)
            for number, index in enumerate(indices):
                pair = []
                for name in METHODS if number % 2 == 0 else METHODS[::-1]:
                    guard()
                    item, layers, result = measure(name, index, phase=phase, short=phase=='smoke')
                    pair.append(item)
                    layer_rows.extend(layers)
                    if phase == 'diagnostic':
                        value = result['_timeline']
                        name_path = f'{index:02d}_{name}.json.gz'
                        archive(stage/name_path, value)
                        files[name_path] = sha_file(stage/name_path)
                    if phase == 'smoke':
                        item.update(audited_forecasts=result.get('_smoke', 0))
                    progress(phase, 2*number + len(pair), len(indices)*2)
                require(pair[0]['prefill_lru_sha256'] == pair[1]['prefill_lru_sha256'],
                        f'Prefill left different expert state at request {index}')
                result_rows.extend(pair)
            save(phase+'.csv', result_rows)
            if phase == 'timing':
                save('quality_by_request_layer.csv', layer_rows)
            return result_rows

        paired((0, 1), 'smoke')
        holder['ctx'].cpu_history.reset_stream()
        warm = [measure(m, 0, phase='warmup', short=True)[0] for m in METHODS]
        save('warmup.csv', warm)
        holder['ctx'].cpu_history.reset_stream()
        formal_start = perf_counter()
        timing = paired(range(80), 'timing')
        continuous = perf_counter()-formal_start
        holder['ctx'].cpu_history.reset_stream()
        diagnosis = paired(DIAGNOSTIC, 'diagnostic')
        atomic_json(stage/'coverage.json', dict(passed=True, timing=len(timing), diagnostics=len(diagnosis),
                    total_seconds=perf_counter()-begin, timing_stream_seconds=continuous))
        files['coverage.json'] = sha_file(stage/'coverage.json')
        return dict(completed=len(timing)+len(diagnosis), arm=arm)

    with ExitStack() as stack:
        stack.enter_context(patch.object(limits, 'budget', budget))
        stack.enter_context(patch.multiple(system, ROOT=ROOT, preflight=lambda _: inputs))
        stack.enter_context(patch.object(paper1600_cache, 'installed', cache.installed))
        stack.enter_context(patch.object(paper1600_model, 'build', build))
        stack.enter_context(patch.object(paper1600_live, 'run', dispatch))
        stack.enter_context(patch.object(paper1600_stream, 'run', stream))
        stack.enter_context(patch.object(shared_during_copy, 'SharedDuringCopies', compute_factory))
        stack.enter_context(patch.object(wildchat_ready_schedule, 'installed', lambda **kw: cache.scheduler()))
        stack.enter_context(prediction.history(cfg, rank, guard))
        completed = system_runner(system, method)(source, guard)

    setup = Path(completed['attempt_setup_path'])
    budget()
    require(completed['completed'] == 176, 'Incomplete measured comparison')
    atomic_json(stage/'complete.json', dict(passed=True, stage=job['stage'], policy='lru', arm='grid',
        round=0, binding=binding, rows=176, files=files, setup_path=str(setup),
        setup_sha256=sha_file(setup)))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=176, at=now()))


def verify_smoke(ctx, audit, result, bitwise_equal, torch):
    """Independently form real source states and score the selected history row."""
    from torch.nn.functional import linear

    steps = result['decode_steps']
    require(steps == 8 and len(audit.tokens) == steps and len(audit.anchors) == 26*steps
            and len(audit.predictions) == 13*steps, 'Short native residual coverage differs')
    history = ctx.cpu_history
    outcomes = {(r['step'], r['target']): r for r in result['gate_events']}
    # History entries in the fine bank can be reused before request retirement.
    # Verify score production in the live lookup audit below, then independently
    # reconstruct all source residuals from the captured true branches.
    audited = 0
    with torch.inference_mode():
        for step, (e, a, m) in audit.tokens.items():
            z = e + a[0]
            for l in range(1, 27):
                if l > 1:
                    z = (z + m[l-2]) + a[l-1]
                require(bitwise_equal(z, audit.anchors[step, l]), 'Real source residual changed')
                near = audit.predictions.get((step, l))
                if near is not None:
                    require(tuple(near['ids']) == outcomes[step, l]['predicted_ids'],
                            'Near targets differ from immediately delivered scores')
                forecast = outcomes[step, l]
                anchor = l if l % 2 else l-1
                anchor_value = audit.anchors[step, anchor]
                gamma, weight = history.gate.layers[l]
                logits = linear((gamma * anchor_value.reshape(1, 1, -1)).float(), weight)
                candidate = forecast['candidate']
                if candidate is not None:
                    values = history.predictor.audit_pairs.get((step, l))
                    require(values is not None, 'Missing selected branch pair in audit')
                    branches, scale = values
                    logits = torch.add(logits, linear(branches*gamma.float(), weight).reshape(1, 1, 64), alpha=scale)
                vector = logits.softmax(-1).reshape(64)
                _, ids = vector.reshape(1, 1, 64).topk(6, sorted=False)
                ids = ids.flatten().tolist()
                ranked = sorted(ids, key=lambda n: (-float(vector[n]), n))
                if l % 2 == 0:
                    ranked.append(min(set(range(64))-set(ids), key=lambda n: (-float(vector[n]), n)))
                require(tuple(ranked) == forecast['schedule_ids'], f'Independent projection differs at {step}, {l}')
                audited += 1
    return audited


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXEC.mkdir(exist_ok=True)
    with (EXEC/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final = ROOT/'complete.json'
        if final.exists():
            checked_outputs(ROOT/'report', read_json(final)['files'])
            return
        try:
            cfg = configuration()
            cfg_path = ROOT/'config.json'
            require(not cfg_path.exists() or read_json(cfg_path) == cfg, 'Frozen configuration changed')
            atomic_json(cfg_path, cfg)
            for name in FILES:
                dest = EXEC/'source'/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT/name, dest)
            (ROOT/'REPRODUCE.txt').write_text(shlex.join(command())+'\n', encoding='utf-8')
            attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                              ROOT=ROOT, EXECUTION=EXEC, publish=publish, budget=budget)
            publish('contracts')
            proof = ROOT/'contract.json'
            receipt = attempt('contract', proof, ['python3', '-B', '-m', ENTRY, 'contract'])
            require(receipt['binding'] == digest(cfg), 'Wrong CPU test receipt')
            publish('working', progress=str(ROOT/'run/progress.json'))
            job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                       config_sha256=sha_file(cfg_path), output=str(ROOT/'run'))
            attempt('paired67', ROOT/'run/complete.json', None, gpu=True, job=job)
            publish('report')
            summary = attempt('report', ROOT/'report/complete.json', ['python3', '-B', '-m', ENTRY, 'report'])
            atomic_json(final, dict(passed=True, files=summary['files'], config_sha256=sha_file(cfg_path),
                owner_sha256=sha_file(ROOT/'owners/paired67.json'), budget=budget()))
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('run', 'worker', 'contract', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.phase == 'worker':
        parser.error('worker requires --job') if args.job is None else worker(args.job)
    elif args.phase == 'report':
        from .paired67_report import report
        report(ROOT, budget)
    elif args.phase == 'status':
        for path in (ROOT/'status.json', ROOT/'run/progress.json'):
            if path.exists():
                print(path.read_text())
    else:
        globals()[args.phase]()


if __name__ == '__main__':
    main()
