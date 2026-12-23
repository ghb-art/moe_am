"""Guarded CUDA contracts and paired DeepSeek comparison for cancellable prefetch."""

import argparse
from contextlib import nullcontext
import fcntl
from functools import lru_cache, partial
import os
from pathlib import Path
from statistics import fmean, median
import subprocess
from time import perf_counter_ns

from paper80_v2.resident import _derive

from . import cancellable_prefetch as cooperative, deepseek_shifted_handoff as handoff
from . import shifted_compact_13g as compact
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .grouped_budget_compare import verify_native
from .paper_wildchat_supervisor import budget as stream_budget


ROOT = compact.ROOT.with_name('deepseek_cancellable_prefetch_13g_v1')
EXECUTION = compact.EXECUTION.with_name(ROOT.name)
PTX = EXECUTION / 'cancellable_prefetch.ptx'
UNIT = 'moe-deepseek-cancellable-prefetch-13g-v1'
ENTRY = 'moe_am.cancellable_prefetch_experiment'
ARMS = ('dma', 'kernel')
METHOD = handoff.DEFAULT_PREFETCH
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
publish = handoff.prior.frozen.rebind(handoff.prior.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    old = compact.configuration()
    case = old['cases'][compact.LEGACY]
    review = read_json(handoff.PAPER_ROOT / 'inputs/frozen_evaluation.json')['streams']['repeat80']
    from .paper1600_system_worker import _read_rows
    categories = {row['id']: row['category'] for row in _read_rows(review['path'])}
    chosen = {}
    for rid in case['ids']:
        chosen.setdefault(categories[rid], rid)
    if len(chosen) != 8:
        raise ValueError('Expected one paired request in each of the eight categories')
    files = (Path(__file__), Path(cooperative.__file__), cooperative.SOURCE)
    return dict(old, sources={**old['sources'], **{p.name: sha_file(p) for p in files}},
                cases={arm: dict(case, ids=list(chosen.values())) for arm in ARMS},
                reference_ids=case['ids'], order=list(ARMS))


def prepare():
    compiler = '/usr/local/cuda/bin/nvcc'
    target = PTX.with_suffix('.pending')
    subprocess.run([compiler, '-O3', '-arch=compute_89', '--ptx', str(cooperative.SOURCE),
                    '-o', str(target)], check=True, env={**os.environ, 'TMPDIR': '/dev/shm'})
    target.replace(PTX)


@lru_cache(maxsize=1)
def model_worker():
    return _derive(handoff.worker, (
        ('    input_loader = original_inputs if is_24g else main_inputs',
         '    input_loader = original_inputs'),
        ("    row_index = {rid: i for i, rid in enumerate(case['ids'])}",
         "    row_index = {rid: i for i, rid in enumerate(cfg['reference_ids'])}"),
        ('    from .residual_history_early import fine_digest',
         '    from .shifted_compact_history import (fresh_predictor, load_banks,\n'
         '                                          retained_digest as fine_digest)'),
        ("            banks = stack.enter_context(load(cfg['predictor'], Path(MODEL_PATH), guard, budget,\n"
         "                                             rows, ('shifted',), check_rank=True))",
         "            source = load(cfg['predictor'], Path(MODEL_PATH), guard, budget,\n"
         "                          rows, ('shifted',), check_rank=True)\n"
         '            banks = stack.enter_context(load_banks(source, legacy_history))'),
        ("                predictor = prior.trial.shifted.predictor_for(banks['shifted'])",
         "                predictor = fresh_predictor(banks['shifted'])"),
        ('            buffers = None', '            copier = build_copier(torch, cfg) if case_name == "kernel" else None\n'
         '            buffers = None'),
        ("                with patch.object(SharedDuringCopies, '_decode', common_decode):",
         "                scope = request_transport(ctx, torch, copier) if copier else nullcontext(None)\n"
         "                with patch.object(SharedDuringCopies, '_decode', common_decode), scope as copy_request:"),
        ('                item = summarize(row, result, method)',
         '                item = summarize_case(row, result, method, predictor, row_index[rid], smoke)\n'
         '                if copy_request is not None:\n'
         "                    item['cancellable_prefetch'] = copy_request.accounting()"),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, request_transport=cooperative.request_transport,
       build_copier=build_copier, nullcontext=nullcontext, legacy_history=compact.LEGACY,
       summarize_case=compact.summarize_case)


def build_copier(torch, cfg):
    if sha_file(PTX) != cfg['ptx_sha256']:
        raise ValueError('The compiled CUDA kernel has changed')
    torch.cuda.current_stream()
    return cooperative.Copier(PTX)


def probe(job, cfg):
    import torch

    guard = partial(check_lease, job['lease_path'])
    torch.set_num_threads(1)
    copier = build_copier(torch, cfg)
    sizes = (11 << 19, 11 << 18)
    sources = tuple(torch.randn(size, dtype=torch.bfloat16).pin_memory() for size in sizes)
    targets = tuple(torch.empty_like(source, device='cuda') for source in sources)
    byte_count = sum(t.nbytes for t in sources)
    stream, signal = torch.cuda.Stream(), torch.cuda.Stream()

    def transfer(delay=None, *, before=False, dma=False):
        guard()
        with torch.cuda.stream(stream):
            control = torch.zeros(1 + cooperative.BLOCKS, device='cuda', dtype=torch.int32)
            ready, start, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            ready.record(stream)
            if before:
                copier.stop(control, stream)
            start.record(stream)
            if dma:
                for source, target in zip(sources, targets, strict=True):
                    target.copy_(source, non_blocking=True)
            else:
                copier.copy(sources, targets, control, stream)
            end.record(stream)
        marked = None
        if delay is not None:
            start.synchronize()
            until = perf_counter_ns() + delay
            while perf_counter_ns() < until:
                pass
            signal.wait_event(ready)
            copier.stop(control, signal)
            marked = torch.cuda.Event(enable_timing=True)
            marked.record(signal)
        end.synchronize()
        if marked is not None:
            marked.synchronize()
        actual = byte_count if dma else sum(control.cpu().tolist()[1:])
        return dict(bytes=actual, copy_ms=start.elapsed_time(end),
                    stop_to_end_ms=None if marked is None else marked.elapsed_time(end))

    transfer()
    whole = [transfer() for _ in range(7)]
    if any(row['bytes'] != byte_count for row in whole) or not all(
            torch.equal(source, target.cpu()) for source, target in zip(sources, targets, strict=True)):
        raise RuntimeError('Full-copy weight bytes differed')
    dma = [transfer(dma=True) for _ in range(7)]
    for target in targets:
        target.zero_()
    torch.cuda.synchronize()
    if transfer(before=True)['bytes'] != 0 or any(target.count_nonzero().item() for target in targets):
        raise RuntimeError('A cancelled queued kernel wrote data')
    full_ms = median(row['copy_ms'] for row in whole)
    attempts = [transfer(round(full_ms * 1e6 * fraction)) for fraction in (.015, .05, .15, .35) for _ in range(3)]
    partials = [row for row in attempts if 0 < row['bytes'] < byte_count]
    if not partials:
        raise RuntimeError('No verified cancellation after at least one write and before the full payload')
    replacement = tuple(-source for source in sources)
    with torch.cuda.stream(stream):
        for source, target in zip(replacement, targets, strict=True):
            target.copy_(source)
    stream.synchronize()
    if not all(torch.equal(source, target.cpu()) for source, target in zip(replacement, targets, strict=True)):
        raise RuntimeError('A cancelled copy corrupted the reused slot')
    torch.cuda.synchronize()
    atomic_json(ROOT / 'probe.json', dict(passed=True, gpu=torch.cuda.get_device_name(),
        payload_bytes=byte_count, median_kernel_ms=full_ms, median_dma_ms=median(row['copy_ms'] for row in dma),
        stopped_mid_copy=len(partials), minimum_partial_bytes=min(row['bytes'] for row in partials),
        overwritten_exact=True, attempts=attempts,
        **{k: job[k] for k in ('arm', 'stage', 'policy', 'round', 'binding')}))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=1, at=now()))


def worker(path):
    job, cfg = read_json(path), read_json(ROOT / 'config.json')
    if job['binding'] != digest(cfg):
        raise ValueError('Unexpected experiment identity')
    if job['arm'] == 'probe':
        probe(job, cfg)
    else:
        model_worker()(path)


def summarize(cfg):
    read = handoff.prior.frozen.rebind(handoff.compiled_rows, ROOT=ROOT)
    pairs = [read(arm, cfg['cases'][arm], METHOD)[0] for arm in ARMS]
    for baseline, treatment in zip(*pairs, strict=True):
        verify_native(baseline, treatment)
        for key in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
            if baseline[key] != treatment[key]:
                raise RuntimeError(f'Experiment changed scientific result: {key}')
    counts = [row['cancellable_prefetch'] for row in pairs[1]]
    metrics = {arm: dict(
        mean_request_ms=fmean(row['request_ms'] for row in rows),
        mean_decode_ms_per_token=fmean(row['decode_ms_per_token'] for row in rows if row['decode_steps']))
        for arm, rows in zip(ARMS, pairs, strict=True)}
    result = dict(passed=True, requests=len(counts), native_outputs_equal=True, metrics=metrics,
                  totals={key: sum(row[key] for row in counts) for key in counts[0]})
    atomic_json(ROOT / 'result.json', result)
    return result


def launch():
    return [f'--unit={UNIT}' if value.startswith('--unit=') else ENTRY if value == compact.ENTRY else value
            for value in compact.launch()]


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget(8 << 20)
        path = ROOT / 'config.json'
        try:
            cfg = configuration()
            model_worker()
            if not PTX.is_file():
                prepare()
            cfg['ptx_sha256'] = sha_file(PTX)
            if path.exists() and read_json(path) != cfg:
                raise ValueError('Experiment inputs or build changed')
            atomic_json(path, cfg)
            binding = digest(cfg)
            for arm in ('probe', *ARMS):
                stage = 'cancellable-prefetch-' + arm
                proof = ROOT / 'probe.json' if arm == 'probe' else ROOT / arm / METHOD / 'measurement.json'
                job = dict(stage=stage, arm=arm if arm == 'probe' else METHOD,
                           trial=arm, policy='lru', round=0, binding=binding)
                publish('waiting_for_idle_gpu', case=arm)
                run_stage(stage, proof, None, gpu=True, job=job)
            publish('complete', **summarize(cfg))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    else:
        worker(args.job)
