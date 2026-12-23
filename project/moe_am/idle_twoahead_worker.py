"""Measure one full warm-cache stream with the existing WildChat model worker."""

import argparse
import csv
from collections import deque
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import time
from unittest.mock import patch

from . import cache_followup_live as base, idle_twoahead as control
from .common import atomic_json, check_lease, digest, now, read_json, sha_file


def early_fields(events, labels, schedule):
    semantic = ('step', 'target', 'candidate', 'candidate_source', 'candidate_generation',
                'candidate_publish_seq', 'legal_publish_cutoff', 'ranked_ids', 'fallback_reason')
    valid = [event for event in events if event['ranked_ids']]
    counts = schedule['counts'] if schedule is not None else {}
    return dict(
        twoahead_prediction_sha256=base.fingerprint([[event[name] for name in semantic]
                                                      for event in events]) if events else '',
        twoahead_core_ns=sum(e['core_ns'] for e in events), twoahead_attempts=len(events),
        twoahead_valid=len(valid), twoahead_started=counts.get('started', 0),
        twoahead_scheduler_counts=json.dumps(counts, sort_keys=True, separators=(',', ':')),
        twoahead_scheduler_retries=json.dumps(schedule['retry_counts'] if schedule is not None else {},
                                              sort_keys=True, separators=(',', ':')),
        twoahead_top1_hits=sum(e['ranked_ids'][0] in labels[e['step']][e['target'] - 1] for e in valid),
        twoahead_top6_hits=sum(len(set(e['ranked_ids']) & set(labels[e['step']][e['target'] - 1]))
                              for e in valid),
    )


def request_row(index, row, result, observed, phase, reference, layer_rows):
    from .paper1600_system_worker import _layer_summary

    local = bool(reference['prediction_sha256'])
    normal_sha = base._checked_predictions(result, local)
    inflight = observed.popleft() if local else 0
    base.require(not observed and inflight in (0, 1), 'Single in-flight limit was exceeded')
    layers = _layer_summary(result, result['_paper_core_timing'])

    def total(key):
        return sum(values[key] for values in layers.values())

    sample = result['_paper_gpu_sample']['cumulative_device_peak_bytes']
    base.require(sample <= 24_000_000_000, 'GPU sample exceeded 24 GB')
    diagnostic = result.get('_diagnostic')
    if diagnostic is not None:
        layer_rows.extend(dict(index=index, id=row['id'], layer=layer, **metrics)
                          for layer, metrics in sorted(diagnostic.items()))
    demand = total('demand_copies')
    prefetch = total('prefetch_copies')
    actual = dict(index=index, id=row['id'], category=row['category'], decode_steps=result['decode_steps'],
                  request_ms=result['request_ms'], decode_ms=result['decode_ms'], prefill_ms=result['prefill_ms'],
                  text_ready_ms=result['text_ready_ms'], tail_drain_ms=result['tail_drain_ms'],
                  decode_demand_copies=demand, decode_prefetch_copies=prefetch,
                  decode_transfer_bytes=(demand + prefetch) * 17_301_504,
                  decode_acquire_cpu_ms=total('demand_acquire_wall_ns') / 1e6,
                  decode_wait_ms=(sum(v['wait_bracket_ms'] for v in diagnostic.values())
                                  if diagnostic is not None else None),
                  copy_stream_ms=total('copy_stream_ms'), prediction_core_ns=total('prediction_core_ns'),
                  predictions=total('predictions'), enqueue_to_id_ns=total('enqueue_to_ready_ns'),
                  inflight_max=max(inflight, int(result['_early']['twoahead_started'] > 0)),
                  device_sample_peak=sample,
                  gpu_allocated_bytes=result['gpu_allocated_bytes'], gpu_reserved_bytes=result['gpu_reserved_bytes'],
                  cpu_rss_bytes=result['_paper_cpu_memory']['rss_bytes'],
                  native_expert_sha256=result['native_expert_sha256'],
                  generated_sha256=base.fingerprint(result['generated_token_ids']),
                  stop_reason=result['stop_reason'], prediction_sha256=normal_sha, **result['_early'])
    for key in ('id', 'category', 'decode_steps', 'native_expert_sha256', 'generated_sha256',
                'stop_reason', 'prediction_sha256'):
        base.require(str(actual[key]) == reference[key], f'{phase}: sealed {key} differs at request {index}')
    base.require(0 <= actual['twoahead_started'] <= prefetch, 'An early copy is missing from the physical ledger')
    return actual


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch
    from paper80_optimization import core, live
    from paper80_v2 import batch, matcher, resident
    from paper80_single_inflight import policy as single
    from . import (cache_followup_history as history, idle_twoahead_diagnose as diagnose,
                   idle_twoahead_predict as predictor, idle_twoahead_schedule as scheduler,
                   paper1600_live, paper1600_model, paper1600_stream, paper1600_system_worker as system,
                   paper_wildchat_supervisor as limits)

    base.require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(control.EXECUTION),
                 'Unowned experiment job')
    job = read_json(path)
    phase, arm, round_no = (job['stage'], job['arm'], job['round'])
    cfg_path = control.ROOT / 'config.json'
    cfg = read_json(cfg_path)
    base.require((phase, arm, round_no) in control.schedule() and job['policy'] == 'lru' and
                 job['binding'] == digest(cfg) and job['config_sha256'] == sha_file(cfg_path) and
                 all(sha_file(control.PROJECT / name) == identity for name, identity in cfg['sources'].items()),
                 'Experiment job or source configuration changed')
    out = control.cell(phase, arm, round_no)
    base.require(str(out) == job['output'] and out.resolve() == out and not (out / 'complete.json').exists(),
                 'Wrong worker output or completed cell')
    out.mkdir(parents=True, exist_ok=True)
    old_budget = limits.budget

    def budget(extra=0):
        return old_budget(extra, root=control.ROOT, execution=control.EXECUTION)

    def guard():
        check_lease(job['lease_path'])

    guard()
    budget(8 << 20)
    torch.set_num_threads(1)
    local, more = arm != 'A', arm in ('C', 'D')
    mode = 'local' if local else 'demand'
    run_id = f'idle2_{phase}_{arm.lower()}_r{round_no}'
    source, inputs = base.original_inputs(mode, run_id, job['lease_path'])
    rows, metadata, _, order = inputs
    base.require(len(rows) == 80 and order == cfg['order_sha256'], 'Sealed 80-request order changed')
    ref_stage = 'smoke' if phase == 'smoke' else 'timing'
    ref_folder = Path(cfg['reference_root']) / 'runs' / ref_stage / 'lru' / mode / 'r0'
    receipt = read_json(ref_folder / 'complete.json')
    control.baseline.checked_outputs(ref_folder, receipt['files'])
    with (ref_folder / 'requests.csv').open(newline='') as stream:
        references = list(csv.DictReader(stream))
    base.require([r['id'] for r in references] == [r['id'] for r in rows[:len(references)]],
                 'Request reference order differs')

    observed, measured, layer_rows = deque(), [], []
    handles, wall = {}, {}
    warming = True
    model_build, demand_run = paper1600_model.build, paper1600_live.run

    def build(*args, **kwargs):
        values = model_build(*args, **kwargs)
        ctx, setup = values[0], values[-1]
        handles['ctx'] = ctx
        base.require(ctx.expert_slot_engine.slot_count == cfg['slots'] and
                     values[2].cache_payload_bytes == 15_484_846_080 and
                     values[3].total_process_target_bytes == cfg['sample_bytes'] and
                     values[3].allocator_limit_bytes == cfg['allocator_bytes'], 'Physical GPU layout changed')
        if local:
            active = ctx.cpu_history
            base.require(len(active.coordinates) == cfg['coarse'] and active.state.capacity == cfg['fine'] and
                         active.bindings['attention_percent'] == cfg['attention_percent'], 'Prediction history changed')
        setup.update(expert_cache_policy='lru', warm_across_requests=True, experiment_arm=arm,
                     max_prefetch_inflight=int(local), history_capacity=[cfg['coarse'], cfg['fine']],
                     attention_percent=cfg['attention_percent'])
        return values

    def dispatch(ctx, layout, plan, cap, move, monitor, record, meta, *, arm, maximum, reference, audit):
        base.require(arm == mode and not audit, 'Unexpected system worker mode')
        maximum = 9 if warming or phase == 'smoke' else 65
        diagnostic = phase == 'diagnose' and not warming
        label_rows = record['expert_ids'].tolist() if more or diagnostic else None
        with ExitStack() as scopes:
            obs = scopes.enter_context(diagnose.capture(ctx, record['id'], label_rows, arm=job['arm'])) if diagnostic else None
            hints = scopes.enter_context(scheduler.installed(enabled=True, diagnostic=diagnostic)) if job['arm'] == 'D' else None
            preview_events = []

            def publish(event):
                if hints is not None:
                    hints.offer(event['step'], event['target'], event['ranked_ids'], id_ready_ns=event['ready_ns'],
                                prediction_started_ns=event['started_ns'], request_id=event['request_id'],
                                fallback_reason=event['fallback_reason'])

            if local:
                with predictor.installed(ctx, publish) if more else nullcontext() as previews:
                    result = base.local_request(ctx, layout, plan, cap, move, monitor, record, meta,
                                                maximum, handles['runner'])
                    if previews is not None:
                        previews.verify(result['decode_steps'])
                        preview_events = previews.events
            else:
                result = demand_run(ctx, layout, plan, cap, move, monitor, record, meta, arm=mode,
                                    maximum=maximum, reference=None, audit=False)
        hint_summary = hints.summary() if hints is not None else None
        result['_early'] = early_fields(preview_events, label_rows, hint_summary)
        if obs is not None:
            result['_diagnostic'] = obs.resolve(result, hint_summary)
        return result

    def stream_run(_directory, seq, *, arm, run_one, guard, **_kwargs):
        nonlocal warming
        ctx = handles['ctx']
        warm_start = time.perf_counter()
        warm = run_one(seq[0], 0)
        base.require(warm['decode_steps'] == min(8, max(0, len(metadata[seq[0]['id']]['generated_token_ids']) - 1)),
                     'Real warmup length changed')
        if local:
            base.require(len(observed) == 1 and observed.popleft() in (0, 1), 'Warmup priority limit changed')
            ctx.cpu_history.reset_stream()
        ctx.expert_slot_engine.reset_stream()
        del warm
        warming = False
        wall['warmup_and_reset_ms'] = (time.perf_counter() - warm_start) * 1000
        selected = seq[:2] if phase == 'smoke' else seq
        started = time.perf_counter()
        for index, row in enumerate(selected):
            guard()
            result = run_one(row, index)
            measured.append(request_row(index, row, result, observed, phase, references[index], layer_rows))
            del result
            done = index + 1
            if done % 5 == 0 or done == len(selected):
                atomic_json(out / 'progress.json', dict(completed=done, total=len(selected), updated=now()))
        wall['continuous_ms'] = (time.perf_counter() - started) * 1000
        return dict(completed=len(selected), arm=arm)

    init_start = time.perf_counter()
    with ExitStack() as scopes:
        scopes.enter_context(patch.object(limits, 'budget', budget))
        scopes.enter_context(patch.multiple(system, ROOT=control.ROOT, preflight=lambda _: inputs))
        scopes.enter_context(patch.object(paper1600_model, 'build', build))
        scopes.enter_context(patch.object(paper1600_stream, 'run', stream_run))
        if local:
            for component in (core, matcher, live, batch, resident):
                scopes.enter_context(component.installed())
            scopes.enter_context(single.installed(observed))
            scopes.enter_context(history.installed(Path(cfg['bank_root']), cfg['coarse'], cfg['fine'],
                                                   cfg['attention_percent'], guard))
            handles['runner'] = resident._runner()
        scopes.enter_context(patch.object(paper1600_live, 'run', dispatch))
        artifact = system.run(source, guard)

    torch.cuda.synchronize()
    guard()
    setup_path = Path(artifact['attempt_setup_path'])
    setup = read_json(setup_path)
    base.require(setup['allocation']['gpu_slot_count'] == 895 and setup['allocation']['resident_layers'] == [1],
                 'First routed layer is not resident in the actual layout')
    base.require(len(measured) == (2 if phase == 'smoke' else 80), 'Missing measured requests')
    wall['worker_wall_ms'] = (time.perf_counter() - init_start) * 1000
    budget(8 << 20)
    base.write_csv(out / 'requests.csv', measured)
    files = {'requests.csv': sha_file(out / 'requests.csv')}
    if layer_rows:
        base.write_csv(out / 'layers.csv', layer_rows)
        files['layers.csv'] = sha_file(out / 'layers.csv')
    atomic_json(out / 'complete.json', dict(passed=True, stage=phase, policy='lru', arm=arm, round=round_no,
                rows=len(measured), binding=job['binding'], files=files, order_sha256=order,
                setup_path=str(setup_path), setup_sha256=sha_file(setup_path), wall=wall,
                worker_cleanup_seconds=artifact['resource_cleanup_wall_seconds']))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=len(measured), at=now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker',))
    parser.add_argument('--job', type=Path, required=True)
    worker(parser.parse_args().job)
