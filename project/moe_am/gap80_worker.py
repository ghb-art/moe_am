"""Single guarded no-reuse local arm for the fixed 80-request H2D gap diagnostic."""
import argparse
from collections import deque
from contextlib import ExitStack, nullcontext
import csv
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .paper_baselines1600 import require

TOTAL = 80
BLOCK = 5
RUN_ID = 'gap_diagnostic'
WARM_REFERENCE = Path('/opt/moe/data/results/deepseek_wildchat_cache_followup_v1')


def checkpoint_boundary(position, total):
    return total == TOTAL and type(position) is int and 0 < position <= total and position % BLOCK == 0


def reference_predictions(rows, order):
    """The prior repeat80 stream has identical predictor/sequence but different weight residency."""
    name = 'timing_lru_local_r0'
    folder = WARM_REFERENCE / 'runs/timing/lru/local/r0'
    done = read_json(folder / 'complete.json')
    owner = read_json(WARM_REFERENCE / 'owners' / (name + '.json'))
    require(sha_file(folder / 'complete.json') == owner['sha256'] and done['passed']
            and done['order_sha256'] == order and done['coarse'] == 384 and done['fine'] == 64
            and done['attention_percent'] == 40, 'Reference repeat80 predictor settings or order changed')
    table = folder / 'requests.csv'
    require(sha_file(table) == done['files']['requests.csv'], 'Reference predictor output changed')
    with table.open(newline='', encoding='utf8') as fh:
        sealed = list(csv.DictReader(fh))
    require(len(rows) == len(sealed) == TOTAL and [r['id'] for r in sealed] == [r['id'] for r in rows],
            'Expected all 80 original requests in their original order')
    return {row['id']: row for row in sealed}


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    from paper80_optimization import core
    from paper80_v2 import batch, matcher, resident
    from . import (cache_followup_history as history, cache_followup_live as followup, gap80_analysis,
                   gap80_control as control, gap80_probe, paper1600_checkpoint as checkpoint,
                   paper1600_live, paper1600_model, paper1600_stream as stream,
                   paper1600_system_worker as system, paper_baselines1600 as baseline,
                   paper_baselines_cache as cache, paper_baselines_single as single,
                   paper_baselines_worker as parent, paper_wildchat_supervisor as supervisor)
    from .paper1600_system_worker import _atomic_bytes

    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(control.EXECUTION.resolve()),
            'Unowned experiment job')
    job = read_json(path)
    require((job['stage'], job['policy'], job['arm'], job['round']) == ('diagnose', 'none', 'local', 0),
            'Unexpected diagnostic arm')
    config_path = control.ROOT / 'config.json'
    cfg = read_json(config_path)
    require(sha_file(config_path) == job['config_sha256'] and digest(cfg) == job['binding'],
            'Diagnostic configuration changed')
    require(sha_file(baseline.ROOT / 'config.json') == cfg['baseline_config_sha256']
            and all(sha_file(control.PROJECT / rel) == sha for rel, sha in cfg['sources'].items()),
            'Scientific source or baseline configuration changed')
    current = read_json(baseline.ROOT / 'config.json')
    require(current['sources'] == baseline.manifest(), 'Original baseline scientific sources changed')
    h = current['history']
    require((h['coarse'], h['fine'], h['attention_percent']) == (384, 64, 40)
            and current['prefetch_inflight'] == 1 and current['common_slots'] == 895,
            'Wrong reference predictor geometry or transfer policy')
    output = control.ROOT / 'diagnostic'
    require(not (output / 'complete.json').exists(), 'Already committed diagnostic')
    lease = job['lease_path']

    def guard():
        check_lease(lease)

    guard()
    torch.set_num_threads(1)
    source, inputs = followup.original_inputs('local', RUN_ID, lease)
    rows, meta, _, order = inputs
    expected = reference_predictions(rows, order)
    observed = deque()
    ctx_handle = {}
    original_stream, original_build = stream.run, paper1600_model.build
    short_run = True

    def build(*args, **kwargs):
        values = original_build(*args, **kwargs)
        ctx_handle['ctx'] = values[0]
        values[-1].update(method='local', common_cache='none', diagnostic=True,
                          max_prefetch_inflight=1, history_capacity=[384, 64], attention_percent=40)
        return values

    def dispatch(ctx, layout, plan, cap, move, monitor, record, metadata, *, arm, maximum, **kwargs):
        require(arm == 'local', 'Diagnostic must run our local predictor')
        maximum = 9 if short_run else maximum
        with cache.decode_boundaries(ctx, expire=True) as boundaries:
            with nullcontext() if short_run else gap80_probe.capture(ctx, record['id']) as probe:
                result = followup.local_request(ctx, layout, plan, cap, move, monitor, record,
                                                metadata, maximum, ctx_handle['runner'])
            result['reuse_lifetime_checks'] = boundaries(result['decode_steps'])
            if not short_run:
                result['_gap_trace'] = probe.resolve(result, record['expert_ids'])
        steps = result['decode_steps']
        require(result['generated_token_ids'] == metadata['generated_token_ids'][:maximum]
                and steps == len(result['generated_token_ids']) - 1, 'Unexpected greedy generation')
        native_sha = hashlib.sha256(record['expert_ids'][:steps].cpu().numpy().astype('<i8', copy=False)
                                    .tobytes()).hexdigest()
        require(result['native_expert_sha256'] == native_sha, 'Real native expert decisions changed')
        if not short_run:
            ref = expected[record['id']]
            require(result['stop_reason'] == metadata['stop_reason'] == ref['stop_reason']
                    and result['decode_steps'] == int(ref['decode_steps'])
                    and followup._checked_predictions(result, True) == ref['prediction_sha256'],
                    'Diagnostic changed native termination or local predictions')
        return result

    def write_result(folder, index, row, result, *, native_events, budget):
        base = f'requests/{index:04}'
        steps, payload = result['decode_steps'], result.pop('_gap_trace')
        require(len(native_events) == 26 * steps, 'Reference target coverage differs')
        analysis = gap80_analysis.summarize_request(payload)
        trace = gzip.compress(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode(),
                              compresslevel=1, mtime=0)
        budget(len(trace) + (256 << 10))
        directory = folder / base
        _atomic_bytes(directory / 'timeline.json.gz', trace)
        summary = dict(index=index, request_id=row['id'], category=row['category'], decode_steps=steps,
                       analysis=analysis, stop_reason=result['stop_reason'], native_sha256=result['native_expert_sha256'],
                       prediction_sha256=expected[row['id']]['prediction_sha256'],
                       generation_sha256=digest(result['generated_token_ids']),
                       sampled_peak_bytes=result['_paper_gpu_sample']['cumulative_device_peak_bytes'],
                       reuse_lifetime_checks=result['reuse_lifetime_checks'])
        atomic_json(directory / 'diagnostic.json', summary)
        return [base + '/diagnostic.json', base + '/timeline.json.gz']

    def stream_run(directory, sequence, *, arm, run_one, guard, **kwargs):
        nonlocal short_run
        ctx = ctx_handle['ctx']

        def counted(row, index):
            result = run_one(row, index)
            require(len(observed) == 1 and observed.popleft() in (0, 1),
                    'Real scheduler exceeded single-copy in-flight capacity')
            return result

        warm = counted(sequence[0], 0)
        require(warm['decode_steps'] == min(8, len(meta[sequence[0]['id']]['generated_token_ids']) - 1),
                'Unexpected warm-up decode count')
        del warm
        ctx.cpu_history.reset_stream()
        short_run = False
        kwargs['binding'].update(method='local', cache_mode='none', diagnostic_config_sha256=job['config_sha256'])

        def save(folder, end):
            return checkpoint.save(folder, ctx.cpu_history, None, stream_position=end, stream_total=TOTAL,
                                   random_state=None, budget=control.budget)

        def restore(folder, end):
            restored = checkpoint.restore(folder, ctx.cpu_history, None, observe=guard)
            require(restored['stream_position'] == end, 'Fine-history resume position changed')

        kwargs.update(save_checkpoint=save, restore_checkpoint=restore)
        with patch.object(stream, 'BLOCK_SIZE', BLOCK), patch.object(checkpoint, '_boundary', checkpoint_boundary):
            return original_stream(directory, sequence, arm=arm, run_one=counted, guard=guard, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(supervisor, 'budget', control.budget))
        stack.enter_context(patch.multiple(system, ROOT=control.ROOT, preflight=lambda _: inputs, _write_result=write_result))
        stack.enter_context(patch.object(paper1600_model, 'build', build))
        stack.enter_context(patch.object(stream, 'run', stream_run))
        stack.enter_context(cache.installed('none'))
        stack.enter_context(single.installed(observed))
        for component in (core, matcher):
            stack.enter_context(component.installed())
        stack.enter_context(parent._local_scheduler('none'))
        for component in (batch, resident):
            stack.enter_context(component.installed())
        stack.enter_context(history.installed(Path(h['bank_root']), 384, 64, 40, guard))
        ctx_handle['runner'] = resident._runner()
        stack.enter_context(patch.object(paper1600_live, 'run', dispatch))
        artifact = system.run(source, guard)

    guard()
    require(artifact['completed'] == TOTAL and artifact['blocks'] == TOTAL // BLOCK, 'Diagnostic stream incomplete')
    directory = control.ROOT / 'system/repeat80' / RUN_ID / 'local'
    ledger = {str(p.relative_to(directory)): sha_file(p) for p in sorted(directory.glob('block-*/commit.json'))}
    require(len(ledger) == TOTAL // BLOCK, 'Missing diagnostic block')
    setup = read_json(artifact['attempt_setup_path'])
    require(sha_file(artifact['attempt_setup_path']) == artifact['attempt_setup_sha256']
            and setup['allocation']['gpu_slot_count'] == 895 and setup['allocation']['resident_layers'] == []
            and setup['allocator_limit_bytes'] == 22_000_000_000 and setup['cuda_sample_target_bytes'] == 24_000_000_000,
            'Unexpected real model placement or budget')
    atomic_json(output / 'stream_response.json', artifact)
    atomic_json(output / 'complete.json', dict(passed=True, stage='diagnose', policy='none', arm='local',
                round=0, binding=job['binding'], completed=TOTAL, order_sha256=order, stream_path=str(directory),
                ledger=ledger, files={'stream_response.json': sha_file(output / 'stream_response.json')}))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=TOTAL, at=now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker',))
    parser.add_argument('--job', type=Path, required=True)
    worker(parser.parse_args().job)
