"""Real DeepSeek decode using the upstream MoE-Infinity demand LRU policy."""
import csv
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter
from unittest.mock import patch

from .cache_followup_live import fingerprint, original_inputs, require, write_csv
from .common import atomic_json, digest, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_official_infinity_lru80_v1/gpu_policy')
REFERENCE = ROOT.parent.parent / 'deepseek_wildchat_paired67_v1'
EXEC = Path('/opt/moe/data/execution/deepseek_official_infinity_lru80_v1')
STAGE = ROOT/'run'
IDS = ('id', 'index', 'category', 'input_count', 'decode_steps', 'stop_reason',
       'generated_sha256', 'native_expert_sha256')
POLICY = ('official_admits', 'official_touches', 'official_victims')


def _references():
    folder = REFERENCE/'run'
    files = read_json(folder/'complete.json')['files']
    tables = {}
    for phase, size in (('smoke', 2), ('warmup', 1), ('timing', 80)):
        name = phase+'.csv'
        require(sha_file(folder/name) == files[name], 'Changed paired67 reference '+name)
        with (folder/name).open(newline='') as f:
            values = list(csv.DictReader(f))
        expected = {(a, i) for a in ('lru', 'paired67') for i in range(size)}
        table = {(v['method'], int(v['index'])): v for v in values}
        require(len(values) == len(expected) and set(table) == expected, 'Incomplete paired67 '+phase)
        tables[phase] = table
    return tables


def _check_native(item, expected):
    require(all(str(item[k]) == str(expected[k]) for k in IDS),
            'Reference native generation, stopping or route mismatch for '+item['id'])


def _row(raw, index, entry):
    copies = raw['transfers']
    counts = Counter(c['phase'] for c in copies)
    require(set(counts) <= {'prefill', 'decode'} and all(c['kind'] == 'demand' for c in copies)
            and not raw['prediction_events'] and not raw.get('gate_events'),
            'Unexpected demand-only request evidence')
    stats = {k: raw['cache_stats'][k] for k in POLICY}
    require(stats['official_admits'] == len(copies) and stats['official_touches'] >= len(copies),
            'Official cache did not account for native demand accesses')
    peak = raw['_paper_gpu_sample']['cumulative_device_peak_bytes']
    require(0 < peak <= 24_000_000_000, 'Exceeded the 24GB sampled limit')
    steps = raw['decode_steps']
    return dict(index=index, id=entry['id'], category=entry['category'],
                input_count=len(entry['input_ids']), decode_steps=steps, stop_reason=raw['stop_reason'],
                generated_sha256=fingerprint(raw['generated_token_ids']),
                native_expert_sha256=raw['native_expert_sha256'], method='official_global_lru',
                request_ms=raw['request_ms'], decode_ms=raw['decode_ms'],
                decode_ms_per_token=raw['decode_ms']/steps if steps else None,
                prefill_ms=raw['prefill_ms'], text_ready_ms=raw['text_ready_ms'], tail_drain_ms=raw['tail_drain_ms'],
                decode_demand_copies=counts['decode'], decode_prefetch_copies=0, prefill_copies=counts['prefill'],
                decode_transfer_bytes=counts['decode']*17_301_504,
                demand_h2d_ms=sum(c['gpu_stream_ms'] for c in copies if c['phase'] == 'decode'),
                device_sample_peak=peak, gpu_peak_allocated_bytes=raw['gpu_peak_allocated_bytes'],
                gpu_peak_reserved_bytes=raw['gpu_peak_reserved_bytes'], **stats, **raw['_paper_cpu_memory'])


def _historical(rows, references):
    pairs = {}
    for name in ('lru', 'paired67'):
        previous = [references[name, v['index']] for v in rows]
        result = {}
        for field in ('request_ms', 'decode_ms_per_token', 'decode_demand_copies'):
            by_category = {}
            for new, old in zip(rows, previous):
                if field == 'decode_ms_per_token':
                    if not new['decode_steps']:
                        continue
                    value = float(old['decode_ms']) / int(old['decode_steps'])
                else:
                    value = float(old[field])
                by_category.setdefault(new['category'], []).append(new[field]-value)
            groups = list(by_category.values())
            rng = Random(17)
            sampled = sorted(fmean(fmean(rng.choices(g, k=len(g))) for g in groups) for _ in range(2000))
            result[field] = dict(delta=fmean(fmean(g) for g in groups),
                                 ci95=[sampled[49], sampled[1949]])
        pairs[name] = result
    return pairs


def worker(job, guard):
    """Run inside an admitted single-GPU process; supervisor owns release and completion hint."""
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    from . import paired67, paper1600_cache, paper1600_live, paper1600_model, paper1600_sealed_bank
    from . import paper1600_stream, paper1600_system_worker as system, paper_wildchat_supervisor
    from . import warm_block_native_ids
    from .infinity_policy_slots import installed

    torch.set_num_threads(1)
    guard()
    begin = perf_counter()
    source, inputs = original_inputs('demand', 'infinity_lru_'+job['attempt_nonce'][:12], job['lease_path'])
    rows, _, _, order = inputs
    cfg = read_json(REFERENCE/'config.json')
    require(order == cfg['order_sha256'] and [r['id'] for r in rows] == cfg['full_ids'],
            'WildChat80 input or order changed')
    ref = _references()
    binding = digest(dict(order=order, identity=job.get('identity'), reference=sha_file(REFERENCE/'run/complete.json'),
                          worker=sha_file(__file__), policy=sha_file(Path(__file__).with_name('infinity_policy_slots.py'))))
    STAGE.mkdir(parents=True, exist_ok=True)

    def budget(extra=0):
        used = paired67.previous.retained.single.previous.disk_budget(extra, root=ROOT.parent, execution=EXEC)
        require(used['new_bytes']+extra <= 128 << 20, 'New experiment artifacts exceed 128 MiB')
        return used

    state = {}
    old_build, old_request = paper1600_model.build, paper1600_live.run

    def build(*args, **kwargs):
        assembled = old_build(*args, **kwargs)
        ctx, _, plan, cap, _, _, _, setup = assembled
        require(ctx.expert_slot_engine.slot_count == 895 and plan.cache_payload_bytes == 15_484_846_080
                and setup['allocation']['resident_layers'] == [] and cap.allocator_limit_bytes == 22_000_000_000,
                'Unexpected device placement or allocator budget')
        require(ctx.cpu_history is None, 'Demand-only model created a predictor')
        setup.update(resident_layers=[], cold_expert_start_each_request=True, dataset='fixed WildChat80',
                     expert_eviction_policy='official MoE-Infinity global LRUPolicy, all 895 slots')
        return assembled

    def dispatch(ctx, *args, arm, maximum, reference, audit):
        require(arm == 'demand', 'Only the demand policy is permitted')
        with state['ids'].install_capture():
            return old_request(ctx, *args, arm=arm, maximum=9 if state['short'] else maximum,
                               reference=None, audit=False)

    def stream(_folder, seq, *, arm, run_one, guard, **_):
        tables = {}
        formal_seconds = 0
        new_timing = 0
        for phase, indices in (('smoke', range(2)), ('warmup', range(1)), ('timing', range(80))):
            measurements = []
            start = perf_counter()
            state['short'] = phase != 'timing'
            for index in indices:
                guard()
                path = STAGE/'receipts'/phase/f'{index:03d}.json'
                if phase == 'timing' and path.exists():
                    saved = read_json(path)
                    require(saved['binding'] == binding and saved['sha256'] == digest(saved['row']),
                            'Resume receipt identity mismatch')
                    item = saved['row']
                else:
                    with warm_block_native_ids.dispatch(reuse=True) as ids:
                        state['ids'] = ids
                        raw = run_one(seq[index], index)
                    item = _row(raw, index, seq[index])
                    del raw
                    _check_native(item, ref[phase]['lru', index])
                    budget(16 << 10)
                    atomic_json(path, dict(binding=binding, row=item, sha256=digest(item),
                                           attempt=job['attempt_nonce']))
                    new_timing += phase == 'timing'
                _check_native(item, ref[phase]['lru', index])
                if state['short']:
                    require(item['decode_steps'] == 8, 'Insufficient warm/smoke native coverage')
                measurements.append(item)
                atomic_json(STAGE/'progress.json', dict(phase=phase, completed=len(measurements),
                            total=len(indices), attempt=job['attempt_nonce'], at=now()))
            if phase == 'timing':
                formal_seconds = perf_counter()-start
            write_csv(STAGE/(phase+'.csv'), measurements)
            tables[phase] = measurements
        state['timing'] = tables['timing']
        return dict(completed=80, new_formal_requests=new_timing,
                    timing_wall_seconds_this_attempt=formal_seconds, arm='demand')

    with ExitStack() as patches:
        patches.enter_context(patch.object(paper_wildchat_supervisor, 'budget', budget))
        patches.enter_context(patch.multiple(system, ROOT=ROOT, preflight=lambda _: inputs))
        patches.enter_context(patch.object(paper1600_cache, 'installed', installed))
        patches.enter_context(patch.object(paper1600_model, 'build', build))
        patches.enter_context(patch.object(paper1600_live, 'run', dispatch))
        patches.enter_context(patch.object(paper1600_stream, 'run', stream))
        # A demand-only assembly ignores the lookup bank. Keep only the checked immutable input references.
        patches.enter_context(patch.object(paper1600_sealed_bank, 'load_banks',
            lambda **_: nullcontext(({'candidate': (None, None, None)}, None, None, None, None))))
        status = system.run(source, guard)
    timing = state['timing']
    budget()
    return _finish(timing, ref, binding, order, status, perf_counter()-begin)


def _finish(timing, ref, binding, order, status, elapsed, recovery=None):
    require(status['completed'] == len(timing) == 80 and status['order_sha256'] == order,
            'Measured stream count or ordering differs')
    require(sum(v['official_victims'] for v in timing) > 0, 'No official eviction was exercised')
    result = dict(passed=True, rows=len(timing), binding=binding, native_checks_passed=True,
        method='MoE-Infinity official C++ LRU policy plus project DeepSeek runtime', prefill='native, initially empty',
        slots=895, sample_target_bytes=24_000_000_000, allocator_limit_bytes=22_000_000_000,
        request_ms=fmean(v['request_ms'] for v in timing),
        decode_ms_per_token=fmean(v['decode_ms_per_token'] for v in timing if v['decode_steps']),
        decode_demand_copies=fmean(v['decode_demand_copies'] for v in timing),
        decode_prefetch_copies=0, device_sample_peak=max(v['device_sample_peak'] for v in timing),
        paired_separate_run_comparison=_historical(timing, ref['timing']),
        files={p.name: sha_file(p) for p in (STAGE/'smoke.csv', STAGE/'warmup.csv', STAGE/'timing.csv')},
        elapsed_this_attempt_seconds=elapsed, summary_recovery=recovery, **status)
    atomic_json(STAGE/'complete.json', result)
    return result


def recover(job_path, attempt):
    """Seal existing measurements after a post-cleanup report failure, without importing Torch."""
    job_path, attempt = Path(job_path), Path(attempt)
    saved = ROOT/'recovery/original_infinity_policy_trial.py'
    job, cfg = read_json(job_path), read_json(ROOT.parent/'policy_config.json')
    terminal = read_json(attempt/'terminal.json')
    require(terminal['Status'] == 'exited' and terminal['Pid'] == 0 and terminal['ExitCode'] == 1
            and not terminal['OOMKilled'] and not terminal['Running']
            and "TypeError: dict() got multiple values for keyword argument 'order_sha256'"
                in (attempt/'worker.log').read_text(),
            'Expected post-cleanup report error absent; verify worker termination')
    code = cfg['source']
    require(digest(cfg) == job['binding'] and sha_file(saved) == code['infinity_policy_trial.py']
            and sha_file(Path(__file__).with_name('infinity_policy_slots.py')) == code['infinity_policy_slots.py'],
            'Source identity no longer matches the measured GPU trial')
    ref = _references()
    order = read_json(REFERENCE/'config.json')['order_sha256']
    binding = digest(dict(order=order, identity=job['identity'], reference=sha_file(REFERENCE/'run/complete.json'),
                          worker=sha_file(saved), policy=code['infinity_policy_slots.py']))
    verified = {}
    for phase, count in (('smoke', 2), ('warmup', 1), ('timing', 80)):
        with (STAGE/(phase+'.csv')).open(newline='') as f:
            csv_rows = list(csv.DictReader(f))
        files = sorted((STAGE/'receipts'/phase).glob('*.json'))
        require(len(files) == len(csv_rows) == count, 'Missing per-request receipt in '+phase)
        for index, (path, tab) in enumerate(zip(files, csv_rows)):
            receipt = read_json(path)
            row = receipt['row']
            require(path.stem == f'{index:03d}' and receipt['binding'] == binding
                    and receipt['attempt'] == job['attempt_nonce'] and receipt['sha256'] == digest(row)
                    and tab == {k: '' if v is None else str(v) for k,v in row.items()},
                    'CSV rows differ from measured receipt '+str(path))
            for method in ('lru', 'paired67'):
                _check_native(row, ref[phase][method,index])
            require(row['official_admits'] == row['prefill_copies'] + row['decode_demand_copies']
                    and row['decode_prefetch_copies'] == 0 and row['device_sample_peak'] <= cfg['gpu_sample_limit'],
                    'Transfer or device invariant changed')
        verified[phase] = [read_json(p)['row'] for p in files]
    folder = ROOT/'system/repeat80'/('infinity_lru_'+job['attempt_nonce'][:12])/'demand/attempt_timing'
    receipts = list(folder.glob('*.json'))
    require(len(receipts) == 1, 'Missing unambiguous resource-cleanup journal')
    status = read_json(receipts[0])
    require(sha_file(status['attempt_setup_path']) == status['attempt_setup_sha256']
            and status['completed'] == status['new_formal_requests'] == 80
            and status['resource_cleanup_wall_seconds'] > 0, 'Missing original cleanup proof')
    evidence = dict(original_job=str(job_path), original_job_sha256=sha_file(job_path), original_source=str(saved),
                    original_source_sha256=sha_file(saved), recovered_by_sha256=sha_file(__file__),
                    original_exit=1, new_gpu_requests=0, recovered_after_cleanup=True, receipts_verified=83)
    for name in ('worker.log','terminal.json','release.json'):
        evidence[name] = {'path':str(attempt/name),'sha256':sha_file(attempt/name)}
    evidence['attempt_timing'] = dict(path=str(receipts[0]), sha256=sha_file(receipts[0]))
    return _finish(verified['timing'], ref, binding, order, status, None, evidence)


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(description='CPU-only recovery of the measured report')
    cli.add_argument('job_path', type=Path)
    cli.add_argument('attempt', type=Path)
    args = cli.parse_args()
    print(recover(args.job_path, args.attempt)['rows'])
