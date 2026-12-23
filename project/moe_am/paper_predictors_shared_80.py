"""Compare five paper predictors, current Top8 and demand LRU at 24 GB."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from shutil import disk_usage
from statistics import fmean
import shlex
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import paper_baselines1600 as references
from . import paper_baselines_live as papers
from . import paper_predictors_shared as migration
from . import top8_release_queue_80 as latest
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
from .grouped_budget_compare import verify_native
from .native_baselines_report import csv_table
from .residual_anchor_report import paired
from .shared_during_copy import SharedDuringCopies
from .shifted_rank6_cost import rebind
from .single_layer_gain_policy import measure_case
from .top8_dispatch_waits import WeightWaits
from .top8_tail_window import TailWindow, submit_reserved


ENTRY = 'moe_am.paper_predictors_shared_80'
UNIT = 'moe-five-paper-shared-24g-80-v2'
BASE = Path('/opt/moe/project/data/five_paper_shared_24g_80_v2')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
FORMAT, ARM = '24g_80', latest.ARM
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'five-paper-shared-engine-80'
METHODS = ('ours', 'demand', 'finemoe', 'moe_infinity', 'fate', 'dali', 'speculating')
LABELS = dict(ours='本方法 Top8＋批量释放', demand='按需 LRU', fate='Fate', dali='DALI',
              finemoe='FineMoE', moe_infinity='MoE-Infinity', speculating='Speculating Experts')
BLOCK = 20
WAIT_REQUESTS = 8
HISTORY = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/collection/validation')
EVALUATION = Path('/opt/moe/data/results/deepseek_paper_wildchat1600_v1/inputs/repeat80.jsonl')
LIMIT = 24_000_000_000
SLOTS = 895
ROOT_BUDGET = rebind(latest.root_budget, BASE=BASE)


def budget(additional=0):
    if disk_usage('/opt/moe/data').free < (41 << 29):
        raise RuntimeError('The existing 20.5 GiB /data reserve is unavailable')
    return ROOT_BUDGET(additional)


def seed_traces(model_revision, evaluation):
    manifest, complete = HISTORY/'trace_manifest.json', HISTORY/'complete.json'
    seal, traces = read_json(complete), read_json(manifest)
    if (not seal['passed'] or seal['manifest_sha256'] != sha_file(manifest)
            or not traces['passed'] or traces['model_revision'] != model_revision):
        raise ValueError('Unverified independent native traces')
    e_ids = {row['id'] for row in evaluation}
    e_groups = {row['document_group'] for row in evaluation}
    e_inputs = {tuple(row['input_ids']) for row in evaluation}
    selected, counts = [], Counter()
    for row in sorted(traces['traces'], key=lambda row: (row['category'], row['id'])):
        category = row['category']
        if counts[category] >= 6 or row['id'] in e_ids or row['document_group'] in e_groups:
            continue
        meta_path = Path(row['metadata_path'])
        if not meta_path.resolve().is_relative_to(HISTORY) or sha_file(meta_path) != row['metadata_sha256']:
            raise ValueError('Independent trace metadata changed')
        meta = read_json(meta_path)
        if tuple(meta['input_ids']) in e_inputs:
            continue
        if (not meta['passed'] or meta['id'] != row['id'] or meta['trace_sha256'] != row['trace_sha256']
                or meta['document_group'] != row['document_group'] or row['n_decode'] < 22):
            raise ValueError('Invalid independent history source')
        selected.append({k: row[k] for k in ('id', 'category', 'trace_path', 'trace_sha256', 'n_decode')})
        counts[category] += 1
    if set(counts) != {r['category'] for r in evaluation} or set(counts.values()) != {6}:
        raise ValueError('Insufficient disjoint history requests in a category')
    return selected


def configuration():
    from . import deepseek_shifted_handoff as handoff

    cfg_path, proof_path, seal_path = (latest.DIRECTORY/'config.json', latest.DIRECTORY/'measurement.json',
                                       latest.ROOT/'complete.json')
    cfg = read_json(cfg_path)
    seal, proof = read_json(seal_path), read_json(proof_path)
    if not seal['passed'] or not proof['passed'] or proof['binding'] != digest(cfg) or seal['requests'] != 80:
        raise ValueError('The current batch-release reference is incomplete')
    checked_outputs(latest.ROOT, seal['files'])
    module = Path(__file__).parent
    checked_outputs(module, cfg['sources'])
    current = cfg['cases'][latest.FORMAT]
    layout_path = handoff.ROOT/'config.json'
    layout_config = read_json(layout_path)
    case = dict(layout_config['cases'][FORMAT], smoke_ids=current['smoke_ids'])
    for name in ('demand', handoff.DEFAULT_PREFETCH):
        layout = handoff.ROOT/FORMAT/name
        layout_proof = read_json(layout/'measurement.json')
        if not layout_proof['passed'] or layout_proof['binding'] != digest(layout_config):
            raise ValueError('The archived 24 GB layout is incomplete')
    from .paper1600_system_worker import _read_rows
    evaluation = _read_rows(EVALUATION)
    if (case['expert_slots'] != SLOTS or sum(case['layer_slots'].values()) != SLOTS
            or case['gpu_sample_bytes'] != LIMIT or case['allocator_bytes'] != 22_000_000_000
            or case['ids'] != current['ids']
            or sha_file(EVALUATION) != case['rows_sha256'] or set(case['ids']) != {r['id'] for r in evaluation}):
        raise ValueError('The native 895-slot layout or 80-request order differs')
    dependencies = ('paper_predictors_shared.py', Path(__file__).name, 'paper_baselines_live.py',
                    'paper_baselines_maps.py', 'paper_baselines_dali.py', 'speculating_core.py',
                    'paper_baselines1600.py', 'deepseek_grouped_13g.py', 'deepseek_13gb_native_smoke_v5.py',
                    'cpu_incremental_24g_capacity.py', 'paired67_cache.py', 'prefetch_p75_cache.py')
    external = (cfg_path, seal_path, layout_path, EVALUATION, HISTORY/'complete.json', HISTORY/'trace_manifest.json',
                papers.DEFAULTS, papers.DEFAULTS.parent/'complete.json', references.DALI_ROOT/'calibrate/complete.json')
    return dict(cfg, cases={FORMAT: case}, sources={**cfg['sources'], **{name: sha_file(module/name) for name in dependencies}},
                frozen_references={**cfg['frozen_references'], **{str(p): sha_file(p) for p in external}},
                timing_runs=80*len(METHODS), wait_runs=WAIT_REQUESTS*len(METHODS),
                orders=[list(METHODS), list(METHODS[::-1])], method_labels=LABELS, papers=references.PUBLISHED,
                seed_traces=seed_traces(cfg['model_revision'], evaluation), early_finemoe_layers=migration.DISTANCE,
                max_candidate_width=migration.WIDTH, common_policy='rank order, nearest layer, existing rank-seven/eight window',
                wait_ids=case['ids'][:WAIT_REQUESTS])


class ArmMemoryGuard(SampledMemoryGuard):
    active_method = None

    def select(self, name):
        with self.lock:
            if not hasattr(self, 'by_method'):
                self.by_method = Counter()
            self.active_method = name

    _sample = _derive(SampledMemoryGuard._sample, ((
        '        self.latest = sample; self.latest_monotonic = time.monotonic()',
        '        self.latest = sample; self.latest_monotonic = time.monotonic()\n'
        '        name = self.active_method\n'
        '        if name is not None:\n'
        '            self.by_method[name] = max(self.by_method[name], sample[\'used_bytes\'])',
    ),))


def warm_predictor(ctx, method, cfg, guard):
    from safetensors import safe_open
    from .paper_baselines_maps import OnlineExpertMaps

    torch = ctx.torch
    fine = method == 'finemoe'
    capacity = 1000 if fine else 48
    model = OnlineExpertMaps(method, capacity=capacity, prefetch_distance=migration.DISTANCE if fine else 1)
    seeds = cfg['seed_traces']
    for i, seed in enumerate(seeds):
        guard()
        path = Path(seed['trace_path'])
        if not path.resolve().is_relative_to(HISTORY) or sha_file(path) != seed['trace_sha256']:
            raise ValueError('Independent warm history trace changed')
        with safe_open(path, framework='pt', device='cpu') as source:
            if fine:
                take, remainder = divmod(capacity, len(seeds))
                take += i < remainder
                length = seed['n_decode']
                positions = [j*length//take for j in range(take)]
                inputs = source.get_tensor('input_token_ids')[positions]
                logits = source.get_tensor('router_logits')[positions]
                if logits.shape != (take, 26, 64) or logits.dtype != torch.float32:
                    raise ValueError('Independent native routing logits changed')
            else:
                ids = source.get_tensor('expert_ids')
                if ids.shape != (seed['n_decode'], 26, 6) or ids.dtype != torch.int64:
                    raise ValueError('Independent native EAM IDs changed')
        if fine:
            embed = ctx.model.model.embed_tokens.weight
            with torch.inference_mode(), torch.cuda.stream(ctx.model_stream):
                vectors = embed.index_select(0, inputs.to(embed.device)).float().cpu().numpy()
            maps = logits.softmax(dim=-1).numpy()
            for vector, scores in zip(vectors, maps, strict=True):
                model._store(scores, vector)
        else:
            counts = torch.zeros((26, 64), dtype=torch.float32)
            experts = ids.transpose(0, 1).reshape(26, -1)
            counts.scatter_add_(1, experts, torch.ones_like(experts, dtype=torch.float32))
            model._store(counts.numpy())
    if model.size != capacity:
        raise ValueError('Independent history did not fill the planned CPU store')
    return model


def quality(result):
    native = result.get('native_actual_ids', result.get('native_expert_ids'))
    counts, offers = Counter(), {}
    for event in result['gate_events']:
        step, layer = event['step'], event['target']
        truth = set(native[step][layer - 1])
        ranked, offered = event['ranked_prediction_ids'], event['prefetch_ids']
        started = event.get('started_generations', ())
        if not set(started).issubset(offered):
            raise ValueError('Physical prefetch escaped the offered prefix')
        counts['started'] += len(started)
        counts['matched_starts'] += len(truth.intersection(started))
        counts['events'] += 1
        offers[step, layer] = frozenset(offered)
        if layer >= 2 and step > 0:
            counts['rank6_hits'] += len(truth.intersection(ranked))
            counts['offer_hits'] += len(truth.intersection(offered))
            counts['offered'] += len(offered)
            counts['late'] += bool(ranked and event['deadline_passed'])
    for row in result['transfers']:
        if row['phase'] == 'decode' and row['kind'] == 'demand':
            step, layer, expert = row['step'], row['layer'], row['expert']
            if expert not in native[step][layer - 1]:
                raise ValueError('An on-demand copy did not correspond to the true Gate')
            counts['demand'] += 1
            if expert not in offers.get((step, layer), ()):
                counts['demand_outside_offer'] += 1
    counts['eligible_events'] = max(result['decode_steps'] - 1, 0) * 25
    return dict(counts)


ours_measure = _derive(measure_case, (
    ('            model.native_ready[(len(reader.rows) - 1) // 26, layer] = perf_counter_ns()',
     '            now = perf_counter_ns()\n'
     '            step = (len(reader.rows) - 1) // 26\n'
     '            model.native_ready[step, layer] = now\n'
     '            model.at_native_ids(step, layer, now)'),
    ('    return item',
     "    item['dependency_events'] = result['shared_copy']['post_shared_dependency_events']\n"
     "    item['common_quality'] = quality(result)\n"
     '    return item'),
), quality=quality, submit_reserved=submit_reserved)


def paper_item(record, result):
    copies = Counter(r['kind'] for r in result['transfers'] if r['phase'] == 'decode')
    steps = result['decode_steps']
    return dict(id=record['id'], category=record['category'], decode_steps=steps,
        generated_ids=result['generated_token_ids'], stop_reason=result['stop_reason'],
        native_sha256=result['native_expert_sha256'], decode_ms=result['decode_ms'],
        decode_ms_per_token=result['decode_ms']/steps if steps else None, request_ms=result['request_ms'],
        prefill_ms=result['prefill_ms'], tail_ms=result['tail_drain_ms'], decode_demand_copies=copies['demand'],
        decode_prefetch_copies=copies['prefetch'], gpu_peak_reserved_bytes=result['gpu_peak_reserved_bytes'],
        dependency_events=result['shared_copy']['post_shared_dependency_events'], scheduling=result.get('scheduling', {}),
        common_quality=quality(result), predictor_transport=result.get('predictor_transport'))


def release_leases(prepared, fences):
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .top8_release_and_queue import release_leases as concurrent

    if isinstance(prepared.base, ConcurrentExpertSlotCache):
        return concurrent(prepared, fences)
    prepared.base._check()
    for lease, fence in zip(prepared.leases, fences, strict=True):
        prepared.base._release(lease, fence)


def collect(ctx, components, record, metadata, method, predictor, prepared, buffers, graph, probe, *, smoke):
    from .residual_prefetch_balance_runtime import measure_demand

    graph.reset_request(probe=probe, audit=smoke)
    graph.released_batches = 0
    if probe is not None:
        probe.begin()
    dispatch = rebind(latest.prior.graph_decode, run_graph=graph.forward)
    with patch.object(SharedDuringCopies, '_decode', dispatch):
        if method == 'demand':
            result = measure_demand(ctx, components, record, metadata, maximum=9 if smoke else 65)
            result['native_expert_ids'] = record['expert_ids'][:result['decode_steps']].tolist()
            item = paper_item(record, result)
            if item['decode_prefetch_copies'] or item['common_quality'].get('events'):
                raise ValueError('Demand LRU unexpectedly predicted or prefetched')
        elif method == 'ours':
            item = rebind(ours_measure, LayerGain=TailWindow)(ctx, components, record, metadata,
                       buffers=buffers, predictor=predictor, smoke=smoke)
        else:
            item = paper_item(record, migration.measure(ctx, components, record, metadata,
                                                        prepared=prepared, smoke=smoke))
    expected = item['decode_steps'] * 26
    if (graph.batches != expected or graph.released_batches != expected
            or graph.bitwise_checks != (expected if smoke else 0)):
        raise ValueError('The common native expert-graph and release path did not cover all layers')
    copies = item['decode_prefetch_copies']
    if (item['common_quality'].get('started', 0) != copies
            or item['common_quality'].get('demand', 0) != item['decode_demand_copies']
            or (copies and item['scheduling'].get('physical_guard_seen') != 1)):
        raise ValueError('Paper or own prefetches differ from the common physical guard')
    sampler = components[0]
    with sampler.lock:
        item['gpu_peak_sample_bytes'] = sampler.by_method[method]
    item.update(method=method, native_graph_batches=graph.batches, native_graph_bitwise_checks=graph.bitwise_checks)
    if probe is not None:
        item['weight_waits'] = probe.resolve(item['dependency_events'])
    return item


def suite(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, folder, job, guard):
    from . import paper1600_system_worker
    from . import top8_graph_dispatch
    from .paper1600_fate import ScoredFateGate
    from .paper_baselines_maps import load_predictor
    from .shifted_handoff_checkpoint import ordinary_restore

    old = latest.prior
    checkpoint, stream = old.accepted.handoff.checkpoint, old.accepted.handoff.stream
    engine, sampler = ctx.expert_slot_engine, components[0]
    torch = ctx.torch
    case = cfg['cases'][FORMAT]
    refill = ordinary_restore({int(k): v for k, v in case['layer_slots'].items()})
    pool, _ = buffers
    old.accepted.harness.base.original.cost.runtime.capture_base(pool)
    pool.history_completion = [torch.cuda.Event(blocking=True) for _ in range(64)]
    for event in pool.history_completion:
        event.record(ctx.model_stream)
    ctx.model_stream.synchronize()
    ctx.fate_gate = ScoredFateGate({layer: ctx.modules[layer][2].gate.weight.detach().to('cpu', torch.float32)
                                   for layer in range(1, 27)})
    binary = top8_graph_dispatch.build(folder/'native')
    class GraphDispatch(top8_graph_dispatch.GraphDispatch):
        __init__ = _derive(top8_graph_dispatch.GraphDispatch.__init__, ((
            'or len(self.slots) != 256', 'or len(self.slots) != SLOTS',
        ),), SLOTS=SLOTS)

    graph = GraphDispatch(ctx, binary, guard)
    graph.forward = rebind(latest.batched_forward, release_leases=release_leases).__get__(graph)
    files = {f'native/{name}': sha_file(folder/'native'/name) for name in ('build.json', binary.name)}
    body, seeds = {}, {}

    def proof(path):
        files[str(path.relative_to(folder))] = sha_file(path)

    def prepare(method):
        if method == 'ours':
            predictor, history = fresh()
            return predictor, history, None
        engine.reset_stream()
        if method == 'demand':
            return None, None, None
        initial = load_predictor(method, seeds[method]) if method in seeds else None
        prepared = papers.prepare(ctx, method, predictor=initial)
        if method in migration.MAP_METHODS:
            prepared = replace(prepared, targets=tuple(range(1, 27)))
        return None, None, prepared

    def run_one(row, method, predictor, prepared, probe=None, *, smoke=False):
        rid = row['id']
        record = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', torch)[0]
        return collect(ctx, components, record, metadata[rid], method, predictor, prepared, buffers,
                       graph, probe, smoke=smoke)

    def run_stream(method, phase, selected, probe):
        sampler.select(method)
        ctx.last_gpu_actor = None
        predictor, history, prepared = prepare(method)
        directory = folder/phase/method
        binding = dict(configuration=job['binding'], phase=phase, method=method)
        identity = stream._identity('local', selected, binding)

        def request(row, _index):
            item = run_one(row, method, predictor, prepared, probe)
            if history is not None:
                history.completed_requests[row['id']] = item['decode_steps']
            return item

        def write(block, index, _row, item):
            name = f'{index:04d}.json'
            atomic_json(block/name, item)
            return [name]

        def seal(dest, end):
            info = checkpoint.save(dest, engine, history, end=end, total=len(selected), identity=identity, budget=budget)
            if method in seeds:
                budget(20 << 20)
                prepared.predictor.snapshot(dest/'maps.npz')
                path = dest/'checkpoint.json'
                atomic_json(path, dict(read_json(path), maps_sha256=sha_file(dest/'maps.npz')))
            return info

        def restore(dest, end):
            nonlocal prepared
            info = checkpoint.restore(dest, engine, history, end=end, identity=identity, refill=refill, observe=guard)
            if method in seeds:
                path = dest/'maps.npz'
                if sha_file(path) != read_json(dest/'checkpoint.json')['maps_sha256']:
                    raise ValueError('Restored paper history differs')
                prepared = replace(prepared, predictor=load_predictor(method, path))
            return info

        def progress(value):
            atomic_json(ROOT/'progress.json', dict(value, phase=phase, method=method, at=now()))
            if value.get('sealed') == value['completed']:
                print(phase, method, value['completed'], '/', len(selected), flush=True)

        body[f'{phase}/{method}'] = stream.run(directory, selected, arm='local', binding=binding,
             run_one=request, write_result=write, save_checkpoint=seal, restore_checkpoint=restore,
             guard=lambda: (guard(), sampler()), budget=budget, progress=progress)
        for start in range(0, len(selected), BLOCK):
            proof(stream._block_path(directory, start, len(selected))/'commit.json')

    try:
        for method in sorted(migration.MAP_METHODS):
            path = folder/f'history/{method}.npz'
            manifest = path.with_suffix('.json')
            if manifest.is_file():
                receipt = read_json(manifest)
                if receipt != dict(binding=job['binding'], sha256=sha_file(path)):
                    raise ValueError('Initial independent paper history differs')
            else:
                budget(20 << 20)
                path.parent.mkdir(parents=True, exist_ok=True)
                warm_predictor(ctx, method, cfg, guard).snapshot(path)
                atomic_json(manifest, dict(binding=job['binding'], sha256=sha_file(path)))
            seeds[method] = path
            proof(path)
            proof(manifest)
        smoke_reference = []
        for method in METHODS:
            sampler.select(method)
            ctx.last_gpu_actor = None
            predictor, _, prepared = prepare(method)
            for i, rid in enumerate(case['smoke_ids']):
                guard()
                item = run_one(by_id[rid], method, predictor, prepared, smoke=True)
                if method == 'ours':
                    smoke_reference.append(item)
                else:
                    verify_native(item, smoke_reference[i])
                path = folder/f'smoke/{method}/{i:04d}.json'
                atomic_json(path, item)
                proof(path)
            print('smoke', method, len(case['smoke_ids']), flush=True)
        predictor = prepared = None
        with (patch.object(stream, 'BLOCK_SIZE', BLOCK),
              patch.object(checkpoint, '_save_fine', rebind(checkpoint._save_fine, _boundary=old._boundary)),
              patch.object(checkpoint, '_restore_fine', rebind(checkpoint._restore_fine, _boundary=old._boundary))):
            for method in METHODS:
                run_stream(method, 'timing', chosen, None)
            sampler.select(None)
            probe = WeightWaits(torch, ctx.model_stream, guard)
            for method in reversed(METHODS):
                run_stream(method, 'waits', chosen[:WAIT_REQUESTS], probe)
    finally:
        sampler.select(None)
        graph.close()
    return body, files


worker_run = rebind(latest.worker, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
                    budget=budget, suite=suite)
load_pass = rebind(latest.load_pass, DIRECTORY=DIRECTORY, BLOCK_SIZE=BLOCK)


def worker(job):
    from . import deepseek_13gb_native_smoke_v5 as memory

    with patch.object(memory, 'SampledMemoryGuard', ArmMemoryGuard):
        worker_run(job)


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    checked_outputs(DIRECTORY, proof['files'])
    if (not proof['passed'] or proof['binding'] != digest(cfg) or proof['requests'] != 80
            or proof['peak_sample_bytes'] > LIMIT):
        raise ValueError('The guarded common-engine study did not complete within its budget')
    ids = cfg['cases'][FORMAT]['ids']
    archived = {r['id']: r for r in latest.load_pass('timing', 'batch_release', ids)}
    measured = {m: load_pass('timing', m, ids) for m in METHODS}
    means, by_request = {}, []
    for m, rows in measured.items():
        waits = load_pass('waits', m, cfg['wait_ids'])
        for row in rows + waits:
            ref = archived[row['id']]
            verify_native(row, ref)
            if m == 'ours' and any(row[k] != ref[k] for k in (
                    'forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes')):
                raise ValueError('The historical predictor was changed by the comparison')
        counts = Counter()
        for row in rows:
            counts.update(row['common_quality'])
            by_request.append({k: row[k] for k in ('id', 'category', 'method', 'decode_steps', 'decode_ms_per_token',
                               'request_ms', 'decode_demand_copies', 'decode_prefetch_copies', 'gpu_peak_sample_bytes')})
        n = counts['eligible_events']
        means[m] = dict(latest.prior.accepted.summarize(rows),
            wait_ms_per_token=fmean(latest.prior.weight_ms(row) for row in waits),
            recall6_pct=100*counts['rank6_hits']/(6*n) if m != 'demand' else None,
            offered_recall_pct=100*counts['offer_hits']/(6*n) if m != 'demand' else None,
            offer_mean=counts['offered']/n, late_pct=100*counts['late']/n,
            matching_copy_pct=100*counts['matched_starts']/counts['started'] if counts['started'] else None,
            actual_demand_copies=counts['demand'], actual_demand_outside_offer=counts['demand_outside_offer'],
            peak_sample_bytes=max(row['gpu_peak_sample_bytes'] for row in rows + waits))
    differences = {control: {m: paired([(a['category'], b['decode_ms_per_token']-a['decode_ms_per_token'])
        for a, b in zip(measured[control], measured[m], strict=True)]) for m in METHODS if m != control}
        for control in ('ours', 'demand')}
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    metrics, summary, csv = folder/'metrics.json', folder/'summary.md', folder/'by_request.csv'
    atomic_json(metrics, dict(means=means, deltas=differences, native_verified=80, paper_requests=400,
        overall_peak_sample_bytes=proof['peak_sample_bytes'], method_sources=cfg['papers']))
    csv_table(csv, by_request)
    text = ['# 24 GB 下五篇论文、当前 Top8 与按需 LRU 的同引擎对照', '',
        '同一 BF16 模型、真实 Gate、895 个分层 LRU 槽、原生 CUDA Graph 和批量释放。'
        '每组一次正式 80 题计时，关闭权重等待探针。每组另以前 8 题测 GPU 等权重。', '',
        '论文组使用最近层优先、一笔预取在途、按需优先和现有第 7、8 名时间窗口。'
        '本方法现用版保留自己的校准打分。论文机制是共同引擎下的适配，具体范围见方法说明。', '',
        '| 方法 | Decode ms/token | 等权重 ms/token（8 题） | Recall@6 | 预取候选覆盖 | 按需/预取 copies/token | GPU 峰值 GB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m, row in means.items():
        recall = ['—' if row[k] is None else f'{row[k]:.2f}%' for k in ('recall6_pct', 'offered_recall_pct')]
        text.append(f"| {LABELS[m]} | {row['decode_ms_per_token']:.3f} | {row['wait_ms_per_token']:.3f} | "
                    f"{' | '.join(recall)} | "
                    f"{row['demand_per_token']:.2f}/{row['prefetch_per_token']:.2f} | {row['peak_sample_bytes']/1e9:.3f} |")
    text.extend(['', '召回率只统计所有方法共同覆盖的 2–26 层，跳过每题首个解码步。'
                 'GPU 峰值为整卡 NVML 采样，并启用 22 GB PyTorch 分配器上限。', '',
                 '| 方案 | 相对现用版 Δ ms/token［95% 区间］ | 相对按需 LRU Δ ms/token［95% 区间］ |',
                 '|---|---:|---:|'])
    for m in METHODS:
        cells = []
        for cmp, delta in differences.items():
            d = delta.get(m)
            cells.append('基线' if d is None else f"{d['difference']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
        text.append(f"| {LABELS[m]} | {' | '.join(cells)} |")
    text.extend(['', '- Fate 用真实源层 Norm 进入下一层 Gate，采用共同上限 8。',
        '- DALI 用独立校准的相邻层平均残差，单 token 工作量并列时按 Gate 分数选前 4。',
        '- FineMoE 用 embedding 和路由概率前缀匹配，提前三层，按相似度决定候选数，上限 8。',
        '- MoE-Infinity 用请求级激活计数匹配，下一层有正计数的候选最多取 8。',
        '- Speculating Experts 用当前真实路由加权的专家均值近似下一层输入，最多提供 8 名。',
        '', '历史类使用 48 条独立真实请求初始化 CPU 历史，随后按正式顺序在线更新。'
        '各方法复用共同 BF16、LRU、GPU 执行和未命中按需路径。所有生成、停止和真实路由逐题相同。'])
    summary.write_text('\n'.join(text)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in (metrics, summary, csv, DIRECTORY/'measurement.json')}


publish = rebind(latest.publish, ROOT=ROOT)
launch = rebind(latest.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = rebind(latest.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE, FORMAT=FORMAT,
             configuration=configuration, budget=budget, launch=launch, run_stage=run_stage,
             publish=publish, report=report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        cfg = configuration()
        print(digest(cfg), cfg['timing_runs'], cfg['wait_runs'], len(cfg['seed_traces']), budget(128 << 20))
    elif args.action == 'worker':
        worker(args.job)
    else:
        run()
