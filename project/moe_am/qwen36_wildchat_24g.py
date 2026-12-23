"""Qwen3.6 24 GB WildChat comparisons with separately owned GPU workers."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from time import monotonic, perf_counter_ns

from paper80_v2.resident import _derive

from . import qwen36_grouped_24g as prior, qwen36_spec as spec
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .gamma_async_report import REQUEST_IDS


ROOT = spec.ROOT.with_name('qwen36_wildchat_24g_v1')
EXECUTION = spec.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.qwen36_wildchat_24g'
DATASET = ROOT.parent / 'deepseek_paper_wildchat1600_v1/inputs/repeat80.jsonl'
DATA_SHA = 'e664d135fc67b1e224b52130e5fac974c7153e77c88af32fb69681948ac098e1'
METHODS = ('ours', 'finemoe', 'dali', 'fate', 'infinity', 'mixtral')
NAMES = dict(zip(METHODS, ('残差预测与预取', 'FineMoE', 'DALI', 'Fate', 'MoE-Infinity', 'Mixtral Offloading')))
GRAPH_METHODS = ('ours', 'finemoe')
budget = rebind(prior.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(prior.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),
    ('from .paper1600_run_control import MODEL_PATH', 'from .qwen36_spec import MODEL_PATH')),
    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def requests():
    if sha_file(DATASET) != DATA_SHA:
        raise ValueError('The sealed WildChat evaluation inputs changed')
    rows = [json.loads(line) for line in DATASET.read_text(encoding='utf-8').splitlines()]
    by_category = Counter(row['category'] for row in rows)
    if len(rows) != 80 or len(by_category) != 8 or set(by_category.values()) != {10}:
        raise ValueError('The evaluation set must contain ten requests from each of eight categories')
    for label in ('id', 'document_group', 'normalized_text_sha256'):
        if len({row[label] for row in rows}) != len(rows):
            raise ValueError(f'WildChat evaluation repeats {label}')
    return rows


def sources(method):
    paths = [Path(__file__), Path(prior.__file__), Path(prior.runtime.__file__), Path(prior.cpu.__file__)]
    if method in GRAPH_METHODS:
        from . import qwen36_finemoe_cache as native, qwen36_wildchat_native as graph
        paths.extend((Path(native.__file__), Path(graph.__file__)))
        paths.extend(native.AUTHOR / 'finemoe/csrc' / filename for filename in
                     ('cache.cpp', 'cache.h', 'bindings.cpp', 'cuda_runtime.h'))
        paths.append(native.AUTHOR / 'LICENSE')
    else:
        from .qwen36_wildchat_other import method_sources
        paths.extend(method_sources(method))
    return {str(path): sha_file(path) for path in paths}


def configuration(method):
    _, _, history = prior.inputs()
    return dict(method=method, model=spec.REPO, revision=spec.REVISION, checkpoint=str(spec.MODEL_PATH),
                index_sha256=sha_file(spec.MODEL_PATH/'model.safetensors.index.json'),
                history_sha256=sha_file(spec.ROOT/'trace_manifest.json'), history_ids=[row['id'] for row in history],
                evaluation_source=str(DATASET), evaluation_sha256=DATA_SHA,
                ids=[row['id'] for row in requests()], smoke=list(REQUEST_IDS[:2]), source=sources(method),
                max_new_tokens=65, weights='BF16', batch_size=1, seed=17, greedy=True, natural_eos=True,
                gpu_sample_bytes=prior.runtime.GPU_LIMIT, allocator_bytes=prior.runtime.ALLOCATOR_LIMIT,
                top_k=spec.TOP_K, layers=spec.LAYERS, fair_runtime=False)


def build_engine(model, modules, method, attempt, guard, history):
    if method in GRAPH_METHODS:
        import sys
        from . import qwen36_finemoe_cache as native, qwen36_wildchat_native as graph

        binary = native.build(native.AUTHOR, attempt/'native')
        sys.path.insert(0, str(native.AUTHOR))
        extension = native.install(binary)
        guard()
        cache = native.construct(modules, extension, local=method == 'ours')
        engine = graph.GraphEngine(model, modules, cache, extension, method)
        scorer = bank = None
        if method == 'ours':
            scorer = graph.Scorer(modules, epsilon=model.config.text_config.rms_norm_eps)
            coarse, _, _ = graph.build_bank(scorer, history, guard)
            bank = graph.FineHistory(scorer, coarse)
        return engine, scorer, bank, dict(engine='FineMoE native dispatcher adapted to Qwen BF16',
            engine_policy='layer LRU and forecast eviction' if method == 'ours' else 'FineMoE map and global author cache',
            slots=cache.capacity, slot_bytes=cache.weight_bytes, pinned_staging_bytes=cache.staging.nbytes,
            prediction_history_tokens=(384 if bank is not None else None),
            prediction_group_layers=graph.GROUPS if bank is not None else None)
    from .qwen36_wildchat_other import build_baseline
    return build_baseline(model, modules, method, attempt, guard, history)


def measure(model, tokenizer, engine, scorer, bank, row, guard, maximum):
    import torch
    from .adapters import reset_request_state
    from .collector import generation_config
    from .local_cross_layer_request import _stop_reason
    from .token_endpoint_timing import clock_scope

    started = perf_counter_ns()
    ids = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
    inputs = torch.tensor([ids], dtype=torch.int64, device='cuda:0')
    reset_request_state(model)
    torch.manual_seed(17)
    engine.begin(row, scorer, bank, guard)
    try:
        with clock_scope() as clock:
            result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    generation_config=generation_config(model, maximum))
            generated = result.sequences[0, len(ids):].tolist()
            model_done = perf_counter_ns()
        tokenizer.decode(generated, skip_special_tokens=True)
        text_ready = perf_counter_ns()
    finally:
        actor = engine.end()
    ended = perf_counter_ns()
    steps = len(generated) - 1
    if len(engine.routes) != steps or any(len(r) != spec.LAYERS for r in engine.routes):
        raise ValueError('The native route grid does not match the generated sequence')
    actual = torch.tensor(engine.routes, dtype=torch.int64)
    decode_start, copies_decode = engine.decode_start or (model_done, engine.cache.copies())
    copies_end = engine.cache.copies()
    copies_before = engine.copies_start
    stop = _stop_reason(generated, model.generation_config.eos_token_id, maximum)
    if stop == 'max_new_tokens':
        stop = 'length'
    result = dict(id=row['id'], category=row.get('category', 'GSM8K'), input_ids=ids, generated_ids=generated,
        stop_reason=stop, decode_steps=steps, native_sha256=hashlib.sha256(actual.numpy().tobytes()).hexdigest(),
        request_ms=(ended-started)/1e6, native_prefill_ms=(decode_start-clock.start)/1e6,
        decode_ms=(model_done-decode_start)/1e6, text_ready_ms=(text_ready-started)/1e6,
        tail_ms=(ended-text_ready)/1e6, prefill_demand_copies=copies_decode[0]-copies_before[0],
        prefill_prefetch_copies=copies_decode[1]-copies_before[1],
        decode_demand_copies=copies_end[0]-copies_decode[0], decode_prefetch_copies=copies_end[1]-copies_decode[1],
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(), **clock.metrics(generated, model_done))
    if actor is not None:
        from .qwen36_wildchat_native import quality
        result.update(quality(actor, engine.routes))
        if actor.predictor.done != steps:
            raise ValueError('The residual worker must commit every completed real token')
    return result, actual


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    from .cache_transfer_probe import nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .paper1600_cleanup import close_resources
    from .qwen36_evaluate import load_record
    from .token_endpoint_timing import hf_endpoints

    job = read_json(path)
    method = job['arm']
    folder = ROOT/method
    cfg = read_json(folder/'config.json')
    if cfg != configuration(method) or job['binding'] != digest(cfg):
        raise ValueError('The trajectory set or source changed after freezing the Qwen worker')
    torch.set_num_threads(1)
    lease = job['lease_path']
    check_lease(lease)
    files = {}
    attempt = folder/'attempts'/job['attempt_nonce']
    attempt.mkdir(parents=True, exist_ok=False)
    started = monotonic()

    def save(target, item):
        budget(128 << 10)
        atomic_json(target, item)
        files[str(target.relative_to(folder))] = sha_file(target)

    def track(phase, count, total):
        atomic_json(folder/'progress.json', dict(phase=phase, completed=count, total=total, updated=now()))

    sampler = SampledMemoryGuard(nvml_snapshot, prior.enforce, lease, interval=.5, stale_after=3.,
                                 fault_path=attempt/'memory_fault.json').start()
    engine = None
    n = 0
    try:
        track('load', 0, len(cfg['ids']))
        labels, truth, history = prior.inputs()
        model, modules, tokenizer, setup = prior.runtime.load_model(spec.MODEL_PATH, sampler)
        with torch.inference_mode(), hf_endpoints():
            track('engine', 0, len(cfg['ids']))
            engine, scorer, bank, engine_setup = build_engine(model, modules, method, attempt, sampler, history)
            sampler()
            setup.update(engine_setup, initialized_seconds=monotonic()-started,
                         gpu_allocated_bytes=torch.cuda.memory_allocated(), gpu_reserved_bytes=torch.cuda.memory_reserved())
            save(attempt/'setup.json', setup)
            for ordinal, rid in enumerate(cfg['smoke']):
                track('smoke', ordinal, len(cfg['smoke']))
                row, item = labels[rid], truth[rid]
                metadata = read_json(item['metadata_path'])
                receipt, route = measure(model, tokenizer, engine, scorer, bank, row, sampler, 9)
                tokens_agree = receipt['generated_ids'] == metadata['generated_token_ids'][:9]
                routes_agree = torch.equal(route, load_record(item)['expert_ids'][:len(route)])
                save(attempt/f'smoke_{ordinal}.json', dict(receipt, reference_tokens=tokens_agree, reference_routes=routes_agree))
                if not tokens_agree or not routes_agree:
                    raise ValueError(f'{method}: Qwen native smoke differs for {rid}: tokens={tokens_agree}, routes={routes_agree}')
                print(f'{method} smoke {ordinal+1}/{len(cfg["smoke"])}', flush=True)
            engine.cache.clear()
            if getattr(engine, 'maps', None) is not None:
                from .qwen36_wildchat_native import AuthorMaps
                engine.maps.close()
                engine.maps = AuthorMaps(engine.cache)
            if job['policy'] != 'smoke':
                # Start a whole warmed stream again after a revoked attempt.
                rows = requests()
                (attempt/'timing').mkdir(exist_ok=True)
                for n, row in enumerate(rows, 1):
                    sampler()
                    track('timing', n-1, len(rows))
                    item, _ = measure(model, tokenizer, engine, scorer, bank, row, sampler, cfg['max_new_tokens'])
                    save(attempt/'timing'/f'{n:03d}.json', item)
                    print(f'{method} WildChat {n}/{len(rows)}', flush=True)
    finally:
        import sys
        close_resources(engine, sampler, sys.exception(), close_slots=lambda obj: obj.close())
    check_lease(lease)
    identity = {key: job[key] for key in ('stage', 'arm', 'policy', 'round', 'binding')}
    result = dict(**identity, passed=True, files=files, requests=n, seconds=monotonic()-started,
                  peak_sample_bytes=sampler.max_device_used_bytes, results=str(attempt))
    atomic_json(folder/(job['policy']+'.json'), result)
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=n + len(cfg['smoke']), at=now()))
    track('worker_finished', n, n)


def launch(method, smoke):
    tag = f'moe-qwen36-wildchat-{method}' + ('-smoke' if smoke else '')
    return [f'--unit={tag}' if arg.startswith('--unit=') else ENTRY if arg == prior.ENTRY else arg
            for arg in prior.launch()] + ['--method', method] + (['--smoke'] if smoke else [])


def control(method, smoke):
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = ROOT/method
        folder.mkdir(exist_ok=True)
        config = configuration(method)
        target = folder/'config.json'
        if target.exists() and read_json(target) != config:
            if any((folder/name).exists() for name in ('smoke.json', 'timing.json')):
                raise ValueError('An accepted Qwen configuration cannot change')
            shutil.copyfile(target, folder/f'config_before_{digest(read_json(target))[:12]}.json')
        budget(8 << 20)
        atomic_json(target, config)
        snapshot = EXECUTION/'source'/method/digest(config)[:12]
        snapshot.mkdir(parents=True, exist_ok=True)
        for path in config['source']:
            shutil.copyfile(path, snapshot/(sha_file(path)[:12]+'_'+Path(path).name))
        (folder/'REPRODUCE.txt').write_text(shlex.join(launch(method, smoke))+'\n', encoding='utf-8')
        phase = 'smoke' if smoke else 'timing'
        label = ('qw36-'+method+'-'+phase+'-'+digest(config)[:8])
        publish('waiting_for_idle_gpu', method=method, run_phase=phase)
        job = dict(stage=phase, arm=method, policy=phase, round=0, binding=digest(config))
        try:
            run_stage(label, folder/(phase+'.json'), None, gpu=True, job=job)
            publish('complete', method=method, run_phase=phase)
        except BaseException as error:
            publish('interrupted', method=method, run_phase=phase, error=repr(error))
            raise


def report():
    from statistics import fmean

    rows = requests()
    table = []
    reference = None
    for method in METHODS:
        folder = ROOT/method
        receipt = folder/'timing.json'
        state = '未完成'
        if receipt.is_file():
            accepted = [p for p in (ROOT/'owners').glob(f'qw36-{method}-timing-*.json')
                        if read_json(p)['sha256'] == sha_file(receipt)]
            if accepted:
                proof = read_json(receipt)
                checked_outputs(folder, proof['files'])
                path = Path(proof['results'])/'timing'
                samples = [read_json(path/f'{i+1:03d}.json') for i in range(len(rows))]
                if [r['id'] for r in samples] != [r['id'] for r in rows]:
                    raise ValueError('Method did not run the frozen WildChat order')
                signature = [(r['generated_ids'], r['stop_reason'], r['native_sha256']) for r in samples]
                if reference is None:
                    reference = signature
                decode = sum(r['decode_ms'] for r in samples) / sum(r['decode_steps'] for r in samples)
                wall = sum(r['request_ms'] for r in samples)
                table.append(dict(method=method, samples=len(samples), decode_ms_per_token=decode,
                    decode_tokens_per_second=1000/decode, request_ms=wall/len(samples),
                    request_output_tokens_per_second=1000*sum(len(r['generated_ids']) for r in samples)/wall,
                    ttft_ms=fmean(r['ttft_ms'] for r in samples), prefill_ms=fmean(r['native_prefill_ms'] for r in samples),
                    peak_sample_bytes=proof['peak_sample_bytes'], paired_native_matches=sum(a==b for a,b in zip(signature, reference)),
                    status='complete'))
                continue
        if (folder/'progress.json').is_file():
            p = read_json(folder/'progress.json')
            state = f"{p['phase']} {p['completed']}/{p['total']}"
        table.append(dict(method=method, samples=0, status=state))
    atomic_json(ROOT/'summary.json', table)
    lines = ['# Qwen3.6 24 GB WildChat 80', '',
        '| 方法 | 请求 | Decode ms/Token | Decode Token/s | 请求输出 Token/s | 请求秒数 | TTFT ms | GPU 峰值 GB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        if r['samples']:
            lines.append(f"| {NAMES[r['method']]} | {r['samples']} | {r['decode_ms_per_token']:.3f} | "
                         f"{r['decode_tokens_per_second']:.2f} | {r['request_output_tokens_per_second']:.2f} | "
                         f"{r['request_ms']/1000:.3f} | {r['ttft_ms']:.2f} | {r['peak_sample_bytes']/1e9:.3f} |")
        else:
            lines.append(f"| {NAMES[r['method']]} | {r['status']} | — | — | — | — | — | — |")
    lines += ['', 'Decode 按实际单 Token 前向数加权。请求吞吐包含前置处理、首 Token 生成及尾部收尾。',
              '显存上限采用整卡 NVML 采样，allocator 上限为 22,000,000,000 字节。']
    (ROOT/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'report', 'status'))
    parser.add_argument('--method', choices=METHODS, default='ours')
    parser.add_argument('--job', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(args.method), indent=2, ensure_ascii=False))
    elif args.action == 'launch':
        subprocess.run(launch(args.method, args.smoke), check=True)
    elif args.action == 'run':
        control(args.method, args.smoke)
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'report':
        report()
    else:
        for path in (ROOT/'status.json', ROOT/args.method/'progress.json'):
            if path.exists():
                print(json.dumps(read_json(path), ensure_ascii=False))


if __name__ == '__main__':
    main()
