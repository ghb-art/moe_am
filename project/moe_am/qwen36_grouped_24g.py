"""BF16 Qwen3.6 predictive prefetch versus on-demand LRU at 24 GB."""

import argparse
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from time import monotonic, sleep

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g as deep, grouped_budget_compare as comparison
from . import qwen36_grouped_cpu as cpu, qwen36_grouped_runtime as runtime, qwen36_spec as spec
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .gamma_async_report import REQUEST_IDS


ROOT = spec.ROOT.with_name('qwen36_grouped_24g_baselines_v1')
EXECUTION = spec.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.qwen36_grouped_24g'
UNIT = 'moe-qwen36-grouped-24g-20261128-v7'
METHODS = comparison.METHODS
ORDERS = comparison.ORDERS
SOURCES = (Path(__file__), Path(cpu.__file__), Path(runtime.__file__), Path(comparison.__file__))
budget = _derive(deep.accepted.previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(deep.accepted.previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),
    ('from .paper1600_run_control import MODEL_PATH', 'from .qwen36_spec import MODEL_PATH')),
    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def inputs():
    manifest = read_json(spec.ROOT/'trace_manifest.json')
    if (manifest['model_key'] != 'qwen36' or manifest['model_revision'] != spec.REVISION
            or not manifest['passed'] or len(manifest['traces']) != 50):
        raise ValueError('A sealed Qwen3.6 history is required')
    traces = {r['id']: r for r in manifest['traces']}
    rows = {r['id']: r for r in map(json.loads, (spec.ROOT/'prompts.jsonl').read_text().splitlines())}
    if set(traces) != set(rows) or len(traces) != 50 or not set(REQUEST_IDS) <= traces.keys():
        raise ValueError('Original Qwen requests and trace identities differ')
    groups = {traces[rid]['document_group'] for rid in REQUEST_IDS}
    independent = [row for rid, row in sorted(traces.items()) if rid not in REQUEST_IDS
                   and row['document_group'] not in groups]
    if len(independent) != 45 or len(groups) != len(REQUEST_IDS):
        raise ValueError('Original Qwen timing set overlaps its construction history')
    return rows, traces, independent


def configuration():
    _, traces, history = inputs()
    old = read_json(spec.ROOT/'run_config.json')
    model = spec.MODEL_PATH
    if (old['revision'] != spec.REVISION or old['top_k'] != spec.TOP_K or old['layers'] != spec.LAYERS
            or not read_json(spec.ROOT/'campaign_complete.json')['passed']):
        raise ValueError('Expected the official completed Qwen collection')
    return dict(model='Qwen3.6-35B-A3B 24 GB', model_revision=spec.REVISION, top_k=spec.TOP_K,
                gpu_sample_bytes=runtime.GPU_LIMIT, allocator_bytes=runtime.ALLOCATOR_LIMIT,
                expert_slots=runtime.SLOT_COUNT, expert_payload_bytes=runtime.SLOT_COUNT * runtime.EXPERT_BYTES,
                methods=list(METHODS), orders=[list(order) for order in ORDERS], ids=list(REQUEST_IDS),
                smoke_ids=list(REQUEST_IDS[:2]), groups=[list(group) for group in cpu.GROUPS],
                prefetch_caps=[cpu.CAPS[l] for l in spec.TARGETS], bank_ids=[r['id'] for r in history],
                bank_rows=[list(key) for key in cpu.choose_history(history)],
                trace_manifest_sha256=sha_file(spec.ROOT/'trace_manifest.json'),
                prompt_manifest_sha256=sha_file(spec.ROOT/'prompts.jsonl'),
                model_config_sha256=sha_file(model/'config.json'), model_index_sha256=sha_file(model/'model.safetensors.index.json'),
                model_receipt_sha256=sha_file(model/'.moe_am_verified.json'),
                native_source_sha256=runtime.MODEL_SOURCE,
                sources={path.name: sha_file(path) for path in SOURCES},
                report_notes=['GSM8K 沿用五条固定计时请求。粗库从另 45 条真实轨迹抽取 384 条合法记录，细库保留最近 LRU64。',
                              '本方法用八组预测物理层 2–39，沿用目标 Gate 投影和配对残差增量。Qwen 分组按层数均分，未套用 DeepSeek 的增量缩放标定。',
                              '各方法保留真实 Top-8。每组末层允许预取前 7 个，其他目标层前 8 个，最多一笔预取在途。',
                              '40 个 MoE 层等分 2400 槽。CPU 原权重使用固定 pinned 暂存，全部方法共用同一搬运与专家执行实现。'])


def enforce(snapshot, *, initial=False):
    from .prefetch_p75_cache import enforce_device_limit

    enforce_device_limit(snapshot, initial=initial)


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    from .cache_transfer_probe import nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .paper1600_cleanup import close_resources
    from .qwen36_evaluate import load_record

    cfg, job = read_json(ROOT/'config.json'), read_json(path)
    if job['binding'] != digest(cfg) or cfg != configuration():
        raise ValueError('Qwen stage has a different frozen configuration')
    torch.set_num_threads(1)
    lease = job['lease_path']
    check_lease(lease)
    start = monotonic()
    labels, traces, independent = inputs()
    truth, metadata = {}, {}
    for rid in cfg['ids']:
        item = traces[rid]
        if (sha_file(item['trace_path']) != item['trace_sha256']
                or sha_file(item['metadata_path']) != item['metadata_sha256']):
            raise ValueError(f'Qwen sealed request changed for {rid}')
        truth[rid] = load_record(item)
        metadata[rid] = read_json(item['metadata_path'])

    files, counts = {}, {}

    def save(target, value):
        budget(128 << 10)
        atomic_json(target, value)
        files[str(target.relative_to(ROOT))] = sha_file(target)

    sampler = SampledMemoryGuard(nvml_snapshot, enforce, lease, interval=.5, stale_after=3.,
                                 fault_path=ROOT/'memory_fault.json').start()
    cache = None

    def close_cache(value):
        if value.poisoned:
            value.abort()
        else:
            value.close()
        torch.cuda.synchronize()

    try:
        model, modules, tokenizer, setup = runtime.load_model(spec.MODEL_PATH, sampler)
        with torch.inference_mode():
            cache = runtime.make_cache(modules)
            sampler()
            scorer = cpu.Scorer(modules, epsilon=model.config.text_config.rms_norm_eps)
            history_started = monotonic()
            bank, correction, calib_count = cpu.build(scorer, independent, sampler)
        if [list(row) for row in bank[1]] != cfg['bank_rows'] or cache.payload_bytes != cfg['expert_payload_bytes']:
            raise ValueError('Qwen cache or coarse placement differs from frozen plan')
        setup.update(history_setup_ms=(monotonic()-history_started)*1000,
                     slots=runtime.SLOT_COUNT, cache_bytes=cache.payload_bytes, dali_calibration_tokens=calib_count,
                     gpu_allocated_bytes=torch.cuda.memory_allocated(), gpu_reserved_bytes=torch.cuda.memory_reserved())
        save(ROOT/'attempts'/job['attempt_nonce']/'setup.json', setup)

        def stream(phase, method, ids, smoke):
            folder = ROOT/phase/method
            marker = folder/'complete.json'
            signature = digest((job['binding'], phase, method, ids))
            paths = [folder/f'{index:03d}.json' for index in range(len(ids))]
            if marker.is_file():
                saved = read_json(marker)
                if saved['binding'] != signature or saved['requests'] != len(ids):
                    raise ValueError('Stored Qwen stream differs')
                checked_outputs(ROOT, saved['files'])
                files.update(saved['files'])
                files[str(marker.relative_to(ROOT))] = sha_file(marker)
                return [read_json(p) for p in paths]
            cache.reset_stream()
            online = cpu.FineHistory(scorer, bank) if method == 'ours' else None
            output = []
            for index, (rid, result_path) in enumerate(zip(ids, paths, strict=True)):
                sampler()
                atomic_json(ROOT/'progress.json', dict(phase=phase, method=method, completed=index,
                                                      total=len(ids), updated=now()))
                item = runtime.measure(model, modules, tokenizer, cache, labels[rid], truth[rid],
                                       metadata[rid], method, scorer, online, correction, sampler,
                                       maximum=9 if smoke else 65, smoke=smoke)
                save(result_path, item)
                output.append(item)
                print(f'{phase} {method} {index+1}/{len(ids)}', flush=True)
            saved = {str(p.relative_to(ROOT)): files[str(p.relative_to(ROOT))] for p in paths}
            save(marker, dict(binding=signature, requests=len(ids), files=saved))
            return output

        def compare(phase, order, ids, smoke=False):
            streams = {method: stream(phase, method, ids, smoke) for method in order}
            for method in order:
                for item, expected in zip(streams[method], streams['demand'], strict=True):
                    comparison.verify_native(item, expected)
            counts[phase] = len(order) * len(ids)

        compare('smoke', METHODS, cfg['smoke_ids'], True)
        for i, order in enumerate(ORDERS):
            compare(f'timing/{i}', order, cfg['ids'])
            if i > 0:
                for method in METHODS[1:]:
                    for index in range(len(cfg['ids'])):
                        stamps = [read_json(ROOT/'timing'/str(j)/method/f'{index:03d}.json')['prediction_sha256']
                                  for j in (0, i)]
                        if stamps[0] != stamps[1]:
                            raise ValueError('Qwen timing changed the forecast or chosen history')
    finally:
        close_resources(cache, sampler, sys.exception(), close_slots=close_cache)
    peak = sampler.max_device_used_bytes
    check_lease(lease)
    identity = {key: job[key] for key in ('stage', 'arm', 'policy', 'round', 'binding')}
    atomic_json(ROOT/'measurement.json', dict(**identity, passed=True, files=files, counts=counts,
                requests=sum(counts.values())-counts['smoke'], peak_sample_bytes=peak, seconds=monotonic()-start))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=sum(counts.values()), at=now()))


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == deep.ENTRY else arg
            for arg in deep.launch()]


def wait_deepseek():
    from .cache_followup_queue import service_state

    publish('waiting_for_deepseek', condition=str(deep.ROOT/'complete.json'))
    while service_state(deep.UNIT)['ActiveState'] in ('active', 'activating', 'deactivating'):
        sleep(10)
    if (deep.ROOT/'complete.json').exists():
        receipt = read_json(deep.ROOT/'complete.json')
        checked_outputs(deep.ROOT, receipt['files'])
        if receipt['passed'] is not True:
            raise ValueError('DeepSeek finished without a successful receipt')


def control():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = ROOT/'complete.json'
        if done.is_file():
            checked_outputs(ROOT, read_json(done)['files'])
            return
        config = configuration()
        path = ROOT/'config.json'
        if path.is_file() and read_json(path) != config:
            raise ValueError('The frozen Qwen configuration changed')
        budget(8 << 20)
        atomic_json(path, config)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            shutil.copyfile(source, snapshot/source.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf-8')
        try:
            wait_deepseek()
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='qwen36_24g', policy='lru', round=0, binding=digest(config))
            run_stage('qwen36_24g', ROOT/'measurement.json', None, gpu=True, job=job)
            files = comparison.report(ROOT, config)
            atomic_json(done, dict(passed=True, files=files, measurement_sha256=sha_file(ROOT/'measurement.json')))
            checked_outputs(ROOT, files)
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'launch', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        control()
    elif args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
