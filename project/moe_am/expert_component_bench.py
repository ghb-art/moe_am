"""Measure fixed slots, CUDA Graph and native dispatch with a common DeepSeek LRU."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import csv
import fcntl
from functools import partial
import json
from math import isfinite
from pathlib import Path
from random import Random
import shutil
from statistics import fmean
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

from paper80_v2.resident import _derive

from . import deepseek_wildchat_ablation as prior, wildchat1600_queue as queue
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.expert_component_bench'
UNIT = 'moe-expert-components-20261211-v3'
ROOT = prior.ROOT.with_name('deepseek_expert_components_13g_v3')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
PREVIOUS = ROOT.with_name('deepseek_expert_components_13g_v1')
METHODS = dict(dynamic='按缺失分配＋Python＋eager', fixed='固定槽＋Python＋eager',
               graph='固定槽＋Python＋CUDA Graph', full='固定槽＋CUDA Graph＋C++ 调度')
SOURCES = ('expert_component_bench.py', 'expert_component_native.py', 'expert_component_runtime.py')
CHECKED_SOURCE = (*SOURCES, 'deepseek_wildchat_ablation_runtime.py', 'finemoe_residual_runtime.py',
                  'finemoe_prefill_overlap.py', 'native_finemoe_13g.py', 'token_endpoint_timing.py',
                  'finemoe_residual_80.py')
TIME = ('ttft_ms', 'prefill_ms', 'tpot_ms', 'decode_ms', 'request_ms', 'drain_ms')


def budget(additional=0):
    usage = queue.stream_budget(additional, root=ROOT, execution=EXECUTION)
    if usage['new_bytes'] + additional > 16 << 20:
        raise RuntimeError('Component ablation exceeds its 16 MiB output allowance')
    return usage


def publish(phase, **details):
    atomic_json(ROOT / 'status.json', dict(at=now(), phase=phase, **details))


launch = rebind(queue.launch, UNIT=UNIT, ENTRY=ENTRY)
stage = _derive(queue.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def prepare():
    usage = budget(8 << 20)
    directory = prior.ROOT / 'deepseek' / 'demand'
    config_path = directory / 'config.json'
    cfg, earlier = read_json(config_path), read_json(directory / 'measurement.json')
    if (earlier['binding'] != digest(cfg) or not earlier['passed']
            or (cfg['expert_slots'], cfg['expert_slot_bytes'], cfg['gpu_sample_bytes'], cfg['allocator_bytes'],
                cfg['timing_nodes'], cfg['batch_gather'], cfg['overlap_shared'], cfg['max_new_tokens'])
            != (428, 7_405_043_712, 13_000_000_000, 11_000_000_000, 5, True, True, 65)):
        raise ValueError('Frozen 428-slot demand reference differs from the intended experiment')
    source_cfg = read_json(prior.one.REFERENCE / 'config.json')
    source = Path(source_cfg['input_path'])
    if sha_file(source) != source_cfg['input_sha256']:
        raise ValueError('The fixed 80-question source changed')
    candidates = [json.loads(line) for line in source.read_text().splitlines()]
    categories = dict.fromkeys(row['category'] for row in candidates)
    if list(Counter(row['category'] for row in candidates).values()) != [10] * 8:
        raise ValueError('The fixed 80-question WildChat source changed')
    rng = Random(17)
    sampled = [row for category in categories
               for row in rng.sample([r for r in candidates if r['category'] == category], 2)]
    rng.shuffle(sampled)
    cases = []
    indexes = {request: i for i, request in enumerate(cfg['request_ids'])}
    refs = {str(config_path): sha_file(config_path), str(source): sha_file(source)}
    for row in sampled:
        rel = f"requests/{indexes[row['id']]:04d}.json"
        path = directory / rel
        expected = earlier['files'][rel]
        if expected != sha_file(path) or len(row['input_ids']) <= 1:
            raise ValueError('Missing native output reference or invalid prompt')
        cases.append(dict(row=row, reference=str(path)))
        refs[str(path)] = expected
    # Each method occupies each run position once. Each four-request stream
    # begins cold and keeps its expert cache across the four requests.
    order = list(METHODS)
    rng.shuffle(order)
    blocks = [dict(cases=cases[i*4:(i+1)*4], order=order[i:] + order[:i]) for i in range(4)]
    native_path = Path(cfg['cache_extension']).parent
    manifest = read_json(native_path / 'build.json')
    queue.checked_outputs(native_path, manifest['files'])
    src_dir = Path(__file__).parent
    sources = {name: sha_file(src_dir / name) for name in CHECKED_SOURCE}
    snapshot = EXECUTION / 'source'
    snapshot.mkdir(parents=True, exist_ok=True)
    for name, expected in sources.items():
        path = snapshot / name
        if not path.exists():
            shutil.copyfile(src_dir / name, path)
        if sha_file(path) != expected:
            raise ValueError(f'Frozen source differs in {name}')
    fields = ('allocator_bytes', 'gpu_sample_bytes', 'expert_slots', 'expert_slot_bytes', 'model_directory',
              'model_revision', 'model_index_sha256', 'author_path', 'timing_nodes', 'batch_gather', 'overlap_shared',
              'max_new_tokens')
    result = dict({k: cfg[k] for k in fields}, blocks=blocks, seed=17, source_hashes=sources,
                  allocator_bytes=11_800_000_000,
                  cuda_allocator_conf='expandable_segments:True',
                  references=refs, frozen_native=str(native_path), native_hashes=manifest['files'])
    path = ROOT / 'config.json'
    if path.is_file():
        if result != read_json(path):
            raise ValueError('Frozen experiment configuration changed')
    else:
        atomic_json(path, result)
        atomic_json(ROOT / 'capacity_preflight.json', usage)
    return result


def build():
    from .expert_component_native import build as compile_cache

    cfg = read_json(ROOT / 'config.json')
    frozen = Path(cfg['frozen_native'])
    queue.checked_outputs(frozen, cfg['native_hashes'])
    queue.checked_outputs(Path(__file__).parent, cfg['source_hashes'])
    folder = EXECUTION / 'native' / uuid4().hex
    binary = compile_cache(frozen, folder)
    atomic_json(ROOT / 'build_complete.json', dict(passed=True, binary=str(binary), sha256=sha_file(binary),
                manifest_sha256=sha_file(folder / 'build.json'), binding=digest(cfg)))


def reuse_native_build(cfg):
    previous = PREVIOUS / 'build_complete.json'
    owner_path = PREVIOUS / 'owners/components-build.json'
    if not previous.is_file() or not owner_path.is_file():
        return False
    proof, ownership = read_json(previous), read_json(owner_path)
    old_cfg = read_json(PREVIOUS / 'config.json')
    name = 'expert_component_native.py'
    if (not proof['passed'] or proof['binding'] != digest(old_cfg) or sha_file(previous) != ownership['sha256']
            or not queue.usable(Path(ownership['attempt']), False)
            or old_cfg['source_hashes'][name] != cfg['source_hashes'][name]
            or old_cfg['native_hashes'] != cfg['native_hashes']):
        return False
    location = Path(proof['binary']).parent
    manifest = location / 'build.json'
    if sha_file(manifest) != proof['manifest_sha256']:
        raise ValueError('The reusable native build manifest changed')
    queue.checked_outputs(location, read_json(manifest)['files'])
    receipt = dict(proof, binding=digest(cfg), reused_from=str(previous), owner_sha256=sha_file(owner_path))
    target = ROOT / 'build_complete.json'
    if target.exists() and read_json(target) != receipt:
        raise ValueError('The reusable native build changed between attempts')
    if not target.exists():
        atomic_json(target, receipt)
    return True


def result_path(block, method):
    return ROOT / 'formal' / f'{block:02d}_{method}.json'


def results(cfg):
    rows, files = [], {}
    for block, item in enumerate(cfg['blocks']):
        for method in item['order']:
            path = result_path(block, method)
            if not path.exists():
                continue
            receipt = read_json(path)
            if (receipt['binding'] != digest(cfg) or receipt['method'] != method or receipt['block'] != block
                    or [r['id'] for r in receipt['rows']] != [s['row']['id'] for s in item['cases']]):
                raise ValueError('Unmatched component receipt')
            rows.extend(receipt['rows'])
            files[str(path.relative_to(ROOT))] = sha_file(path)
    return rows, files


def worker(path):
    import pynvml

    from .native_baselines_13g import child
    from .wildchat1600_runtime import environment

    job, cfg = read_json(path), read_json(ROOT / 'config.json')
    if job['binding'] != digest(cfg):
        raise ValueError('Unexpected component job identity')
    check_lease(job['lease_path'])
    attempt = EXECUTION / 'workers' / job['attempt_nonce']
    attempt.mkdir(parents=True)
    env = environment(SimpleNamespace(cfg=cfg, family='deepseek', method='components'))
    peak, start = 0, monotonic()
    pynvml.nvmlInit()
    dev = pynvml.nvmlDeviceGetHandleByIndex(0)

    def sample():
        nonlocal peak
        peak = max(peak, int(pynvml.nvmlDeviceGetMemoryInfo(dev).used))
        if peak > cfg['gpu_sample_bytes']:
            raise RuntimeError(f'Exceeded sampled 13 GB GPU budget: {peak}')

    try:
        child([sys.executable, '-B', '-m', ENTRY, 'engine', '--job', str(path)], attempt / 'engine.log',
              env, job['lease_path'], sample)
    finally:
        atomic_json(attempt / 'sample_peak.json', dict(peak_sample_bytes=peak, error=repr(sys.exception())))
        pynvml.nvmlShutdown()
    rows, files = results(cfg)
    if len(rows) != 64:
        raise ValueError('Incomplete component timing')
    attempts = {row['attempt'] for row in rows} | {job['attempt_nonce']}
    peak = max(read_json(EXECUTION / 'workers' / nonce / 'sample_peak.json')['peak_sample_bytes']
               for nonce in attempts)
    atomic_json(ROOT / 'measurement.json', dict(passed=True, requests=len(rows), files=files,
                seconds=monotonic()-start, peak_sample_bytes=peak,
                **{k: job[k] for k in ('stage', 'policy', 'arm', 'round', 'binding')}))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=len(rows), at=now()))


def verify_item(item, expected, *, prefix=False):
    reference_ids = expected['generated_ids']
    if prefix:
        reference_ids = reference_ids[:9]
    if (item['id'] != expected['id'] or item['input_ids_sha256'] != expected['model_input_sha256']
            or item['generated_ids'] != reference_ids or
            (not prefix and item['stop_reason'] != expected['stop_reason'])):
        raise ValueError(f"The native generation changed for {item['id']}")


def engine(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch

    from . import finemoe_residual_80 as fine, native_author_workload as workload
    from .expert_component_native import install
    from .expert_component_runtime import capture_decode, initialize
    from .finemoe_prefill_overlap import audit_prefill
    from .token_endpoint_timing import hf_endpoints, timed_measure

    job, cfg = read_json(path), read_json(ROOT / 'config.json')
    proof = read_json(ROOT / 'build_complete.json')
    attempt = EXECUTION / 'workers' / job['attempt_nonce']
    binary = Path(proof['binary'])
    guard = partial(check_lease, job['lease_path'])
    guard()
    if (proof['binding'] != job['binding'] or proof['sha256'] != sha_file(binary)
            or torch.__version__ != '2.11.0+cu130'):
        raise ValueError('The frozen model runtime or native build differs')
    queue.checked_outputs(Path(__file__).parent, cfg['source_hashes'])
    queue.checked_outputs(Path('/'), {p.lstrip('/'): sha for p, sha in cfg['references'].items()})
    model_path = Path(cfg['model_directory'])
    if sha_file(model_path / 'model.safetensors.index.json') != cfg['model_index_sha256']:
        raise ValueError('The pinned checkpoint index changed')
    workload.setup_gpu(cfg)
    native = install(binary)
    started = monotonic()
    with ExitStack() as lifetime:
        lifetime.enter_context(hf_endpoints())
        model = workload.load_deepseek(model_path)
        owner, select = initialize(model, cfg, torch, native, lifetime)
        measure = timed_measure(fine.measure)
        atomic_json(attempt / 'setup.json', dict(seconds=monotonic()-started))
        measure_audit = audit_prefill(measure)
        audit = {}
        memory = {}
        for method in ('full', 'dynamic', 'fixed', 'graph'):
            guard()
            publish('smoke', method=method)
            select(method)
            seen = []
            for case in cfg['blocks'][0]['cases'][:2]:
                guard()
                item, moe_hash = capture_decode(owner, measure_audit, case['row'], 9)
                verify_item(item, read_json(Path(case['reference'])), prefix=True)
                stats = owner.summarize(item['decode_steps'])
                seen.append(dict(id=item['id'], stop=item['stop_reason'], steps=item['decode_steps'],
                                 native_sha256=digest(stats['native_ids']), moe_sha256=moe_hash,
                                 prefill_gate=item['prefill_gate_sha256'], prefill_moe=item['prefill_moe_sha256']))
            if method != 'full' and seen != audit['full']:
                raise ValueError(f'The {method} smoke changed real BF16 MoE outputs or Gate IDs')
            audit[method] = seen
            atomic_json(attempt / 'smoke.json', audit)
            reserved = torch.cuda.max_memory_reserved()
            memory[method] = dict(reserved_peak_bytes=reserved, allocated_peak_bytes=torch.cuda.max_memory_allocated())
            atomic_json(attempt / 'smoke_memory.json', memory)
            if reserved > cfg['allocator_bytes']:
                raise ValueError(f'PyTorch exceeded the frozen allocator budget in smoke: {reserved} B')

        for block, item in enumerate(cfg['blocks']):
            for method in item['order']:
                target = result_path(block, method)
                if target.is_file():
                    continue
                guard()
                publish('warmup', method=method, block=block+1, completed=len(results(cfg)[0]))
                begin = monotonic()
                cache = select(method)
                measure(owner, item['cases'][0]['row'], 9)
                cache.clear()
                warmup = monotonic() - begin
                torch.cuda.reset_peak_memory_stats()
                rows = []
                for case in item['cases']:
                    guard()
                    observed = time_request(owner, cache, measure, cfg, case)
                    rows.append(dict(observed, method=method, block=block, attempt=job['attempt_nonce']))
                    publish('measuring', method=method, block=block+1,
                            completed=len(results(cfg)[0])+len(rows))
                    print(f"{method} block {block+1} request {len(rows)}/4: {observed['tpot_ms']} ms/Token", flush=True)
                reserved = torch.cuda.max_memory_reserved()
                if reserved > cfg['allocator_bytes']:
                    raise ValueError(f'PyTorch exceeded the frozen allocator budget: {reserved} B')
                atomic_json(target, dict(method=method, block=block, rows=rows, warmup_seconds=warmup,
                            binding=digest(cfg), allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                            reserved_peak_bytes=reserved))
                del cache


def time_request(owner, cache, measure, cfg, case):
    before = cache.allocator.calls if cache.allocator else 0
    item = measure(owner, case['row'], cfg['max_new_tokens'])
    steps = item['decode_steps']
    stats = owner.summarize(steps)
    expected = read_json(Path(case['reference']))
    verify_item(item, expected)
    if any(not isfinite(item[k]) or item[k] < 0 for k in TIME if steps or k not in ('decode_ms', 'tpot_ms')):
        raise ValueError('Invalid request timing')
    native_hash = digest(stats['native_ids'])
    if steps != expected['decode_steps'] or native_hash != expected['native_sha256']:
        raise ValueError(f"The real decode route changed for {item['id']}")
    copies = {key: stats[key] for key in ('prefill_demand_copies', 'decode_demand_copies', 'decode_copy_bytes')}
    allocs = cache.allocator.calls - before if cache.allocator else 0
    if stats['decode_prefetch_copies'] or (cache.allocator and allocs !=
            copies['prefill_demand_copies'] + copies['decode_demand_copies']):
        raise ValueError('Ablation H2D path or dynamic allocation count changed')
    return dict({key: item[key] for key in (*TIME, 'id', 'category', 'generated_ids', 'stop_reason', 'decode_steps')},
                request_total_ms=item['request_ms']+item['drain_ms'], native_sha256=native_hash,
                dynamic_allocations=allocs, **copies)


def paired(rows, metric, before, after):
    indexed = {(r['method'], r['id']): r for r in rows}
    blocks = [[] for _ in range(4)]
    for row in rows:
        if row['method'] == before:
            other = indexed[after, row['id']]
            a, b = metric(row), metric(other)
            if a is not None and b is not None:
                blocks[row['block']].append((a, b))
    pairs = [pair for block in blocks for pair in block]
    if not pairs:
        raise ValueError('No valid paired timing')
    a, b = map(fmean, zip(*pairs))
    savings = [tuple(x-y for x, y in block) for block in blocks if block]
    rng = Random(17)
    draws = sorted(fmean(v for block in rng.choices(savings, k=len(savings)) for v in block)
                   for _ in range(2000))
    return dict(before=a, after=b, saved=a-b, relative_percent=100*(a-b)/a,
                ci95=[draws[50], draws[1949]], pairs=len(pairs))


def report():
    cfg = read_json(ROOT / 'config.json')
    rows, files = results(cfg)
    receipt = read_json(ROOT / 'measurement.json')
    owner = read_json(ROOT / 'owners/components.json')
    if len(rows) != 64 or receipt['files'] != files or owner['sha256'] != sha_file(ROOT / 'measurement.json'):
        raise ValueError('Component results have not been sealed by the existing guard')

    def decode(r):
        return r['decode_ms'] / r['decode_steps'] if r['decode_steps'] else None

    metrics = dict(decode=decode, tpot=lambda r: r['tpot_ms'], ttft=lambda r: r['ttft_ms'],
                   request=lambda r: r['request_total_ms'], copies=lambda r: r['decode_demand_copies'])
    arms = {method: {name: fmean(v for r in rows if r['method'] == method if (v := metric(r)) is not None)
                    for name, metric in metrics.items()} for method in METHODS}
    comparisons = (('dynamic', 'fixed', '固定槽'), ('fixed', 'graph', 'CUDA Graph'),
                   ('graph', 'full', 'C++ 整层调度'), ('dynamic', 'full', '三项合用'))
    changes = {name: {key: paired(rows, metric, a, b) for key, metric in metrics.items()}
               for a, b, name in comparisons}
    target = ROOT / 'report'
    target.mkdir(exist_ok=True)
    atomic_json(target / 'metrics.json', dict(arms=arms, changes=changes, peak_sample_bytes=receipt['peak_sample_bytes']))
    with (target / 'by_request.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = [name for name in rows[0] if name != 'generated_ids'] + ['decode_ms_per_token']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(dict(r, decode_ms_per_token=decode(r)) for r in rows)

    lines = ['# DeepSeek-V2-Lite 的三项执行优化消融', '',
             'WildChat 八类各 2 题，四组共 64 次真实请求。13 GB 显存采样目标、428 槽、BF16 原生路由、'
             '相同分层 LRU 和单 H2D 流。每个四题块从冷逻辑缓存开始，块内跨请求保留权重，旋转方法顺序。'
             '所有组统一使用 11.8 GB 分配器限额、可扩展显存段和 eager prefill 专家。', '',
             '| 设置 | Decode ms/Token | TPOT ms | TTFT ms | 完整请求 s | decode 按需复制/题 |',
             '|---|---:|---:|---:|---:|---:|']
    for method, values in arms.items():
        lines.append(f"| {METHODS[method]} | {values['decode']:.3f} | {values['tpot']:.3f} | "
                     f"{values['ttft']:.3f} | {values['request']/1000:.3f} | {values['copies']:.1f} |")
    lines += ['', '| 改动 | Decode 节省 ms/Token | 相对节省 | 95% 配对区间 | 请求节省 ms |',
              '|---|---:|---:|---:|---:|']
    for name, change in changes.items():
        d, r = change['decode'], change['request']
        lines.append(f"| {name} | {d['saved']:+.3f} | {d['relative_percent']:+.2f}% | "
                     f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | {r['saved']:+.2f} |")
    lines += ['', '正值表示节省。各项收益对应表中的递增加入顺序。C++ 组将逐专家调用合并为一次整层调度，'
              '两组继续使用同一原生缓存。按缺失分配组含 GPU 目标存储分配、张量视图创建及跨流生命周期登记。', '',
              f"实际 GPU 采样峰值 {receipt['peak_sample_bytes'] / 1e9:.3f} GB。"
              '各组生成 Token、停止原因和真实 decode 专家与封存参考一致，另用短测比较 BF16 MoE 输出。'
              '区间以 4 个配对请求块重采样 2,000 次，样本量较小。', '']
    (target / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return changes


def run():
    queue.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = prepare()
        if (ROOT / 'complete.json').exists():
            queue.checked_outputs(ROOT, read_json(ROOT / 'complete.json')['files'])
            return
        publish('building')
        if not reuse_native_build(cfg):
            stage('components-build', ROOT / 'build_complete.json', ['python3', '-B', '-m', ENTRY, 'build'])
        publish('waiting_for_gpu')
        job = dict(stage='components', policy='timing', arm='components', round=0, binding=digest(cfg))
        stage('components', ROOT / 'measurement.json', None, gpu=True, job=job)
        report()
        names = ('measurement.json', 'config.json', 'report/metrics.json', 'report/summary.md', 'report/by_request.csv')
        atomic_json(ROOT / 'complete.json', dict(passed=True, files={n: sha_file(ROOT / n) for n in names}, at=now()))
        publish('complete', completed=64)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'launch', 'run', 'build', 'worker', 'engine', 'status', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action in ('engine', 'worker'):
        globals()[args.action](args.job)
    elif args.action == 'status':
        status = ROOT / 'status.json'
        print(status.read_text() if status.exists() else 'No component experiment started.')
    else:
        globals()[args.action]()


if __name__ == '__main__':
    main()
