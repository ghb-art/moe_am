"""Five public-source ports on the frozen dual-model WildChat cohort. Default action is read-only."""
import argparse
import fcntl
import json
import math
import subprocess
from contextlib import ExitStack
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch

from . import wildchat1600_queue as old
from .common import atomic_json, check_lease, digest, load_requests, now, read_json, sha_file
from .spec import BASE_IMAGE

ENTRY = 'moe_am.aligned_five'
ROOT = old.ROOT.with_name('aligned_five_v1')
EXECUTION = old.EXECUTION.with_name(ROOT.name)
PACKAGE = Path(__file__).parent
METHODS = {
    'dali': '67a0c9163339e7c994c455c9907b29a4bd3b0714',
    'finemoe': '80717e96e6f52aaad6032b8844d6973a2daccca6',
    'fate': 'f7c0eebc9648b0335c2f18a85acf88a438096480',
    'mixtral': 'ce545188b804238f0b23a59fc45e6a8f8b390c40',
    'promoe': '022f8b22dc11c5fdfbbcee831f6628c14bccf6dd',
}
INDEX = {'deepseek': 'd2cdb2f325f6682cf3ad1ad2526a9f979d857390b579380c0331d975136e0acf',
         'qwen': '41b9356101ebf8e7519e150dc811f80c4226e727301fbb032b890f006ed0be83'}
HISTORY = Path('/opt/moe/data/prompts/c4_en_validation_64.jsonl')
STREAM = '59b08f9e7bd69230a66d1c13d3a7b517fe0d03ae2ffafbc0d1be3982efc88d1d'
KEYS = ('stage', 'policy', 'arm', 'round', 'binding')


def module(method):
    if method not in METHODS:
        raise ValueError('Method is outside the five-method experiment')
    return import_module('.aligned_'+method, __package__)


@lru_cache(maxsize=1)
def inputs():
    rows, stream = old.cohort()
    if stream['rows_sha256'] != STREAM or sha_file(HISTORY) != '1dffae1f56f4b153a8888d0d27b7aed06ca198a7146eca6331e8c6cb316b1f86':
        raise ValueError('Frozen evaluation or calibration corpus changed')
    history = load_requests(HISTORY)
    from .aligned_finemoe import check_split
    check_split(SimpleNamespace(rows=rows, history=history, options={}))
    if len(history) != 64:
        raise ValueError('Expected independent C4 history')
    return rows, stream, history


@lru_cache(maxsize=2)
def fingerprints(family):
    rows = inputs()[0]
    if family == 'deepseek':
        # The old dataset uses compact JSON. All new adapters emit common.digest instead.
        return [digest(row['input_ids']) for row in rows]
    if family != 'qwen':
        raise ValueError(family)
    root = old.ROOT/'qwen/accuracy'
    path = root/'measurement.json'
    if sha_file(path) != '2d5ccf133005ceea0fe9d8665ff5916e84faa14a33ca22f115d44f5bf0ef0570':
        raise ValueError('Frozen Qwen token reference changed')
    # Read only input identity, never use old timings, predictions or answers.
    proof = read_json(path)
    old.checked_outputs(root, proof['files'])
    expected = []
    for i, row in enumerate(rows):
        name = f'requests/{i:04d}.json'
        item = read_json(root/name)
        if (name not in proof['files'] or item['id'] != row['id'] or item['index'] != i
                or item['source_input_sha256'] != row['input_ids_sha256']):
            raise ValueError('Qwen request mismatch')
        expected.append(item['model_input_sha256'])
    return expected


def predictors(family):
    return EXECUTION/'assets'/'promoe'/family


def verified_bank(family):
    folder, label = location(family, 'finemoe', False, True)
    stamp = ROOT/'owners'/f'{label}.json'
    if not stamp.exists():
        raise ValueError(f'FineMoE {family}: run launch --prepare before evaluation')
    owner = read_json(stamp)
    proof = read_json(folder/'measurement.json')
    cfg = read_json(folder/'config.json')
    attempt = Path(owner['attempt'])
    if (owner['sha256'] != sha_file(folder/'measurement.json')
            or owner['proof'] != str(folder/'measurement.json')
            or owner['terminal_sha256'] != sha_file(attempt/'terminal.json')
            or owner['release_sha256'] != sha_file(attempt/'release.json')
            or read_json(attempt/'complete.json').get('passed') is not True
            or owner['gpu'] is not True or not old.usable(Path(owner['attempt']), True)
            or proof['passed'] is not True or proof['stage'] != label or proof['requests'] != 64
            or proof['binding'] != digest(cfg) or not cfg['prepare'] or cfg['family'] != family
            or cfg['method'] != 'finemoe' or cfg['public_commit'] != METHODS['finemoe']
            or cfg['rows_sha256'] != STREAM or cfg['budget_bytes'] != old.MODELS[family][2]
            or proof['peak_sample_bytes'] > cfg['budget_bytes']):
        raise ValueError('Invalid FineMoE preparation receipt')
    old.checked_outputs(folder, proof['files'])
    root = folder/'attempts'/proof['attempt']
    bank = root/'maps'
    for path in (bank/'maps.npz', bank/'manifest.json', root/'memory.json', root/'settings.json', folder/'config.json'):
        if str(path.relative_to(folder)) not in proof['files']:
            raise ValueError('Incomplete FineMoE preparation receipt')
    manifest = module('finemoe').verify_maps(family, bank)
    if manifest != read_json(root/'settings.json'):
        raise ValueError('Wrong FineMoE map metadata')
    return dict(map_dir=str(bank), map_manifest_sha256=digest(manifest),
                map_size=manifest['map_size'], peak_sample_bytes=proof['peak_sample_bytes'])


def configuration(family, method, smoke, prepare=False):
    if prepare and (smoke or method != 'finemoe'):
        raise ValueError('Preparation uses only independent FineMoE history')
    rows, stream, history = inputs()
    name, model, cap, top_k, _ = old.MODELS[family]
    if sha_file(model/'model.safetensors.index.json') != INDEX[family]:
        raise ValueError('Model index changed')
    if method not in METHODS or not (PACKAGE/f'aligned_{method}.py').is_file():
        raise ValueError('Missing method implementation')
    files = {p.name:sha_file(p) for p in PACKAGE.glob('aligned_*.py')
             if p.stem.startswith(('aligned_five', 'aligned_'+method))}
    dependencies = ['common','wildchat1600_queue','cache_followup_queue','gamma_async_guard',
                    'deepseek_13gb_native_smoke_v5','cache_transfer_probe','prefetch_p75_cache','retrace_qwen_nvml_recovery',
                    'paper_wildchat_supervisor','collector','adapters','local_single_thread_worker']
    dependencies.append('qwen36_grouped_runtime' if family == 'qwen' else 'native_author_workload')
    if method == 'dali':
        dependencies += ['native_dali_author_80', 'dali_release_1600','dali_release_repair',
                         'dali_release_runtime','retrace_review_dali','paper_baselines_dali',
                         'qwen36_wildchat_other','token_endpoint_timing']
    for dep in dependencies:
        files[dep+'.py'] = sha_file(PACKAGE/(dep+'.py'))
    options = {}
    if method == 'finemoe':
        options.update(history_sha256=digest(history), history_max_tokens=16)
        if not prepare:
            bank = verified_bank(family)
            options.update(map_dir=bank['map_dir'], map_manifest_sha256=bank['map_manifest_sha256'])
    if method == 'promoe':
        from .aligned_promoe_train import verify
        manifest = verify(predictors(family), family)
        if manifest['source_order_sha256'] != stream['order_sha256']:
            raise ValueError('ProMoE split was not verified against this cohort')
        options.update(predictors_sha256=digest(manifest))
    if not prepare:
        files['aligned_retention.py'] = sha_file(PACKAGE/'aligned_retention.py')
    count = 2 if smoke else len(rows)
    return dict(schema=1, family=family, model=name, model_directory=str(model),
                model_index_sha256=INDEX[family], method=method, public_commit=METHODS[method],
                image=BASE_IMAGE, sources=files, options=options, budget_bytes=cap, top_k=top_k,
                rows_sha256=STREAM, order_sha256=stream['order_sha256'],
                token_stream_sha256=digest(fingerprints(family)[:count]),
                requests=len(history) if prepare else count, smoke=smoke, prepare=prepare, batch_size=1, max_new_tokens=65)


def preflight(family, method, smoke, prepare=False):
    adapter = module(method)
    if not callable(adapter.run):
        raise ValueError('Missing run(context)')
    if method == 'dali':
        adapter.verify(family)
    elif method == 'finemoe':
        adapter.verify_source(adapter.UPSTREAM)
    elif method == 'mixtral':
        adapter.verify_source()
    elif method == 'fate':
        for filename in adapter.vendor.FILES:
            adapter.vendor.source(filename)
    for src, _ in extra_mounts(family, method):
        if not Path(src).exists():
            raise FileNotFoundError(src)
    return configuration(family, method, smoke, prepare)


def receipt(index, row, result, expected, binding, nonce):
    ids = result['generated_ids']
    steps = result['decode_steps']
    actual = result.get('model_input_sha256')
    if 'input_ids' in result:
        actual = digest(result['input_ids'])
        if result.get('model_input_sha256', actual) != actual:
            raise ValueError('Conflicting input fingerprints')
    if (expected != actual or not isinstance(ids, list) or not 1 <= len(ids) <= 65
            or any(type(t) is not int or t < 0 for t in ids)
            or type(steps) is not int or steps != len(ids)-1
            or result['stop_reason'] not in ('eos','length','max_new_tokens')
            or (result['stop_reason'] != 'eos' and len(ids) != 65)):
        raise ValueError(f'Invalid request, generation or stop at index {index}')
    times = [result['prefill_ms'], result['request_ms']]
    if steps:
        times.append(result['decode_ms'])
    elif result['decode_ms'] not in (None, 0):
        raise ValueError('Decode time without decode tokens')
    if (any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in times)
            or result['prefill_ms'] + (result['decode_ms'] or 0) > result['request_ms'] + 1e-5):
        raise ValueError('Invalid time measurement')
    payload = {k:v for k,v in result.items() if k != 'input_ids'}
    payload.update(index=index, id=row['id'], category=row['category'], model_input_sha256=actual,
                   source_input_sha256=row['input_ids_sha256'], binding=binding, attempt=nonce)
    return payload


def measure(cfg, job, output, guard):
    rows, _, history = inputs()
    rows = rows[:cfg['requests']]
    expected = fingerprints(cfg['family'])
    records = []
    def emit(row, result):
        i = len(records)
        if i >= len(rows) or row['id'] != rows[i]['id']:
            raise ValueError('Adapter changed evaluation order or repeated a request')
        data = receipt(i, rows[i], result, expected[i], job['binding'], job['attempt_nonce'])
        atomic_json(output/f'{i:04d}.json', data)
        records.append(data)
        if len(records) % 20 == 0:
            progress('measuring', stage=job['stage'], completed=len(records), total=len(rows))
    ctx = SimpleNamespace(family=cfg['family'], model_path=Path(cfg['model_directory']), output=output,
                          rows=rows, history=history if cfg['method']=='finemoe' else [],
                          options=cfg['options'], budget_bytes=cfg['budget_bytes'],
                          max_new_tokens=cfg['max_new_tokens'], guard=guard, emit=emit)
    settings = module(cfg['method']).run(ctx)
    if len(records) != len(rows) or not isinstance(settings, dict):
        raise ValueError('Missing generation results or method settings')
    atomic_json(output/'settings.json', settings)
    return records


def prepare_bank(cfg, output, guard):
    rows, _, history = inputs()
    ctx = SimpleNamespace(family=cfg['family'], model_path=Path(cfg['model_directory']), output=output,
                          rows=rows, history=history, options=dict(cfg['options'], map_dir=str(output/'maps')),
                          budget_bytes=cfg['budget_bytes'], max_new_tokens=cfg['max_new_tokens'], guard=guard)
    settings = module('finemoe').prepare(ctx)
    atomic_json(output/'settings.json', settings)
    return history


def location(family, method, smoke, prepare=False):
    if prepare:
        return ROOT/'assets'/family/'finemoe', f'af-build-{family}-finemoe'
    role = 'smoke' if smoke else 'formal'
    return ROOT/role/family/method, f'af-{role}-{family}-{method}'


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    from .retrace_qwen_nvml_recovery import nvml_reader
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .prefetch_p75_cache import enforce_device_limit
    job = read_json(path)
    check_lease(job['lease_path'])
    prepare = job.get('prepare', False)
    folder, label = location(job['family'], job['method'], job['smoke'], prepare)
    cfg = configuration(job['family'], job['method'], job['smoke'], prepare)
    if job['stage'] != label or digest(cfg) != job['binding'] or cfg != read_json(folder/'config.json'):
        raise ValueError('Worker received mismatched code, data or settings')
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(17)
    def enforce(snapshot, *, initial=False):
        enforce_device_limit(snapshot, initial=initial)
        if snapshot['used_bytes']+(1 << 20) > cfg['budget_bytes']:
            raise RuntimeError('Whole-device budget exceeded')
    output = folder/'attempts'/job['attempt_nonce']
    output.mkdir(parents=True, exist_ok=False)
    progress('building_expert_maps' if prepare else 'starting_measurement', stage=label)
    with ExitStack() as lifetime:
        guard = SampledMemoryGuard(nvml_reader(lifetime), enforce, job['lease_path'], fault_path=output/'fault.json').start()
        try:
            rows = prepare_bank(cfg, output, guard) if prepare else measure(cfg, job, output, guard)
            torch.cuda.synchronize()
            guard()
        finally:
            observation = guard.stop()
    observation.update(sampler='direct NVML', sample_interval_s=guard.interval, stale_after_s=guard.stale_after)
    atomic_json(output/'memory.json', observation)
    files = {str(p.relative_to(folder)):sha_file(p) for p in output.glob('*.json')}
    if prepare:
        for filename in ('maps.npz', 'manifest.json'):
            p = output/'maps'/filename
            files[str(p.relative_to(folder))] = sha_file(p)
    files['config.json'] = sha_file(folder/'config.json')
    proof = {k:job[k] for k in KEYS}
    atomic_json(folder/'measurement.json', dict(proof, passed=True, files=files, requests=len(rows),
                peak_sample_bytes=guard.max_device_used_bytes, attempt=job['attempt_nonce']))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=len(rows), at=now()))


def extra_mounts(family, method):
    adapter = module(method)
    mounts = list(getattr(adapter, 'mounts', lambda: [])())
    if method == 'promoe':
        from .aligned_promoe_train import WEIGHTS
        mounts.append((str(predictors(family)), str(WEIGHTS/family)))
    return mounts


def docker_options(family, method, original):
    from . import gamma_async_guard
    adapter = module(method)
    mounts = extra_mounts(family, method)
    env = {'HF_HUB_OFFLINE':'1', 'TOKENIZERS_PARALLELISM':'false',
           'HOME':'/tmp', 'TRITON_CACHE_DIR':'/tmp/triton', 'HF_HOME':'/tmp/aligned-hf', 'OMP_NUM_THREADS':'1',
           'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
    if method == 'finemoe':
        if family == 'qwen':
            # Prefault host pages outside the CUDA registration lock.
            env['PYTORCH_ALLOC_CONF'] = 'pinned_use_cuda_host_register:True,pinned_num_register_threads:2'
        lib = '/usr/local/lib/python3.12/site-packages'
        env['LD_LIBRARY_PATH'] = f'{lib}/torch/lib:{lib}/nvidia/cu13/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64'
    if hasattr(adapter, 'environment'):
        env.update(adapter.environment(family))
    def build(monitor, argv, **options):
        with patch.object(monitor, 'extra_mounts', [*monitor.extra_mounts,
                                                   *((str(s),str(t),True) for s,t in mounts)]):
            command = original(monitor, argv, **options)
        i = command.index(BASE_IMAGE)
        command[i:i] = ['--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=2048m']
        i += 2
        for key, value in env.items():
            if any(v.startswith(key+'=') for v in command[:i]):
                command[next(k for k,v in enumerate(command[:i]) if v.startswith(key+'='))] = key+'='+value
            else:
                command[i:i] = ['-e', key+'='+value]
                i += 2
        return command
    return patch.object(gamma_async_guard, 'build_gpu_command', build)


def budget(additional=0):
    return old.stream_budget(additional, root=ROOT, execution=EXECUTION)


def progress(phase, **details):
    atomic_json(ROOT/'status.json', dict(phase=phase, at=now(), **details))


def stage_for(model_path):
    from paper80_v2.resident import _derive
    return _derive(old.stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
        ('from .paper1600_run_control import MODEL_PATH', 'MODEL_PATH = model_path'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=progress, model_path=model_path)


def execute(cfg):
    from . import gamma_async_guard
    family, method, smoke = cfg['family'], cfg['method'], cfg['smoke']
    prepare = cfg.get('prepare', False)
    folder, label = location(family, method, smoke, prepare)
    if prepare and (ROOT/'owners'/f'{label}.json').is_file():
        return verified_bank(family)
    budget((64 if prepare else 32) << 20)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'config.json'
    if path.exists() and read_json(path) != cfg:
        raise ValueError(f'Cannot combine incompatible runs in {folder}')
    if not path.exists():
        atomic_json(path, cfg)
    if not prepare and (ROOT/'owners'/f'{label}.json').is_file():
        return finalize(family, method, smoke)
    job = dict(stage=label, policy='timing', arm=label, round=0, binding=digest(cfg), prepare=prepare,
               family=family, method=method, smoke=smoke)
    progress('waiting_for_admission', stage=label)
    with docker_options(family, method, gamma_async_guard.build_gpu_command):
        stage_for(Path(cfg['model_directory']))(label, folder/'measurement.json', None, gpu=True, job=job)
    if prepare:
        return verified_bank(family)
    return finalize(family, method, smoke)


def finalize(family, method, smoke):
    from .aligned_retention import compact
    folder, _ = location(family, method, smoke)
    summary = report_one(family, method, smoke)
    if summary is None:
        raise ValueError('Missing owner after execution')
    return compact(folder, read_json(folder/'measurement.json'), summary)


def report_one(family, method, smoke):
    folder, label = location(family, method, smoke)
    owner = ROOT/'owners'/f'{label}.json'
    if not owner.is_file():
        return None
    meta = read_json(owner)
    path = folder/'measurement.json'
    cfg, proof = read_json(folder/'config.json'), read_json(path)
    size = 2 if smoke else old.COUNT
    if (meta['sha256'] != sha_file(path) or not old.usable(Path(meta['attempt']), True)
            or not proof['passed'] or proof['stage'] != label or proof['requests'] != size
            or proof['binding'] != digest(cfg) or cfg['method'] != method or cfg['family'] != family
            or cfg['smoke'] != smoke or cfg['public_commit'] != METHODS[method]
            or cfg['rows_sha256'] != STREAM or cfg['budget_bytes'] != old.MODELS[family][2]
            or proof['peak_sample_bytes'] > cfg['budget_bytes']):
        raise ValueError('Unverified or incompatible run')
    from .aligned_retention import read_lock, load_compact
    with read_lock(folder):
        summary = load_compact(folder, proof)
        if summary is not None:
            return summary
        return summarize(folder, proof, family, size)


def summarize(folder, proof, family, size):
    old.checked_outputs(folder, proof['files'])
    rows = []
    for i, source in enumerate(inputs()[0][:size]):
        rel = f"attempts/{proof['attempt']}/{i:04d}.json"
        if rel not in proof['files']:
            raise ValueError('Missing request receipt')
        row = read_json(folder/rel)
        if row != receipt(i, source, row, fingerprints(family)[i], proof['binding'], proof['attempt']):
            raise ValueError('Inconsistent request receipt')
        rows.append(row)
    decode = [r['decode_ms']/r['decode_steps'] for r in rows if r['decode_steps']]
    mean = fmean(decode) if decode else None
    return dict(requests=len(rows), decode_requests=len(decode), prefill_ms=fmean(r['prefill_ms'] for r in rows),
                request_ms=fmean(r['request_ms'] for r in rows), decode_ms_per_token=mean,
                decode_tokens_per_second=1000/mean if mean else None,
                peak_sample_bytes=proof['peak_sample_bytes'], binding=proof['binding'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='plan', choices=('plan','check','launch','run','worker','report'))
    parser.add_argument('--family', choices=INDEX)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--prepare', action='store_true', help='Build only FineMoE C4 expert maps')
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action not in ('report',):
        parser.error('Legacy cohort retired. Use python3 -B -m moe_am.wc_run or moe_am.wc_queue')
    if args.action == 'worker':
        if not args.job:
            parser.error('worker requires --job')
        return worker(args.job)
    if args.prepare:
        if args.smoke or args.method not in (None,'finemoe'):
            parser.error('--prepare supports only FineMoE without --smoke')
        args.method = 'finemoe'
    pairs = [(f,m) for f in INDEX for m in METHODS if args.family in (None,f) and args.method in (None,m)]
    if args.action == 'report':
        value = {f+'/'+m:(verified_bank(f) if args.prepare else report_one(f,m,args.smoke)) for f,m in pairs}
    elif args.action == 'plan':
        rows, stream, _ = inputs()
        value = dict(stages=pairs, requests=64 if args.prepare else 2 if args.smoke else len(rows), methods=METHODS,
                     stream=stream['rows_sha256'], max_new_tokens=65, budgets={f:old.MODELS[f][2] for f in INDEX})
    else:
        configs = [preflight(f,m,args.smoke,args.prepare) for f,m in pairs]
        if args.action == 'check':
            value = {c['family']+'/'+c['method']:digest(c) for c in configs}
        elif args.action == 'launch':
            budget(32 << 20)
            command = old.deep.rebind(old.deep.launch, UNIT='moe-aligned-five-v1', ENTRY=ENTRY)()
            command.insert(1, "--collect")
            if args.family:
                command += ['--family', args.family]
            if args.method:
                command += ['--method', args.method]
            if args.prepare:
                command.append('--prepare')
            if args.smoke:
                command.append('--smoke')
            return subprocess.run(command, check=True)
        else:
            old.require_controller_limits()
            budget(32 << 20)
            EXECUTION.mkdir(parents=True, exist_ok=True)
            with (EXECUTION/'controller.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                value = {}
                for cfg in configs:
                    try:
                        value[cfg['family']+'/'+cfg['method']] = execute(cfg)
                    except Exception as error:
                        progress('failed', family=cfg['family'], method=cfg['method'],
                                 prepare=cfg['prepare'], error=str(error)[:500])
                        raise
                progress('complete', results=value)
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
