"""Isolated, platform-priority WildChat measurement. No legacy training artifacts."""
import argparse
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import fcntl
from functools import lru_cache
from importlib import import_module
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

from . import aligned_five as base, wc_data
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .spec import BASE_IMAGE

ROOT = wc_data.ROOT.with_name('wc_only_v2')
EXECUTION = base.EXECUTION.with_name(ROOT.name)
PACKAGE = Path(__file__).parent
ENTRY = 'moe_am.wc_run'
UNIT = 'moe-wildchat-only-v2'
SCHEMA = 'wildchat-only-v2'
QWEN_DALI_MEMORY = 76 << 30
QWEN_DALI_AVAILABLE = 86 << 30
FAMILIES = tuple(base.INDEX)
METHODS = ('mixtral','fate','finemoe','promoe','dali')
PREP = {'maps':'finemoe','calibrate':'promoe'}
TIERS = ('d1','d2','d3')
OLD = base.old


def module(method):
    prefix = 'wc_' if method in ('finemoe','promoe','dali') else 'aligned_'
    return import_module('.'+prefix+method, __package__)


def location(family, task, tier):
    if family not in FAMILIES or task not in (*METHODS,*PREP) or tier not in TIERS:
        raise ValueError('Invalid WildChat stage')
    role = 'assets' if task in PREP else tier
    return ROOT/role/family/task, f'wc-v2-{role}-{family}-{task}'


def resources(family, task):
    large = (family, task) == ('qwen', 'dali')
    return dict(container_memory_bytes=QWEN_DALI_MEMORY if large else 64 << 30,
                min_host_available_bytes=QWEN_DALI_AVAILABLE if large else 60 << 30,
                container_cpus=4, gpu_sample_budget_bytes=OLD.MODELS[family][2])


def budget(extra=0):
    return OLD.stream_budget(extra, root=ROOT, execution=EXECUTION)


def status(phase, **details):
    atomic_json(ROOT/'live.json',dict(phase=phase, at=now(), **details))


@lru_cache(maxsize=1)
def datasets():
    sets = {name: wc_data.load(name) for name in wc_data.SIZES}
    wc_data.validate(sets)
    return sets


@lru_cache(maxsize=2)
def tokens(family):
    full = datasets()['d3']
    if family == 'deepseek':
        return {row['id']:digest(row['input_ids']) for row in full}
    # Recompute locally instead of distributing private request fingerprints.
    if family != 'qwen':
        raise ValueError('Unexpected model family')
    from .wc_qwen_reference import reference
    return reference(full)


def accepted(family, task, tier='d2'):
    folder, label = location(family,task,tier)
    owner = read_json(ROOT/'owners'/(label+'.json'))
    attempt = Path(owner['attempt'])
    path = folder/'measurement.json'
    proof, cfg = read_json(path), read_json(folder/'config.json')
    if (cfg.get('schema') != SCHEMA or digest(cfg) != digest(configuration(family, task, tier))
            or attempt.resolve() != attempt or attempt.parent != EXECUTION/'guard/attempts'
            or not attempt.name.startswith('ecf-'+label+'_')
            or owner['proof'] != str(path) or owner['sha256'] != sha_file(path) or owner['gpu'] is not True
            or owner['terminal_sha256'] != sha_file(attempt/'terminal.json')
            or owner['release_sha256'] != sha_file(attempt/'release.json')
            or not OLD.usable(attempt, True) or read_json(attempt/'complete.json')['passed'] is not True
            or proof['binding'] != digest(cfg) or proof['stage'] != label or proof['passed'] is not True
            or proof['policy'] != 'timing' or proof['arm'] != label or proof['round'] != 0
            or proof['requests'] != wc_data.SIZES[cfg['split']] or cfg['requests'] != proof['requests']
            or not 0 < proof['peak_sample_bytes'] <= cfg['budget_bytes']):
        raise ValueError('Invalid WildChat stage receipt')
    limit = resources(family, task)['container_memory_bytes']
    applied = read_json(attempt/'applied_limits.json')
    if (applied['Memory'] != limit or applied['MemorySwap'] != limit
            or int(read_json(attempt/'kernel_limits.json')['memory.max']) != limit):
        raise ValueError('Unexpected WildChat container memory limits')
    output = folder/'attempts'/proof['attempt']
    if output.resolve().parent != folder/'attempts' or output.name != proof['attempt'] or output.is_symlink():
        raise ValueError('Invalid result directory')
    required = {'memory.json', 'settings.json'}
    if task not in PREP:
        required.add('metrics.json')
    if not all((output/name).is_file() for name in required) or any(p.is_symlink() for p in output.rglob('*')):
        raise ValueError('Missing or linked WildChat artifacts')
    expected = {'config.json'} | {str(p.relative_to(folder)) for p in output.rglob('*') if p.is_file()}
    if set(proof['files']) != expected:
        raise ValueError('Invalid artifact set')
    OLD.checked_outputs(folder, proof['files'])
    return output, cfg, proof


def options(family, task):
    if task == 'fate':
        return dict(probe_id=datasets()['calibration'][0]['id'], warmup_requests=3, warmup_preserves_arc=True)
    if task in ('maps','finemoe'):
        opts = dict(history_sha256=digest(datasets()['history']), history_max_tokens=16)
        if task == 'finemoe':
            output, _, _ = accepted(family,'maps')
            folder = output/'maps'
            info = module('finemoe').verify_maps(family,folder)
            opts.update(map_dir=str(folder), map_manifest_sha256=digest(info))
        return opts
    if task == 'dali':
        from . import wc_dali_build
        return dict(native_manifest=wc_dali_build.verify(),
                    calibration_source_sha256=sha_file(wc_dali_build.calibration_source()),
                    calibration_sha256=digest(datasets()['calibration']))
    if task == 'promoe':
        output, _, _ = accepted(family,'calibrate')
        info = module('promoe').verify(family,output)
        return dict(asset_dir=str(output), predictors_sha256=digest(info))
    return {}


def implementation(family, method):
    """Bind the active adapter and its verified upstream files, without importing torch."""
    adapter = module(method)
    if method == 'mixtral':
        from .aligned_mixtral_source import HQQ_COMMIT
        adapter.verify_source()
        commit = adapter.COMMIT
        meta = dict(source_sha256=adapter.HASHES, hqq_commit=HQQ_COMMIT,
                    attention_bits=4, routed_expert_bits=2, reduction='FP16',
                    buffers=adapter.BUFFERS, target_per_layer=adapter.LAYOUTS[family].experts // 2)
    elif method == 'fate':
        vendor = adapter.vendor
        commit = vendor.COMMIT
        for name in vendor.FILES:
            vendor.source(name)
        cfg = adapter.settings(family, OLD.MODELS[family][2])
        if vendor.warmup_count() != 3:
            raise ValueError('Unexpected upstream Fate warmup count')
        meta = dict(source_sha256=vendor.FILES, int2_rate=cfg.int2_rate,
                    calibration_sha256=digest(datasets()['calibration'][0]), cache='ARC')
    elif method == 'finemoe':
        fine = adapter.fine
        fine.verify_source(fine.UPSTREAM)
        commit = fine.COMMIT
        meta = adapter.identity(family)
    elif method == 'promoe':
        commit = adapter.trainer.SOURCE
        meta = dict(implementation='Python scheduler port', predictor='TorchScript SepPredictor',
                    calibration=adapter.identity(family))
        if hasattr(adapter, 'runtime_identity'):
            meta.update(adapter.runtime_identity(family))
    elif method == 'dali':
        from . import aligned_dali_source, wc_dali_build, wc_dali_calibration
        aligned_dali_source.sources()
        commit = aligned_dali_source.COMMIT
        meta = dict(source_sha256=aligned_dali_source.HASHES,
                    native_directory=str(wc_dali_build.ROOT), cpu_workers=3,
                    window=4, swaps=8, prefetch=4, calibration='independent WildChat',
                    calibration_batch_size=wc_dali_calibration.BATCH,
                    calibration_width=wc_dali_calibration.WIDTH,
                    calibration_source_sha256=sha_file(wc_dali_build.calibration_source()),
                    prefill_source_sha256=(sha_file(wc_dali_build.attention_source()) if family=='deepseek' else None),
                    backbone=adapter.BACKBONE[family],
                    expert_weights=('Q4_K gate/up, Q5_0 or Q8_0 down CPU / Marlin INT4 GPU' if family == 'deepseek'
                                    else 'Q8_0 CPU / Marlin INT8 GPU'))
    else:
        raise ValueError('Invalid WildChat method')
    if commit != base.METHODS[method]:
        raise ValueError('Worker and benchmark source commits differ')
    return dict(adapter=adapter.__name__, commit=commit, metadata=meta)


def configuration(family, task, tier):
    location(family,task,tier)
    method = PREP.get(task,task)
    name, model, cap, top_k, _ = OLD.MODELS[family]
    if sha_file(model/'model.safetensors.index.json') != base.INDEX[family]:
        raise ValueError('Invalid checkpoint index')
    split = {'maps':'history','calibrate':'calibration'}.get(task,tier)
    names = {'common','spec','aligned_five','wc_run','wc_data','wc_qwen_reference','wc_timing','token_endpoint_timing','collector',
             'guard','bootstrap','joint_guard','local_single_pipeline','cpu_fast_pipeline','rolling_exit',
             'history_prediction','coarse_1000_layer1','c4_guarded_docker_v1','paper1600_run_control',
             'wildchat1600_queue','cache_followup_queue','gamma_async_guard','deepseek_13gb_native_smoke_v5',
             'retrace_qwen_nvml_recovery','prefetch_p75_cache','adapters','cache_transfer_probe',
             'qwen36_grouped_runtime' if family == 'qwen' else 'native_author_workload'}
    for prefix in ('aligned_', 'wc_'):
        names.update(p.stem for p in PACKAGE.glob(prefix+method+'*.py'))
    names.update(('local_single_thread_worker','cuda_driver_uuid','qwen36_collect'))
    if method == 'dali':
        names.update(('native_dali_paper_80','dali_release_repair','qwen36_wildchat_other'))
        names.update(('native_dali_author_80','dali_release_1600','dali_release_runtime','retrace_review_dali'))
    files = {key:sha_file(PACKAGE/(key+'.py')) for key in sorted(names)}
    for rel in ('paper80_v2/resident.py', 'coarse1000_sampled_v1/runtime.py'):
        files[rel] = sha_file(PACKAGE.parent/rel)
    sidecars = {p.name:sha_file(p) for p in sorted(model.iterdir())
                if p.is_file() and (p.name.endswith('.json') or p.name in ('merges.txt','tokenizer.model'))}
    rows = datasets()[split]
    return dict(schema=SCHEMA, input_directory=str(wc_data.INPUTS), family=family,
                model=name, model_directory=str(model), model_index_sha256=base.INDEX[family],
                checkpoint_metadata_sha256=sidecars, implementation=implementation(family,method),
                resources=resources(family,task), generation='independent greedy requests, natural EOS',
                timing='CPU input IDs ready to first and last CPU token, drain separate',
                task=task,method=method,split=split, dataset_manifest=wc_data.MANIFEST,
                row_order=digest([r['id'] for r in rows]),requests=len(rows),
                input_stream=digest([tokens(family)[r['id']] for r in rows]) if task not in PREP else None,
                budget_bytes=cap,top_k=top_k,batch_size=1,max_new_tokens=65,public_commit=base.METHODS[method],
                image=BASE_IMAGE,sources=files,options=options(family,task))


def validate_metrics(row):
    first, span, end = row['ttft_ns'], row['token_span_ns'], row['e2e_ns']
    n = row['decode_steps']
    times = [row[k] for k in ('ttft_ms', 'e2e_ms', 'request_ms', 'drain_ms')]
    if n:
        times.append(row['tpot_ms'])
    if (any(type(v) is not int for v in (first,span,end,n))
            or any(type(v) not in (float,int) or not math.isfinite(v) for v in times)
            or first <= 0 or span < 0 or first+span != end or not 0 <= n <= 64 or (n==0) != (span==0)
            or first/1e6 != row['ttft_ms'] or end/1e6 != row['e2e_ms']
            or row['tpot_ms'] != (span/n/1e6 if n else None)
            or not math.isclose(row['request_ms'],row['e2e_ms']+row['drain_ms'],abs_tol=1e-6)
            or not math.isfinite(row['drain_ms']) or row['drain_ms'] < 0):
        raise ValueError('Invalid token endpoints')


def process(cfg, job, output, guard):
    task, family = cfg['task'],cfg['family']
    rows = datasets()['d3' if task in PREP else cfg['split']]
    history = datasets()['history'] if task in ('maps','finemoe') else datasets()['calibration'] if task=='calibrate' else []
    opts = dict(cfg['options'])
    if task=='maps':
        opts['map_dir'] = str(output/'maps')
    records = []
    def emit(row, result):
        i=len(records)
        if task in PREP or i>=len(rows) or row['id']!=rows[i]['id']:
            raise ValueError('Out-of-order request')
        data = base.receipt(i,rows[i],result,tokens(family)[row['id']],job['binding'],job['attempt_nonce'])
        validate_metrics(data)
        data['output_sha256']=digest(data.pop('generated_ids'))
        # Persist only timing, IDs, token counts and numerical counters, never raw generated text.
        records.append(data)
        if i==0 or (i+1)%5==0:
            status('measuring',stage=job['stage'],completed=i+1,total=len(rows),attempt=job['attempt_nonce'],
                   last_ms={k:data[k] for k in ('ttft_ms','tpot_ms','e2e_ms')})
    ctx=SimpleNamespace(family=family,model_path=Path(cfg['model_directory']),rows=rows,history=history,
                        output=output,guard=guard,emit=emit,options=opts,budget_bytes=cfg['budget_bytes'],max_new_tokens=65)
    adapter=module(cfg['method'])
    if task == 'dali':
        from . import wc_dali_build
        if opts.get('native_manifest') != wc_dali_build.verify():
            raise ValueError('DALI native extensions changed after configuration')
    if task=='maps':
        settings=adapter.prepare(ctx)
        if settings!=adapter.verify_maps(family,output/'maps'):
            raise ValueError('Inconsistent map')
    elif task=='calibrate':
        settings=adapter.collect(ctx)
        adapter.verify(family,output)
    else:
        if task == 'fate':
            with patch.object(adapter, 'PROMPT', datasets()['calibration'][0]['prompt']):
                settings=adapter.run(ctx)
            warmup = settings['warmup']
            if (warmup['probe_id'] != opts['probe_id'] or warmup['requests'] != opts['warmup_requests']
                    or warmup['preserves_arc'] is not True or warmup['excluded_from_metrics'] is not True):
                raise ValueError('Invalid Fate warmup receipt')
        else:
            settings=adapter.run(ctx)
        if len(records)!=cfg['requests']:
            raise ValueError('Incomplete timing run')
        atomic_json(output/'metrics.json',records)
        records.clear()
    if not isinstance(settings,dict):
        raise ValueError('Missing method configuration')
    atomic_json(output/'settings.json',settings)


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    from .retrace_qwen_nvml_recovery import nvml_reader
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .prefetch_p75_cache import enforce_device_limit
    job=read_json(path)
    check_lease(job['lease_path'])
    args = job['family'],job['task'],job['tier']
    folder,label=location(*args)
    cfg=configuration(*args)
    if label!=job['stage'] or digest(cfg)!=job['binding'] or cfg!=read_json(folder/'config.json'):
        raise ValueError('Stale code, inputs or model')
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(17)
    def enforce(snapshot, *, initial=False):
        enforce_device_limit(snapshot,initial=initial)
        if snapshot['used_bytes']+(1<<20) > cfg['budget_bytes']:
            raise RuntimeError('Whole-device budget exceeded')
    output=folder/'attempts'/job['attempt_nonce']
    output.mkdir(parents=True,exist_ok=False)
    status('collecting' if cfg['task'] in PREP else 'loading',stage=label,attempt=job['attempt_nonce'])
    with ExitStack() as lifetime:
        guard=SampledMemoryGuard(nvml_reader(lifetime),enforce,job['lease_path'],fault_path=output/'fault.json').start()
        try:
            process(cfg,job,output,guard)
            torch.cuda.synchronize()
            guard()
        finally:
            observation=guard.stop()
    atomic_json(output/'memory.json',observation)
    files={str(p.relative_to(folder)):sha_file(p) for p in output.rglob('*') if p.is_file()}
    files['config.json']=sha_file(folder/'config.json')
    proof={k:job[k] for k in base.KEYS}
    atomic_json(folder/'measurement.json',dict(proof,passed=True,files=files,requests=cfg['requests'],
                peak_sample_bytes=guard.max_device_used_bytes,attempt=job['attempt_nonce']))
    atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],
                stage=job['hint_stage'],resources_closed=True,completed=cfg['requests'],at=now()))


def mounts(family, method):
    return list(getattr(module(method), 'mounts', lambda:[])())


_docker_options = OLD.deep.rebind(base.docker_options, module=module, extra_mounts=mounts)
stage_for = OLD.deep.rebind(base.stage_for, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, progress=status)


@contextmanager
def docker_options(family, method, original):
    """Keep the standard guard intact outside this controller's Qwen DALI stage."""
    if (family, method) != ('qwen', 'dali'):
        with _docker_options(family, method, original):
            yield
        return
    from paper80_v2.resident import _derive
    from . import guard, local_single_pipeline

    # The monitor imports admission_allowed by name. Both wait calls must
    # retain the platform checks, freshness, idle window and GPU thresholds.
    admit = local_single_pipeline.admission_allowed
    def admission(state, idle_seconds, gpu=False):
        return admit(state, idle_seconds, gpu) and (
            not gpu or state.get('host_available_bytes', 0) >= QWEN_DALI_AVAILABLE)

    # Keep all CPU and block-device checks on the actual Docker and kernel
    # readings. _derive rejects a changed or missing edit site.
    edit = (('(64 if gpu else 4) << 30', '(QWEN_DALI_MEMORY if gpu else 4 << 30)'),)
    verify = _derive(guard.verify_limits, edit, QWEN_DALI_MEMORY=QWEN_DALI_MEMORY)
    kernel = _derive(guard.kernel_limits, edit, QWEN_DALI_MEMORY=QWEN_DALI_MEMORY)
    def verify_container(host, gpu):
        verify(host, gpu)
        if gpu and host.get('MemorySwap') != QWEN_DALI_MEMORY:
            raise RuntimeError('Unexpected Qwen DALI swap allowance')

    def build(monitor, argv, **kwargs):
        cmd = original(monitor, argv, **kwargs)
        prefix = cmd[:cmd.index(BASE_IMAGE)]
        for key in ('--memory', '--memory-swap'):
            if prefix.count(key) != 1 or prefix[prefix.index(key)+1] != '64g':
                raise RuntimeError('Unexpected GPU container memory arguments')
            cmd[prefix.index(key)+1] = f'{QWEN_DALI_MEMORY >> 30}g'
        return cmd

    with (patch.object(local_single_pipeline, 'admission_allowed', admission),
          patch.multiple(guard, admission_allowed=admission, verify_limits=verify_container, kernel_limits=kernel),
          _docker_options(family, method, build)):
        yield


def preflight(family,task,tier):
    cfg = configuration(family,task,tier)
    method = cfg['method']
    for src, _ in mounts(family,method):
        if not Path(src).exists():
            raise FileNotFoundError(src)
    return cfg


def execute(family,task,tier='d2'):
    from . import gamma_async_guard
    folder, label = location(family,task,tier)
    if not (ROOT/'owners'/(label+'.json')).exists():
        cfg = preflight(family,task,tier)
        budget((330 if task=='calibrate' else 64 if task=='maps' else 32)<<20)
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/'config.json'
        if path.exists() and read_json(path)!=cfg:
            raise ValueError('Mismatch with existing stage: '+label)
        if not path.exists():
            atomic_json(path,cfg)
        job = dict(stage=label,policy='timing',arm=label,round=0,binding=digest(cfg),family=family,task=task,tier=tier)
        status('waiting_for_admission',stage=label)
        with docker_options(family,cfg['method'],gamma_async_guard.build_gpu_command):
            stage_for(Path(cfg['model_directory']))(label,folder/'measurement.json',None,gpu=True,job=job)
    output,cfg,proof = accepted(family,task,tier)
    if task == 'maps':
        module('finemoe').verify_maps(family,output/'maps')
    elif task == 'calibrate':
        module('promoe').verify(family,output)
    else:
        records = read_json(output/'metrics.json')
        if len(records) != proof['requests']:
            raise ValueError('Invalid request count')
        for row in records:
            validate_metrics(row)
    value = dict(stage=label,requests=proof['requests'],binding=proof['binding'],output=str(output))
    status('accepted',**value)
    return value


def run(family,task,tier):
    OLD.require_controller_limits()
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return execute(family,task,tier)
        except Exception as exc:
            status('failed',stage=location(family,task,tier)[1],error=str(exc)[:500])
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','run','launch','worker','verify'))
    parser.add_argument('--family', choices=FAMILIES)
    parser.add_argument('--task',choices=(*METHODS,*PREP))
    parser.add_argument('--tier',choices=TIERS,default='d2')
    parser.add_argument('--job',type=Path)
    a=parser.parse_args()
    if a.action=='worker':
        if not a.job:
            parser.error('Missing --job')
        return worker(a.job)
    if not a.task or not a.family:
        parser.error('Specify --family and --task')
    args=(a.family,a.task,a.tier)
    if a.action=='run':
        print(json.dumps(run(*args)))
    elif a.action=='verify':
        print(accepted(*args)[0])
    else:
        cfg=preflight(*args)
        print(location(*args)[1],digest(cfg))
        if a.action=='launch':
            command=OLD.deep.rebind(OLD.deep.launch,UNIT=UNIT,ENTRY=ENTRY)()
            command.insert(1,'--collect')
            command.extend(['--family',a.family,'--task',a.task,'--tier',a.tier])
            subprocess.run(command,check=True)


if __name__=='__main__':
    main()
