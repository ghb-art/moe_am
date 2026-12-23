"""Run the frozen engine adapters and commit compact request receipts outside timing."""

from contextlib import ExitStack
from math import isfinite
from pathlib import Path
from shutil import disk_usage
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys

from . import wildchat1600_queue as queue
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .native_baselines_13g import child
from .shifted_rank6_cost import rebind
from .wildchat_predictor_accuracy import per_request


class Requests:
    def __init__(self, job):
        self.job = job
        self.family, self.method = job['family'], job['method']
        self.folder = queue.directory(self.family, self.method)
        self.path = self.folder / 'config.json'
        self.cfg = read_json(self.path)
        self.rows, stream = queue.cohort()
        if (job['binding'] != digest(self.cfg) or self.cfg['input_sha256'] != stream['rows_sha256']
                or self.cfg['request_ids'] != [r['id'] for r in self.rows]):
            raise ValueError('The scheduled benchmark configuration no longer matches its inputs')
        self.index = len(queue.completed_rows(self.folder, self.rows, job['binding']))
        self.pending = self.rows[self.index:]
        self.attempt = queue.EXECUTION / 'workers' / job['attempt_nonce']
        self.scores = None

    def guard(self):
        check_lease(self.job['lease_path'])

    def save(self, item):
        self.guard()
        row = self.rows[self.index]
        steps, generated = item['decode_steps'], item['generated_ids']
        if item['id'] != row['id'] or item['category'] != row['category'] or steps != len(generated) - 1:
            raise ValueError('A worker returned a mismatched request or token count')
        if not 0 <= steps < self.cfg['max_new_tokens']:
            raise ValueError('Unexpected output length')
        input_hash = item.get('input_ids_sha256')
        if self.family == 'deepseek':
            if input_hash != row['input_ids_sha256']:
                raise ValueError('A DeepSeek adapter changed the frozen prompt IDs')
        else:
            input_hash = digest(item['input_ids'])
        native_hash = item.get('native_ids_sha256', item.get('native_sha256'))
        quality = (per_request(item, self.cfg['last_layer'], self.cfg['top_k'])
                   if self.method == 'ours' else None)
        values = dict(index=self.index, id=row['id'], category=row['category'], binding=self.job['binding'],
                      attempt=self.job['attempt_nonce'], source_input_sha256=row['input_ids_sha256'],
                      model_input_sha256=input_hash, stop_reason=item['stop_reason'], generated_ids=generated,
                      native_sha256=native_hash, decode_steps=steps)
        if self.method == 'accuracy':
            own = read_json(queue.directory(self.family, 'ours') / 'requests' / f'{self.index:04d}.json')
            if (self.scores is None or not native_hash or any(values[k] != own[k] for k in
                    ('model_input_sha256', 'generated_ids', 'stop_reason', 'native_sha256'))):
                raise ValueError('The accuracy probe changed the native generation or routing')
            values['scores'], self.scores = self.scores, None
        else:
            values.update(quality=quality, prefill_ms=item.get('native_prefill_ms', item.get('prefill_ms')),
                          decode_ms=item['decode_ms'] if steps else None,
                          request_ms=item['request_ms'] + item.get('drain_ms', 0))
            times = (values['prefill_ms'], values['request_ms'], values['decode_ms'] if steps else 0)
            if any(value is None or not isfinite(value) or value < 0 for value in times):
                raise ValueError('A request returned invalid timing boundaries')
        if disk_usage(queue.ROOT.parent).free < (20 << 30) + (1 << 20):
            raise RuntimeError('20 GiB free disk reserve would be violated')
        path = self.folder / 'requests' / f'{self.index:04d}.json'
        if path.exists():
            raise ValueError(f'A request was already committed at {path}')
        atomic_json(path, values)
        self.index += 1
        if self.index == 1 or self.index % 10 == 0:
            queue.progress(self.family, self.method, 'measuring', completed=self.index, total=queue.COUNT)
            print(f'{self.family}/{self.method} {self.index}/{queue.COUNT}', flush=True)

    def write(self, path, item):
        if path.stem.isdecimal() and path.parent.name == 'formal':
            self.save(item)
        else:
            atomic_json(path, item)


def environment(run):
    cfg = run.cfg
    paths = ['/opt/moe/project', '/opt/moe/data/runtime_deps']
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HOME='/dev/shm/w1600-hf',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    library = ['/usr/local/lib/python3.12/site-packages/torch/lib',
               '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib']
    if run.family == 'deepseek':
        if 'author_path' in cfg:
            paths.insert(1, cfg['author_path'])
        if run.method == 'infinity':
            from .native_baselines_13g import infinity

            paths[1:1] = ['/work', '/work/stage', f'/work/{infinity.STORE_REL}']
        elif run.method == 'dali':
            from .native_dali_author_80 import CUDA13

            paths[1:1] = ['/dali/python', '/dali/source', '/dali/source/ktransformers',
                          '/dali/source/ktransformers/dali', '/dali/source/ktransformers/dali/util',
                          '/dali/kernel', '/dali/kernel/KTransformersOps', '/dali/kernel/greedy_cuda']
            library = ['/dali-cuda12', library[0], f'{CUDA13}/lib']
            env.update(CUDA_HOME=CUDA13, MAX_JOBS='2', FLASHINFER_CUDA_ARCH_LIST='8.9',
                       FLASHINFER_WORKSPACE_BASE='/dev/shm/w1600-flashinfer', LIBRARY_PATH='/dali/lib')
            env['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
    if allocator := cfg.get('cuda_allocator_conf'):
        env.pop('PYTORCH_CUDA_ALLOC_CONF', None)
        env['PYTORCH_ALLOC_CONF'] = allocator
    if env.get('LD_LIBRARY_PATH'):
        library.append(env['LD_LIBRARY_PATH'])
    env.update(PYTHONPATH=':'.join(paths), LD_LIBRARY_PATH=':'.join(library))
    return env


def worker(path):
    import pynvml

    run = Requests(read_json(path))
    job = run.job
    run.guard()
    run.attempt.mkdir(parents=True, exist_ok=False)
    queue.checked_outputs(Path(__file__).parent, run.cfg['queue_sources'])
    queue.checked_outputs(Path('/'), {name.lstrip('/'): value for name, value in run.cfg['reference_files'].items()})
    env = environment(run)
    peak, first, started = 0, run.index, monotonic()
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def sample():
        nonlocal peak
        used = int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
        if used > run.cfg['gpu_sample_bytes']:
            raise RuntimeError(f'{run.family}/{run.method} exceeded the GPU sample budget: {used}')
        if used > peak:
            peak = used
            atomic_json(run.attempt / 'sample_peak.json', dict(peak_sample_bytes=peak))

    try:
        if run.pending:
            queue.progress(run.family, run.method, 'initializing', completed=first, total=queue.COUNT)
            if run.family == 'deepseek' and run.method == 'infinity':
                offload = '/dev/shm/w1600-official-store'
                child([sys.executable, '-B', '-m', 'moe_store.cli', 'convert', '/work/model-overlay', offload,
                       '--partition-size', str(1 << 30)], run.attempt / 'convert.log', env,
                      job['lease_path'], sample, timeout=900)
                shards = list(Path(offload).glob('store_data_*'))
                if len(shards) != 30 or sum(p.stat().st_size for p in shards) != 31_413_051_392:
                    raise ValueError('The private DeepSeek native store differs from the known checkpoint')
            child([sys.executable, '-B', '-m', queue.ENTRY, 'engine', '--job', str(path)],
                  run.attempt / 'engine.log', env, job['lease_path'], sample)
    finally:
        atomic_json(run.attempt / 'segment.json', dict(family=run.family, method=run.method,
                    start=first, seconds=monotonic()-started, peak_sample_bytes=peak,
                    error=repr(sys.exception()) if sys.exception() else None))
        pynvml.nvmlShutdown()
    run.guard()
    receipts = queue.completed_rows(run.folder, run.rows, job['binding'])
    if len(receipts) != queue.COUNT:
        raise ValueError(f'The worker only completed {len(receipts)} of {queue.COUNT} requests')
    segments = {r['attempt'] for r in receipts}
    peaks = [queue.EXECUTION / 'workers' / key / 'sample_peak.json' for key in segments]
    peak = max(read_json(p)['peak_sample_bytes'] for p in peaks)
    files = {f'requests/{i:04d}.json': sha_file(run.folder / 'requests' / f'{i:04d}.json')
             for i in range(queue.COUNT)}
    atomic_json(run.folder / 'measurement.json', dict(
        **{key: job[key] for key in ('stage', 'policy', 'arm', 'round', 'binding')},
        passed=True, requests=queue.COUNT, files=files, peak_sample_bytes=peak,
        segments=sorted(segments), attempt=str(run.attempt), seconds=monotonic()-started))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=queue.COUNT, at=now()))


def deep_residual(run, args, lifetime):
    from . import deepseek_fixed_groups_80 as fixed
    from .wildchat1600_quality import ScoreProbe

    binary = fixed.restore_binary(None, run.attempt / 'native')
    os.environ['FINEMOE_RESIDUAL_NATIVE'] = str(binary)
    frozen = fixed.prior.base.frozen_runner()
    direct = frozen.previous.reference.direct
    original = direct.run_engine
    measure = original.__globals__['measure']
    probe = None

    def observe(engine, row, maximum):
        nonlocal probe
        if probe is None:
            probe = ScoreProbe(engine.model, 'deepseek')
            lifetime.callback(probe.close)
        probe.begin()
        item = measure(engine, row, maximum)
        run.scores = probe.summarize(item['decode_steps'], engine.native)
        return item

    def compact(row, _phase, _index, _cfg):
        for key in ('native_ids', 'ranked_ids'):
            row[key + '_sha256'] = digest(row.pop(key))

    wrapped = rebind(original, baseline=SimpleNamespace(load_cohort=lambda _: run.pending),
                     atomic_json=run.write, measure=observe if run.method == 'accuracy' else measure)
    lifetime.enter_context(patch.object(fixed.prior.base, 'frozen_runner', lambda: frozen))
    lifetime.enter_context(patch.object(direct, 'run_engine', wrapped))
    rebind(fixed.engine, verify_native=compact, budget=queue.budget)(args)


def deep_engine(run, lifetime):
    from . import native_author_workload as workload
    from . import native_baselines_80 as baseline, six_method_ttft_80 as six

    args = SimpleNamespace(config=run.path, output=run.attempt / 'formal', model=Path(run.cfg['model_directory']),
                           smoke=False, lease=run.job['lease_path'], offload=Path('/dev/shm/w1600-official-store'))
    if run.method in ('ours', 'accuracy'):
        deep_residual(run, args, lifetime)
    elif run.method == 'dali':
        from . import native_dali_author_80 as author, native_dali_paper_80 as paper

        queue.checked_outputs(author.MOUNT, run.cfg['author_sha256'])
        if (author.MOUNT / author.GGUF).stat().st_size != run.cfg['gguf_bytes']:
            raise ValueError('The original paper-scheduler GGUF changed')
        provider = SimpleNamespace(previous=SimpleNamespace(load_cohort=lambda _: run.pending))
        rebind(paper.engine, CONFIG=run.path, series=provider, atomic_json=run.write,
               publish=lambda *_args, **_kwargs: None)(run.attempt, args.lease)
    elif run.method == 'infinity':
        from . import native_infinity_13g as native

        queue.checked_outputs(Path('/work/moe_infinity'), run.cfg['engine_sha256'])
        queue.checked_outputs(Path('/work/model-overlay'), run.cfg['model_overlay_sha256'])
        args.model = Path('/work/model-overlay')
        lifetime.enter_context(patch.object(native, 'run', rebind(native.run, atomic_json=run.write)))
        lifetime.enter_context(patch.object(baseline, 'load_cohort', lambda _: run.pending))
        six.archived_module('moe_infinity', 'native_author_recheck_80.py').run_engine(args)
    else:
        wrapped = rebind(workload.run, inputs=lambda _: run.pending, atomic_json=run.write)
        lifetime.enter_context(patch.object(workload, 'run', wrapped))
        if run.method == 'finemoe':
            six.fine.run_engine(args)
        elif run.method == 'fate':
            six.archived_module('fate', 'native_author_recheck_80.py').run_engine(args)
        else:
            from .native_mixtral_offloading import DeepSeekMixtralOffloading
            from .mixtral_offloading_smoke import _apply_precision
            import torch

            _apply_precision(torch)

            def build(model, cfg):
                model.set_attn_implementation(cfg['attention'])
                return DeepSeekMixtralOffloading(model, cfg, check=run.guard)

            workload.run(args, build)


def qwen_engine(run, lifetime):
    import torch

    from .cache_transfer_probe import nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from . import qwen36_baseline_repairs as repairs, qwen36_wildchat_retest as recent
    from . import qwen36_wildchat_24g as original
    from .token_endpoint_timing import hf_endpoints
    from .wildchat1600_quality import ScoreProbe

    _, _, history = original.prior.inputs()
    method = 'ours' if run.method == 'accuracy' else run.method
    scorer = bank = None
    guard = SampledMemoryGuard(nvml_snapshot, original.prior.enforce, run.job['lease_path'],
                               fault_path=run.attempt / 'memory_fault.json').start()
    lifetime.callback(guard.stop)
    lifetime.enter_context(torch.no_grad() if method == 'infinity' else torch.inference_mode())
    lifetime.enter_context(hf_endpoints())
    if method == 'infinity':
        model, tokenizer, setup, backend = repairs.load_infinity(guard)
    else:
        model, modules, tokenizer, setup = original.prior.runtime.load_model(queue.qwen.MODEL_PATH, guard)
        if method in ('fate', 'mixtral'):
            backend, scorer, bank, metadata = original.build_engine(model, modules, method, run.attempt,
                                                                     guard, history)
        else:
            backend, scored, metadata = recent.build_engine(model, modules, method, run.attempt, guard, history)
            scorer, bank, _, _ = scored
        setup.update(metadata)
    lifetime.callback(backend.close)
    probe = None
    if run.method == 'accuracy':
        from .qwen36_finemoe_cache import AUTHOR

        sys.path.insert(0, str(AUTHOR))
        probe = ScoreProbe(model, 'qwen', history)
        lifetime.callback(probe.close)
    atomic_json(run.attempt / 'setup.json', setup)
    new_measure = method not in ('fate', 'mixtral')
    measure = recent.measure if new_measure else original.measure
    for row in run.pending:
        guard()
        if probe is not None:
            probe.begin()
        result, _ = measure(model, tokenizer, backend, scorer, bank, row, guard, run.cfg['max_new_tokens'])
        if probe is not None:
            run.scores = probe.summarize(result['decode_steps'], backend.routes)
        run.save(result)


def engine(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch

    run = Requests(read_json(path))
    torch.set_num_threads(1)
    run.guard()
    if sha_file(Path(run.cfg['model_directory']) / 'model.safetensors.index.json') != run.cfg['model_index_sha256']:
        raise ValueError('The pinned model index changed')
    with ExitStack() as lifetime:
        if run.family == 'deepseek':
            deep_engine(run, lifetime)
        else:
            qwen_engine(run, lifetime)
    torch.cuda.synchronize()
    if torch.cuda.max_memory_reserved() > run.cfg['allocator_bytes']:
        raise ValueError('The PyTorch allocator exceeded the frozen budget')
