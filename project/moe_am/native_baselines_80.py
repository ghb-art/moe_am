"""Run the five independent author engines on the existing paired 80 requests."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import fcntl
from functools import lru_cache, partial
import importlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_13g_priority as priority
from . import native_author_workload as workload
from . import native_baselines_13g as base
from . import native_baselines_report as summaries
from . import native_infinity_13g as infinity_worker
from . import native_ports_13g as ports
from . import shifted_compact_13g as compact
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .paper1600_report import paired_system
from .paper1600_run_control import require_controller_limits
from .paper_wildchat_supervisor import budget as stream_budget


ENTRY = 'moe_am.native_baselines_80'
UNIT = 'moe-deepseek-native-13g-80-20261130-v12'
ROOT = base.ROOT.with_name('deepseek_native_baselines_13g_80_v1')
EXECUTION = base.EXECUTION.with_name(ROOT.name)
ENGINES = (*ports.ENGINES, base.ENGINE)
SOURCE = Path(__file__)
BUILDERS = {'finemoe': 'DeepSeekFineMoE', 'fate': 'DeepSeekFate',
            'dali': 'DeepSeekDALI', 'speculating_experts': 'DeepSeekSpeculating'}
OWN = {compact.LEGACY: 'readback_handoff', compact.COMPACT: 'compact_history'}
LABELS = dict(summaries.LABELS, compact_history='本项目新八组，精简粗细库')
DISK_RESERVE_ERROR = '20 GiB free disk reserve would be violated'
INFINITY_NATIVE_POOL_BYTES = 6_500_000_000
FATE_WORKSPACE_RESERVE_BYTES = 3_500_000_000
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
_read_accepted = compact.handoff.prior.frozen.rebind(
    summaries.accepted, BASE=SimpleNamespace(ROOT=ROOT))


def load_cohort(config):
    path = Path(config['input_path'])
    if sha_file(path) != config['input_sha256']:
        raise ValueError('Frozen repeat80 input changed')
    with path.open(encoding='utf-8') as source:
        rows = [json.loads(line) for line in source]
    by_id = {row['id']: row for row in rows}
    ids = config['request_ids']
    if (config['requests'] != 80 or len(rows) != 80 or len(ids) != 80 or len(set(ids)) != 80
            or set(ids) != set(by_id)
            or sorted(Counter(row['category'] for row in rows).values()) != [10] * 8):
        raise ValueError('Expected the original 80-request paired cohort')
    for row in rows:
        tokens = row['input_ids']
        if not 0 < len(tokens) <= 512 or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError(f'Invalid frozen input for {row["id"]}')
    return [by_id[rid] for rid in ids]


def workload_config():
    cfg = compact.configuration()['cases'][compact.LEGACY]
    frozen = read_json(compact.handoff.PAPER_ROOT / 'inputs/frozen_evaluation.json')['streams']['repeat80']
    if cfg['rows_sha256'] != frozen['rows_sha256'] or cfg['scope'] != 'repeat80':
        raise ValueError('The paired input and the frozen repeat80 manifest differ')
    cohort = dict(requests=80, request_ids=cfg['ids'], input_path=frozen['path'],
                  input_sha256=frozen['rows_sha256'])
    load_cohort(cohort)
    return cohort


def configuration(engine, cohort):
    cfg = base.configuration() if engine == base.ENGINE else ports.configuration(engine)
    cfg.update(cohort, engine=engine)
    cfg['source_sha256'][SOURCE.name] = sha_file(SOURCE)
    if engine == base.ENGINE:
        from . import infinity_dispatch_repair as repair

        build = repair.verified_build()
        cfg['infinity_store_sha256'] = build['extension_sha256']
        cfg['infinity_dispatch_patch_sha256'] = build['patch_sha256']
        cfg['source_sha256'][repair.SOURCE.name] = sha_file(repair.SOURCE)
        cfg['model_path'] = '/work/model-overlay'
        # The upstream CUDA allocator is separate from PyTorch's allocator.
        cfg['native_pool_bytes'] = INFINITY_NATIVE_POOL_BYTES
        # Share the native residency accounting between demand and EAM prefetch.
        cfg['expert_eviction_policy'] = 'lfu'
        cfg['eam_prefetch_on_multi_token_input'] = False
        cfg['eam_candidate_pinning'] = False
    if engine == 'fate':
        cfg['cuda_allocator_conf'] = 'expandable_segments:True'
        cfg['release_expired_prefetch_weights'] = True
        cfg['workspace_reserve_bytes'] = FATE_WORKSPACE_RESERVE_BYTES
    if engine == 'speculating_experts':
        kernel = priority.YALIS_INSTALL / 'kernel.json'
        cfg['artifacts'][str(kernel)] = sha_file(kernel)
    return cfg


def publish(engine, phase, **details):
    atomic_json(ROOT / engine / 'status.json', dict(phase=phase, at=now(), **details))


@lru_cache(maxsize=1)
def infinity_supervisor():
    return _derive(base.worker, (
        ("path = ROOT / 'config.json'", "path = ROOT / ENGINE / 'config.json'"),
        ("('formal', 1600)", "('formal', cfg['requests'])"),
        ("'moe_am.native_infinity_13g',", f'{ENTRY!r}, "engine",'),
        ("child(argv, folder / f'{phase}.log', env, lease, sample)",
         "child(argv, folder / f'{phase}.log', env, lease, sample, "
         "timeout=300 if phase == 'smoke' else None)"),
        ('completed=1600', "completed=cfg['requests']"),
    ), ROOT=ROOT)


@lru_cache(maxsize=1)
def port_supervisor():
    scope = SimpleNamespace(ROOT=ROOT, SOURCE=base.SOURCE, child=base.child)
    return _derive(ports.worker, (
        ("    checked_outputs(Path('/'), {name.lstrip('/'): sha for name, sha in cfg['artifacts'].items()})",
         "    if cfg['artifacts']:\n"
         "        checked_outputs(Path('/'), {name.lstrip('/'): sha for name, sha in cfg['artifacts'].items()})"),
        ("    lease = job['lease_path']",
         "    if 'cuda_allocator_conf' in cfg:\n"
         "        env.pop('PYTORCH_CUDA_ALLOC_CONF', None)\n"
         "        env['PYTORCH_ALLOC_CONF'] = cfg['cuda_allocator_conf']\n"
         "    lease = job['lease_path']"),
        ("'moe_am.' + cfg['module'], '--config'", f'{ENTRY!r}, "engine", "--config"'),
    ), base=scope, publish=publish)


def worker(job):
    supervisor = infinity_supervisor if read_json(job)['arm'] == base.ENGINE else port_supervisor
    supervisor()(job)


def infinity_decode_dispatch():
    # The upstream HF dispatcher excludes multi-token prefill from prefetch.
    # Keep observing its true routes so EAM still sees the request's prefix.
    return _derive(infinity_worker.ExpertActivationHistory.dispatch_with_eam, (
        ('if self.size and physical < self.tracer.num_layers - 1:',
         'single_token = router_mask.view(-1, router_mask.shape[-1]).shape[0] == 1\n'
         '    if self.size and single_token and physical < self.tracer.num_layers - 1:'),
    ))


def infinity_eam_prefetch(prefetch):
    # EAM scores every future expert. Keep that queue, without making it a
    # hard eviction exclusion for the shared demand residency manager.
    return _derive(prefetch, (('self.archer_engine.replace_cache_candidates(tensor_ids)', ''),))


def discard_expired_fate_weights(future):
    # Retain the Future for error propagation and drop the expired GPU tensors.
    if not future.cancelled() and future.exception() is None:
        staged, _ = future.result()
        staged.clear()


def fate_arrivals(arrivals):
    return _derive(arrivals, (
        ('self.engine.retired.add(future)', 'self.engine.retired.add(future)\n'
         '            future.add_done_callback(discard_expired_fate_weights)'),
    ), discard_expired_fate_weights=discard_expired_fate_weights)


def run_engine(args):
    cfg = read_json(args.config)
    if cfg['engine'] == base.ENGINE:
        from moe_infinity.memory.expert_prefetcher import ExpertPrefetcher

        definition = _derive(infinity_worker.run, (
            ('not args.smoke and history.size != 1000',
             'history.size != min(len(selected), options["trace_capacity"])'),
            ('device_memory_ratio=ratio,',
             'device_memory_ratio=config["native_pool_bytes"] / torch.cuda.get_device_properties(0).total_memory,'),
            ("expert_eviction_policy='legacy',", 'expert_eviction_policy=config["expert_eviction_policy"],'),
            ('moe.model.eval()',
             'moe.model.eval()\n    native_policy = moe.engine.archer_engine.get_eviction_policy()\n'
             '    if native_policy != config["expert_eviction_policy"]:\n'
             '        raise RuntimeError(f"Unexpected native eviction policy: {native_policy}")'),
            ('native_eam_calls=history.predictions, settings=options,',
             'native_eam_calls=history.predictions, settings=options, native_eviction_policy=native_policy,'),
        ), inputs=load_cohort)
        with (
            patch.object(infinity_worker.ExpertActivationHistory, 'dispatch_with_eam', infinity_decode_dispatch()),
            patch.object(ExpertPrefetcher, 'prefetch_experts', infinity_eam_prefetch(ExpertPrefetcher.prefetch_experts)),
        ):
            definition(args)
    else:
        engine = importlib.import_module('moe_am.' + cfg['module'])
        with ExitStack() as stack:
            stack.enter_context(patch.object(workload, 'inputs', load_cohort))
            if cfg['engine'] == 'finemoe':
                # Decode updates the shared graph input in no-grad mode.
                warmup = engine.torch.no_grad()(engine.DeepSeekMoE.warmup.__wrapped__)
                stack.enter_context(patch.object(engine.DeepSeekMoE, 'warmup', warmup))
            if cfg.get('release_expired_prefetch_weights'):
                arrivals = fate_arrivals(engine.FateLayer.arrivals)
                stack.enter_context(patch.object(engine.FateLayer, 'arrivals', arrivals))
                # Leave room for allocations on both the model and H2D streams.
                initialize = _derive(engine.DeepSeekFate.__init__.__wrapped__, (
                    ('- 1_750_000_000', '- config["workspace_reserve_bytes"]'),
                ))
                stack.enter_context(patch.object(engine.DeepSeekFate, '__init__', initialize))
            workload.run(args, getattr(engine, BUILDERS[cfg['engine']]))


def run_one(engine, cohort):
    if engine == 'speculating_experts':
        priority.install_yalis_kernel()
    if engine == base.ENGINE:
        from . import infinity_dispatch_repair as repair

        repair.prepare()
    directory = ROOT / engine
    execution = EXECUTION / engine
    directory.mkdir(exist_ok=True)
    execution.mkdir(exist_ok=True)
    cfg = configuration(engine, cohort)
    path = directory / 'config.json'
    if path.is_file() and read_json(path) != cfg:
        raise ValueError(f'Frozen repeat80 configuration changed for {engine}')
    budget(128 << 20)
    atomic_json(path, cfg)
    storage = execution / 'source'
    storage.mkdir(exist_ok=True)
    for name in cfg['source_sha256']:
        shutil.copyfile(base.SOURCE / name, storage / name)
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=execution, budget=budget, publish=partial(publish, engine))
    label = summaries.label(engine)
    proof = directory / 'measurement.json'
    job = dict(stage=label, policy='upstream_eam' if engine == base.ENGINE else 'author_runtime',
               arm=engine, round=0, binding=digest(cfg))
    publish(engine, 'waiting_for_idle_gpu')
    try:
        if engine == base.ENGINE:
            with patch.object(base.infinity, 'STAGE', repair.STAGE), base.infinity.mounts():
                attempt(label, proof, None, gpu=True, job=job)
        else:
            attempt(label, proof, None, gpu=True, job=job)
        publish(engine, 'complete')
    except BaseException as error:
        publish(engine, 'interrupted', error=repr(error))
        raise


def wait_for_ours():
    state = subprocess.run(['systemctl', 'show', '--value', '-p', 'ActiveState', compact.UNIT],
                           check=True, capture_output=True, text=True, timeout=5).stdout.strip()
    while state not in ('inactive', 'failed'):
        sleep(30)
        state = subprocess.run(['systemctl', 'show', '--value', '-p', 'ActiveState', compact.UNIT],
                               check=True, capture_output=True, text=True, timeout=5).stdout.strip()
    completion = compact.ROOT / 'complete.json'
    if completion.is_file():
        return
    status = compact.ROOT / 'status.json'
    previous = read_json(status) if status.is_file() else {}
    if previous.get('error') != repr(RuntimeError(DISK_RESERVE_ERROR)):
        raise RuntimeError('The original and compact history 80-request comparison is incomplete')
    while not completion.is_file():
        priority.wait_for_disk(compact.budget)
        try:
            compact.run()
        except RuntimeError as error:
            if str(error) != DISK_RESERVE_ERROR:
                raise
        else:
            if not completion.is_file():
                raise RuntimeError('The resumed project comparison returned without a completion receipt')


def own_measurements(expected):
    receipt = read_json(compact.ROOT / 'complete.json')
    if receipt['passed'] is not True:
        raise ValueError('The paired compact-history comparison was not sealed')
    checked_outputs(compact.ROOT, receipt['files'])
    cfg = read_json(compact.ROOT / 'config.json')
    results = {}
    for fmt, method in OWN.items():
        if cfg['cases'][fmt]['ids'] != [row['id'] for row in expected]:
            raise ValueError('The project method used a different request order')
        rows, _, payload, peak = compact.read_measurement(fmt, cfg)
        results[method] = rows, peak, payload
    return results


def legacy_lru(expected):
    trial = compact.handoff.prior.trial.ROOT
    cfg, _ = compact.handoff.prior.frozen.accepted(trial, 'shifted-groups-13g-80')
    if cfg['gpu_sample_bytes'] != 13_000_000_000 or cfg['ids'] != [row['id'] for row in expected]:
        raise ValueError('Earlier 80-request LRU used a different cohort or GPU budget')
    folder = trial / 'timing/0/demand'
    ledger = read_json(folder / 'complete.json')
    if ledger['requests'] != len(expected):
        raise ValueError('Earlier 80-request LRU ledger has incomplete coverage')
    checked_outputs(trial, ledger['files'])
    rows = [read_json(folder / f'{i:03d}.json') for i in range(80)]
    return rows, trial


def normalize(rows, expected):
    normalized = []
    for item, source in zip(rows, expected, strict=True):
        if item['id'] != source['id'] or item['category'] != source['category']:
            raise ValueError('Measured stream changed inputs or order')
        row = dict(item, request_id=item['id'])
        if 'decode_ms' not in row:
            row['decode_ms'] = row['decode_ms_per_token'] * row['decode_steps'] if row['decode_steps'] else None
        if row['decode_steps'] != len(row['generated_ids']) - 1:
            raise ValueError('Measured decode length differs from the output sequence')
        normalized.append(row)
    return normalized


def report(cohort):
    expected = load_cohort(cohort)
    rows_and_memory = own_measurements(expected)
    for name in ENGINES:
        item = _read_accepted(name, expected)
        if item is not None:
            rows, receipt, info = item
            rows_and_memory[name] = rows, receipt['peak_sample_bytes'], info.get('settings')
    raw, previous = legacy_lru(expected)
    reference = normalize(raw, expected)
    historical = summaries.statistics(reference)
    historical.update(source=str(previous), timeline_probes=True)
    directory = ROOT / 'report'
    directory.mkdir(exist_ok=True)
    metrics, by_request = {}, []
    for method, (items, peak, details) in rows_and_memory.items():
        rows = normalize(items, expected)
        metrics[method] = dict(summaries.statistics(rows), peak_sample_bytes=peak, settings=details,
                               same_generated_sequence=sum(a['generated_ids'] == b['generated_ids']
                                                           for a, b in zip(rows, reference, strict=True)))
        if method != 'readback_handoff':
            metrics[method]['paired_vs_original_ms_per_token'] = paired_system(
                normalize(rows_and_memory['readback_handoff'][0], expected), rows,
                'decode_ms_per_token', block_size=1)
        by_request.extend({k: row[k] for k in ('id', 'category', 'decode_steps', 'decode_ms',
                                             'request_ms', 'stop_reason')} | dict(method=method) for row in rows)
    pending = [engine for engine in ENGINES if engine not in metrics]
    atomic_json(directory / 'summary.json', dict(cohort=cohort, methods=metrics, pending=pending,
                lru80_with_timeline=historical,
                lru1600_reference=str(compact.handoff.ROOT / '13g_1600/demand/measurement.json')))
    summaries.csv_table(directory / 'decode_by_request.csv', by_request)
    text = ['# DeepSeek-V2-Lite · 13 GB · 固定 80 题', '',
            '八类各十题，沿用精简库原定题序。各方法预留相同的 13 GB 抽样显存上限。', '',
            '| 方法 | 题数 | Decode ms/Token | Token/s | GPU 峰值 GB | 与原生生成一致题数 |',
            '|---|---:|---:|---:|---:|---:|']
    for name, row in metrics.items():
        text.append(f"| {LABELS[name]} | {row['requests']} | {row['decode_ms_per_token']:.3f} | "
                    f"{row['aggregate_tokens_per_second']:.2f} | {row['peak_sample_bytes']/1e9:.3f} | "
                    f"{row['same_generated_sequence']} |")
    text += ['', f"同序 80 题的既有按需 LRU 为 {historical['decode_ms_per_token']:.3f} ms/Token，"
                '该轮含逐层时间线探针，单独展示。1600 题的按需 LRU 仍作为独立参考。', '',
             'Fate 使用量化权重，Speculating Experts 执行预测路由。两种方法的实际生成长度和输出一致题数同时报告。']
    if pending:
        text += ['', '待完成组为 ' + '、'.join(LABELS[method] for method in pending) + '。']
    temporary = directory / 'summary.md.tmp'
    temporary.write_text('\n'.join(text) + '\n', encoding='utf-8')
    temporary.replace(directory / 'summary.md')


def launch():
    return [f'--unit={UNIT}' if token.startswith('--unit=') else
            ENTRY if token == compact.ENTRY else token for token in compact.launch()]


def run():
    require_controller_limits()
    cohort = workload_config()
    expected = load_cohort(cohort)
    priority.wait_for_disk(budget)
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(ROOT / 'cohort.json', cohort)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        atomic_json(ROOT / 'status.json', dict(phase='waiting_for_project_methods', unit=compact.UNIT, at=now()))
        wait_for_ours()
        report(cohort)
        for name in ENGINES:
            if _read_accepted(name, expected) is not None:
                continue
            priority.wait_for_disk(budget)
            atomic_json(ROOT / 'status.json', dict(phase='baselines', engine=name, order=ENGINES, at=now()))
            run_one(name, cohort)
            report(cohort)
        atomic_json(ROOT / 'status.json', dict(phase='complete', at=now()))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'engine', 'audit', 'report', 'launch'))
    for field in ('job', 'config', 'output', 'lease', 'model', 'offload'):
        parser.add_argument('--' + field, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.action == 'engine':
        run_engine(args)
    elif args.action == 'audit':
        cohort = workload_config()
        infinity_supervisor()
        infinity_decode_dispatch()
        port_supervisor()
        rows, previous = legacy_lru(load_cohort(cohort))
        normalize(rows, load_cohort(cohort))
        print(f'{cohort["requests"]} requests and the old same-order LRU verified in {previous}')
    elif args.action == 'report':
        report(workload_config())
    elif args.action == 'launch':
        print(shlex.join(launch()))
    else:
        run()
