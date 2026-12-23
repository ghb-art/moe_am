"""Guarded standalone-engine comparison on the frozen WildChat1600 stream."""

import argparse
import csv
import fcntl
import os
from pathlib import Path
import shlex
import shutil
from statistics import fmean
import subprocess
import sys
from time import monotonic, sleep

from paper80_v2.resident import _derive

from . import deepseek_shifted_handoff as previous
from . import official_infinity_engine_trial as infinity
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .native_infinity_13g import inputs
from .paper_wildchat_supervisor import budget as stream_budget


ROOT = previous.ROOT.with_name('deepseek_native_baselines_13g_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.native_baselines_13g'
UNIT = 'moe-native-baselines-13g-1600-v1'
ENGINE = 'moe_infinity'
SOURCE = Path(__file__).parent
STAGE = infinity.STAGE
UPSTREAM = EXECUTION / 'upstream'
MODEL_REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
ENGINE_FILES = ('entrypoints/big_modeling.py', 'runtime/model_offload.py',
                'memory/expert_tracer.py', 'memory/expert_predictor.py',
                'memory/expert_prefetcher.py', 'distributed/expert_executor.py')


def budget(additional=0):
    return stream_budget(additional, root=ROOT, execution=EXECUTION)


publish = previous.prior.frozen.rebind(previous.prior.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    frozen = read_json(previous.PAPER_ROOT / 'inputs/frozen_evaluation.json')['streams']['main']
    ext, = (STAGE / 'moe_infinity').glob('_store*.so')
    cfg = dict(model_revision=MODEL_REVISION, requests=1600, max_new_tokens=65,
               input_path=frozen['path'], input_sha256=frozen['rows_sha256'],
               gpu_sample_bytes=13_000_000_000, allocator_bytes=11_000_000_000,
               infinity_commit='a306c25df26f0669d3d3636cf1e417e48bf057c1',
               infinity_store_sha256=sha_file(ext),
               source_sha256={p: sha_file(SOURCE / p) for p in
                              ('native_baselines_13g.py', 'native_infinity_13g.py')},
               engine_sha256={name: sha_file(STAGE / 'moe_infinity' / name) for name in ENGINE_FILES},
               model_overlay_sha256={name: sha_file(STAGE / 'model-overlay' / name) for name in
                                     ('configuration_deepseek.py', 'modeling_deepseek.py', 'config.json')})
    rows = inputs(cfg)
    old_case = read_json(previous.ROOT / 'config.json')['cases']['13g_1600']
    if [row['id'] for row in rows] != old_case['ids'] or cfg['input_sha256'] != old_case['rows_sha256']:
        raise ValueError('The author-engine stream differs from the existing 13 GB workload')
    return cfg


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == previous.ENTRY else arg
            for arg in previous.launch()]


def wait_for_earlier_gpu_work():
    units = (previous.UNIT, 'moe-shifted-compact-13g-80-v1')
    while True:
        live = []
        for unit in units:
            state = subprocess.run(['systemctl', 'show', '--value', '-p', 'ActiveState', unit],
                                   check=True, capture_output=True, text=True, timeout=5).stdout.strip()
            if state not in ('inactive', 'failed'):
                live.append(unit)
        if not live:
            return
        publish('waiting_for_existing_experiments', active_units=live)
        sleep(30)


def child(argv, log_path, env, lease, sample, timeout=None):
    with log_path.open('wb') as output, subprocess.Popen(
            argv, stdout=output, stderr=subprocess.STDOUT, env=env) as proc:
        started = monotonic()
        try:
            while proc.poll() is None:
                check_lease(lease)
                sample()
                if timeout is not None and monotonic() - started > timeout:
                    raise TimeoutError(f'Native stage exceeded its initialization timeout: {log_path}')
                sleep(.25)
            if proc.returncode != 0:
                raise RuntimeError(f'Native stage returned {proc.returncode}. See {log_path}')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def worker(job_path):
    import pynvml

    job = read_json(job_path)
    path = ROOT / 'config.json'
    cfg = read_json(path)
    if digest(cfg) != job['binding'] or job['arm'] != ENGINE:
        raise ValueError('The author-engine job identity differs')
    checked_outputs(SOURCE, cfg['source_sha256'])
    checked_outputs(Path('/work/moe_infinity'), cfg['engine_sha256'])
    checked_outputs(Path('/work/model-overlay'), cfg['model_overlay_sha256'])
    lease = job['lease_path']
    env = dict(os.environ, PYTHONPATH=':'.join(['/opt/moe/project', '/work', '/work/stage',
        f'/work/{infinity.STORE_REL}', '/opt/moe/data/runtime_deps']), HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env['LD_LIBRARY_PATH'] = ':'.join(['/usr/local/lib/python3.12/site-packages/torch/lib',
                                       '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib',
                                       env.get('LD_LIBRARY_PATH', '')])
    folder = ROOT / ENGINE / 'attempts' / job['attempt_nonce']
    folder.mkdir(parents=True)
    dev_path = '/dev/shm/official-store'
    peak = 0
    pynvml.nvmlInit()
    dev = pynvml.nvmlDeviceGetHandleByIndex(0)

    def sample():
        nonlocal peak
        peak = max(peak, int(pynvml.nvmlDeviceGetMemoryInfo(dev).used))
        if peak > cfg['gpu_sample_bytes']:
            raise RuntimeError(f'Author engine exceeded the 13 GB sampled device budget: {peak}')

    try:
        started = monotonic()
        child([sys.executable, '-B', '-m', 'moe_store.cli', 'convert', '/work/model-overlay',
               dev_path, '--partition-size', str(1 << 30)], folder / 'convert.log', env, lease, sample,
              timeout=900)
        partitions = list(Path(dev_path).glob('store_data_*'))
        if len(partitions) != 30 or sum(p.stat().st_size for p in partitions) != 31_413_051_392:
            raise ValueError('The model differs from the native store conversion reference')
        atomic_json(folder / 'store.json', dict(convert_s=monotonic() - started, partitions=len(partitions)))
        for phase, total in [('smoke', 2), ('formal', 1600)]:
            check_lease(lease)
            output = folder / phase
            argv = [sys.executable, '-B', '-m', 'moe_am.native_infinity_13g',
                    '--config', str(path), '--output', str(output), '--lease', lease,
                    '--model', '/work/model-overlay', '--offload', dev_path]
            if phase == 'smoke':
                argv.append('--smoke')
            atomic_json(ROOT / ENGINE / 'progress.json',
                        dict(phase=phase, total=total, attempt=job['attempt_nonce'], at=now()))
            child(argv, folder / f'{phase}.log', env, lease, sample)
            receipt = read_json(output / 'complete.json')
            if receipt['passed'] is not True or receipt['requests'] != total:
                raise ValueError(f'Author engine returned an incomplete {phase} receipt')
    finally:
        pynvml.nvmlShutdown()
    parent = ROOT / ENGINE
    files = {str(p.relative_to(parent)): sha_file(p) for p in folder.rglob('*.json')}
    atomic_json(parent / 'measurement.json',
                dict(**{k: job[k] for k in ('stage', 'arm', 'round', 'policy', 'binding')},
                     passed=True, peak_sample_bytes=peak, attempt=str(folder), files=files))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=1600, at=now()))


def summarize(config):
    from .paper1600_report import paired_system

    parent = ROOT / ENGINE
    receipt = read_json(parent / 'measurement.json')
    checked_outputs(parent, receipt['files'])
    folder = Path(receipt['attempt']) / 'formal'
    results = [read_json(folder / f'{j:04d}.json') for j in range(1600)]
    for row, source in zip(results, inputs(config), strict=True):
        if any(row[k] != source[k] for k in ('id', 'category', 'input_ids_sha256')):
            raise ValueError('The author-engine result order or input changed')
    rows = {ENGINE: results}
    old_cfg = read_json(previous.ROOT / 'config.json')
    for method in previous.METHODS:
        folder = previous.ROOT / '13g_1600' / method
        if (folder / 'measurement.json').is_file():
            rows[method], _ = previous.compiled_rows('13g_1600', old_cfg['cases']['13g_1600'], method)
    report = ROOT / 'report'
    report.mkdir(exist_ok=True)
    means = {}
    for name, stream in rows.items():
        timed = [x for x in stream if x['decode_steps']]
        means[name] = dict(requests=len(stream), decode_steps=sum(x['decode_steps'] for x in stream),
                           decode_ms_per_token=fmean(x['decode_ms'] / x['decode_steps'] for x in timed))
        if 'demand' in rows:
            means[name]['same_generated_ids'] = sum(a['generated_ids'] == b['generated_ids']
                                                   for a, b in zip(stream, rows['demand'], strict=True))
            means[name]['paired_vs_demand'] = paired_system(rows['demand'], stream,
                                                            'decode_ms_per_token', block_size=40)
    atomic_json(report / 'summary.json', dict(means=means, peak_sample_bytes=receipt['peak_sample_bytes'],
                    pending=['finemoe', 'fate', 'dali', 'speculating_experts']))
    with (report / 'decode_by_request.csv').open('w', newline='', encoding='utf-8') as file:
        cols = ['engine', 'id', 'category', 'decode_steps', 'decode_ms', 'stop_reason']
        writer = csv.DictWriter(file, fieldnames=cols)
        writer.writeheader()
        for name, stream in rows.items():
            writer.writerows(dict(engine=name, **{key: x[key] for key in cols[1:]}) for x in stream)
    lines = ['# DeepSeek-V2-Lite 13 GB 原系统对照', '',
             '固定 1600 题，batch 1，greedy，最多 65 个新 Token。按请求等权计 decode。'
             'MoE-Infinity 的模型、专家执行器与搬运来自作者代码，DeepSeek V2 接上作者 EAM 查找。', '',
             '| 方法 | 请求数 | Decode Token | ms/Token | 与原生按需生成一致题数 |',
             '|---|---:|---:|---:|---:|']
    labels = {ENGINE: 'MoE-Infinity 作者引擎＋EAM 接入', 'demand': '原按需 LRU',
              'readback_handoff': '新八组，仅延后交接'}
    for name, row in means.items():
        lines.append(f"| {labels[name]} | {row['requests']} | {row['decode_steps']} | "
                     f"{row['decode_ms_per_token']:.3f} | {row.get('same_generated_ids', '—')} |")
    lines += ['', 'FineMoE、Fate、DALI 和 Speculating Experts 的原系统结果待补齐。']
    (report / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, path = configuration(), ROOT / 'config.json'
        if path.is_file() and read_json(path) != cfg:
            raise ValueError('Frozen native-engine configuration changed')
        budget(128 << 20)
        atomic_json(path, cfg)
        for name in cfg['source_sha256']:
            snapshot = EXECUTION / 'source'
            snapshot.mkdir(exist_ok=True)
            shutil.copyfile(SOURCE / name, snapshot / name)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        try:
            wait_for_earlier_gpu_work()
            publish('waiting_for_idle_gpu', engine=ENGINE)
            with infinity.mounts():
                run_stage('native-infinity-13g', ROOT / ENGINE / 'measurement.json', None, gpu=True,
                          job=dict(stage='native-infinity-13g', arm=ENGINE, policy='upstream_eam',
                                   round=0, binding=digest(cfg)))
            summarize(cfg)
            publish('infinity_complete')
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'worker', 'status', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        print(configuration())
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        summarize(read_json(ROOT / 'config.json'))
    else:
        for path in (ROOT / 'status.json', ROOT / ENGINE / 'progress.json'):
            if path.is_file():
                print(path.read_text().strip())
