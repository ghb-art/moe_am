"""Run standalone author ports inside the existing single-GPU resource guard."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from time import sleep

from paper80_v2.resident import _derive

from . import native_baselines_13g as base
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .paper1600_run_control import MODEL_PATH, require_controller_limits


ENTRY = 'moe_am.native_ports_13g'
ENGINES = ('finemoe', 'fate', 'dali', 'speculating_experts')
UPSTREAM = {
    'finemoe': (base.UPSTREAM / 'FineMoE-EuroSys26-80717e96e6f52aaad6032b8844d6973a2daccca6',
                '80717e96e6f52aaad6032b8844d6973a2daccca6'),
    'fate': (base.UPSTREAM / 'Fate_open-f7c0eebc9648b0335c2f18a85acf88a438096480',
             'f7c0eebc9648b0335c2f18a85acf88a438096480'),
    'speculating_experts': (base.ROOT.parent.parent / 'execution/deepseek_speculating_experts_v1/upstream',
                            'b1970f7881129d92448e2f83b0702fea48644b92'),
}
MODULES = {'finemoe': 'native_finemoe_13g.py', 'fate': 'native_fate_13g.py',
           'dali': 'native_dali_13g.py', 'speculating_experts': 'native_speculating_13g.py'}
AUTHOR_FILES = {
    'finemoe': ('finemoe/runtime/config.py', 'finemoe/runtime/predictor.py', 'finemoe/runtime/expert_cache.py',
                'finemoe/memory/expert_map.py', 'finemoe/memory/expert_tracer.py',
                'finemoe/_cache.cpython-312-x86_64-linux-gnu.so'),
    'fate': ('models/DeepSeekMoE/modeling_deepseek.py', 'expert_ARC_cache.py', 'quantizer.py', 'utils/bit_pack.py'),
    'speculating_experts': ('yalis/external/model.py', 'yalis/external/fused_moe.py',
                            'yalis/offloading/manager.py', 'yalis/offloading/buffer_manager.py'),
}
DEPENDENCIES = {
    'dali': (base.ROOT.parent / 'deepseek_dali_accuracy_v1/calibrate/complete.json',),
    'speculating_experts': tuple(base.ROOT.parent / 'deepseek_speculating_experts_v1/calibration' / name
                                for name in ('defaults.safetensors', 'complete.json')),
}


def unit(engine):
    return f'moe-native-{engine.replace("_", "-")}-13g-1600-v1'


def publish(engine, phase, **fields):
    atomic_json(base.ROOT / engine / 'status.json', dict(phase=phase, at=now(), **fields))


def configuration(engine):
    original = base.configuration()
    keys = ('model_revision', 'requests', 'max_new_tokens', 'input_path', 'input_sha256',
            'gpu_sample_bytes', 'allocator_bytes')
    config = {key: original[key] for key in keys}
    config.update(engine=engine, model_path=str(MODEL_PATH),
                  model_index_sha256=sha_file(MODEL_PATH / 'model.safetensors.index.json'),
                  module=Path(MODULES[engine]).stem,
                  source_sha256={name: sha_file(base.SOURCE / name) for name in
                                 (MODULES[engine], 'native_author_workload.py', 'native_ports_13g.py',
                                  'native_infinity_13g.py', 'native_baselines_13g.py')},
                  artifacts={str(p): sha_file(p) for p in DEPENDENCIES.get(engine, ())})
    if engine in UPSTREAM:
        author, commit = UPSTREAM[engine]
        config.update(author_path=str(author), author_commit=commit,
                      author_sha256={name: sha_file(author / name) for name in AUTHOR_FILES[engine]})
    return config


def launch(engine):
    command = [f'--unit={unit(engine)}' if part.startswith('--unit=') else
               ENTRY if part == base.ENTRY else part for part in base.launch()]
    return command + ['--engine', engine]


def wait_turn(engine):
    before = ENGINES[:ENGINES.index(engine)]
    predecessors = (base.previous.UNIT, 'moe-shifted-compact-13g-80-v1', base.UNIT,
                    *(unit(name) for name in before))
    while True:
        pending = []
        for earlier in predecessors:
            state = subprocess.run(['systemctl', 'show', '--value', '-p', 'ActiveState', earlier],
                                   check=True, capture_output=True, text=True, timeout=5).stdout.strip()
            if state not in ('inactive', 'failed'):
                pending.append(earlier)
        if not pending:
            return
        publish(engine, 'waiting_for_predecessor', active_units=pending)
        sleep(30)


def worker(job_path):
    import pynvml

    job = read_json(job_path)
    engine = job['arm']
    parent = base.ROOT / engine
    path = parent / 'config.json'
    cfg = read_json(path)
    if digest(cfg) != job['binding'] or cfg['engine'] != engine:
        raise ValueError('Standalone engine job identity differs')
    checked_outputs(base.SOURCE, cfg['source_sha256'])
    checked_outputs(Path('/'), {name.lstrip('/'): sha for name, sha in cfg['artifacts'].items()})
    paths = ['/opt/moe/project', '/opt/moe/data/runtime_deps']
    if 'author_path' in cfg:
        author = Path(cfg['author_path'])
        checked_outputs(author, cfg['author_sha256'])
        paths.insert(1, str(author))
    env = dict(os.environ, PYTHONPATH=':'.join(paths), HF_HOME='/dev/shm/author-hf',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env['LD_LIBRARY_PATH'] = ':'.join(['/usr/local/lib/python3.12/site-packages/torch/lib',
                                       '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib',
                                       env.get('LD_LIBRARY_PATH', '')])
    lease = job['lease_path']
    folder = parent / 'attempts' / job['attempt_nonce']
    folder.mkdir(parents=True)
    peak = 0
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def sample():
        nonlocal peak
        peak = max(peak, int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used))
        if peak > cfg['gpu_sample_bytes']:
            raise RuntimeError(f'{engine} exceeded the sampled 13 GB target: {peak}')

    try:
        for phase, count in [('smoke', 2), ('formal', cfg['requests'])]:
            check_lease(lease)
            publish(engine, phase, attempt=str(folder), requests=count)
            args = [sys.executable, '-B', '-m', 'moe_am.' + cfg['module'], '--config', str(path),
                    '--model', cfg['model_path'], '--lease', lease, '--output', str(folder / phase)]
            if phase == 'smoke':
                args.append('--smoke')
            base.child(args, folder / f'{phase}.log', env, lease, sample)
            result = read_json(folder / phase / 'complete.json')
            if result['passed'] is not True or result['requests'] != count:
                raise ValueError(f'{engine} returned an incomplete {phase} receipt')
    finally:
        pynvml.nvmlShutdown()
    files = {str(p.relative_to(parent)): sha_file(p) for p in folder.rglob('*.json')}
    atomic_json(parent / 'measurement.json',
                dict(**{key: job[key] for key in ('stage', 'policy', 'arm', 'round', 'binding')},
                     passed=True, peak_sample_bytes=peak, attempt=str(folder), files=files))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=cfg['requests'], at=now()))


def run(engine):
    require_controller_limits()
    parent, execution = base.ROOT / engine, base.EXECUTION / engine
    parent.mkdir(parents=True, exist_ok=True)
    execution.mkdir(parents=True, exist_ok=True)
    with (execution / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, path = configuration(engine), parent / 'config.json'
        if path.is_file() and read_json(path) != cfg:
            raise ValueError('Frozen author port configuration changed')
        base.budget(96 << 20)
        atomic_json(path, cfg)
        snapshot = execution / 'source'
        snapshot.mkdir(exist_ok=True)
        for name in cfg['source_sha256']:
            shutil.copyfile(base.SOURCE / name, snapshot / name)
        (parent / 'REPRODUCE.txt').write_text(shlex.join(launch(engine)) + '\n', encoding='utf-8')
        report = lambda phase, **data: publish(engine, phase, **data)
        attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                          ROOT=base.ROOT, EXECUTION=execution, budget=base.budget, publish=report)
        try:
            publish(engine, 'queued')
            wait_turn(engine)
            publish(engine, 'waiting_for_idle_gpu')
            label = 'native-' + engine.replace('_', '-') + '-13g'
            attempt(label, parent / 'measurement.json', None, gpu=True,
                    job=dict(stage=label, policy='author_runtime', arm=engine, round=0, binding=digest(cfg)))
            publish(engine, 'complete')
        except BaseException as error:
            publish(engine, 'interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit', 'launch', 'run', 'status', 'worker'])
    parser.add_argument('--engine', choices=ENGINES)
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.engine is None:
        parser.error('--engine is required')
    elif args.action == 'audit':
        print(configuration(args.engine))
        print(base.budget(96 << 20))
    elif args.action == 'launch':
        print(shlex.join(launch(args.engine)))
    elif args.action == 'status':
        print((base.ROOT / args.engine / 'status.json').read_text())
    else:
        run(args.engine)
