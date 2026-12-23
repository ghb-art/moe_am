"""Guarded, resumable controller for a single-prediction local-routing experiment.

The supplied JSON config names an experiment worker and ordered stages.  A
worker is invoked as ``python -m MODULE --job JOB``; it must atomically write
``OUTPUT/receipts/STAGE.json`` containing ``passed: true``, the supplied
``identity`` and ``stage``, and an ``outputs`` map of relative paths to SHA256.
All underlying completed experiments and model assets are read only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import time

from .common import atomic_json, digest, now, read_json, sha_file
from .guard import admission_allowed, retry_container
from .history_prediction import configure
from .history_v2_budget import v2_budget
from .joint_guard import Monitor

PROJECT = Path('/opt/moe/project')
RESULTS = Path('/opt/moe/data/results')
DEFAULT_OUTPUT = RESULTS / 'local_single_fast_v1'
DEFAULT_EXECUTION = Path('/opt/moe/data/execution/local_single_fast_v1')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
PRIOR = RESULTS / 'deepseek_five_core_comparison_v1'
SCHEMA = 'local-single-pipeline-v1'
BASE_SOURCES = ('moe_am/local_single_pipeline.py', 'moe_am/guard.py',
                'moe_am/joint_guard.py', 'moe_am/bootstrap.py',
                'moe_am/common.py', 'moe_am/history_prediction.py',
                'moe_am/history_v2_budget.py')


def _inside(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def _safe_file(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('Expected a relative path')
    path = Path(root) / name
    if not _inside(path, root) or path.is_symlink() or not path.is_file():
        raise ValueError('Missing or unsafe file: ' + str(path))
    return path


def budget(additional=0, *, execution=DEFAULT_EXECUTION):
    """Count old/new results and this run's external execution artifacts."""
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid budget allowance')
    external = 0
    execution = Path(execution)
    if execution.exists() and not _inside(execution, RESULTS):
        for p in execution.rglob('*'):
            try:
                if p.is_file(): external += p.stat().st_size
            except FileNotFoundError:
                continue
    used = v2_budget(additional + external, limit_bytes=24 << 30)
    return {'results_bytes': used, 'execution_bytes': external,
            'free_bytes': shutil.disk_usage(RESULTS).free}


class BudgetMonitor(Monitor):
    """Fail closed if the shared results budget becomes exhausted mid-job."""
    def __init__(self, *args, execution=DEFAULT_EXECUTION, **kwargs):
        self.execution = Path(execution)
        self.budget_error = None
        super().__init__(*args, **kwargs)

    def _combine_visibility(self, state, **kwargs):
        result = super()._combine_visibility(state, **kwargs)
        try:
            budget(execution=self.execution)
        except (OSError, ValueError, RuntimeError) as exc:
            self.budget_error = str(exc)
            result['idle'] = False
            result['gpu_service_blockers'] = list(result.get('gpu_service_blockers', [])) + [
                'Experiment storage budget: ' + str(exc)]
        return result

    def wait(self, gpu=False):
        """Exit on capacity exhaustion; retry only transient platform busy."""
        last_print = 0.0
        while time.monotonic() < self.not_before or not admission_allowed(
                self.state, self.state.get('idle_seconds', 0), gpu):
            if self.budget_error is not None:
                raise RuntimeError('Experiment storage budget: ' + self.budget_error)
            budget(execution=self.execution)
            if time.time() - last_print >= 30:
                print(json.dumps({'phase': 'waiting_business_or_resource', 'GPU_job': gpu,
                    'idle': self.state.get('idle', False),
                    'idle_seconds': self.state.get('idle_seconds', 0),
                    'error': self.state.get('error')}), flush=True)
                last_print = time.time()
            time.sleep(1)
        if self.budget_error is not None:
            raise RuntimeError('Experiment storage budget: ' + self.budget_error)
        budget(execution=self.execution)


def validate_config(config):
    if not isinstance(config, dict) or config.get('schema') != SCHEMA:
        raise ValueError('Invalid pipeline config schema')
    output = Path(config.get('output_dir', str(DEFAULT_OUTPUT)))
    execution = Path(config.get('execution_dir', str(DEFAULT_EXECUTION)))
    if output.resolve().parent != RESULTS.resolve() or output.resolve() == RESULTS.resolve():
        raise ValueError('Output must be a dedicated direct child of results')
    if not _inside(execution, '/opt/moe/data/execution') or execution.resolve() == Path('/opt/moe/data/execution').resolve():
        raise ValueError('Execution must be a dedicated child of execution')
    if output.is_symlink() or execution.is_symlink():
        raise ValueError('Output/execution directory cannot be a symlink')
    if config.get('model_path', str(MODEL)) != str(MODEL) or config.get('model_revision', REVISION) != REVISION:
        raise ValueError('Model path or pinned revision differs')
    module = config.get('worker_module')
    if not isinstance(module, str) or not re.fullmatch(r'moe_am\.[a-z][a-z0-9_]*', module):
        raise ValueError('Expected one local worker module')
    stages = config.get('stages')
    if not isinstance(stages, list) or not stages:
        raise ValueError('Ordered stage definitions are required')
    names = []
    for stage in stages:
        if not isinstance(stage, dict) or not re.fullmatch(r'[a-z][a-z0-9_]*', str(stage.get('name', ''))):
            raise ValueError('Invalid stage name')
        if type(stage.get('gpu')) is not bool:
            raise ValueError('Each stage explicitly declares gpu true/false')
        stage_module = stage.get('worker_module', module)
        if not isinstance(stage_module, str) or not re.fullmatch(r'moe_am\.[a-z][a-z0-9_]*', stage_module):
            raise ValueError('Stage worker must be one local module')
        if set(stage) & {'stage', 'identity', 'lease_path', 'output_dir', 'model_path',
                         'model_revision', 'run_config_path'}:
            raise ValueError('Stage cannot override reserved worker fields')
        names.append(stage['name'])
    if len(names) != len(set(names)):
        raise ValueError('Stage names must be unique')
    sources = config.get('sources', [])
    if not isinstance(sources, list) or any(not isinstance(s, str) for s in sources):
        raise ValueError('Source inventory must be a list of paths')
    inputs = config.get('inputs', {})
    if not isinstance(inputs, dict) or any(not isinstance(k, str) or not re.fullmatch(r'[0-9a-f]{64}', str(v)) for k, v in inputs.items()):
        raise ValueError('Inputs must map paths to SHA256')
    options = config.get('worker_options', {})
    if not isinstance(options, dict) or set(options) & {
            'name', 'gpu', 'stage', 'identity', 'lease_path', 'output_dir',
            'model_path', 'model_revision', 'run_config_path', 'worker_module'}:
        raise ValueError('Worker options cannot override reserved worker fields')
    return output, execution, module, stages


def freeze(config):
    """Snapshot identity and sources; reject any subsequent drift on resume."""
    output, execution, module, stages = validate_config(config)
    budget(32 << 20, execution=execution)
    worker_sources = {s.get('worker_module', module).replace('.', '/') + '.py' for s in stages}
    worker_sources.add(module.replace('.', '/') + '.py')
    source_names = sorted(set(BASE_SOURCES) | set(config.get('sources', [])) | worker_sources)
    sources = {name: sha_file(_safe_file(PROJECT, name)) for name in source_names}
    pinned = {
        str(PRIOR / 'source_manifest.json'): None,
        str(PRIOR / 'complete.json'): None,
    }
    pinned.update(config.get('inputs', {}))
    for name, expected in list(pinned.items()):
        p = Path(name)
        if not p.is_absolute() or p.is_symlink() or not p.is_file():
            raise ValueError('Input must be an existing absolute regular file: ' + name)
        actual = sha_file(p)
        if expected is not None and actual != expected:
            raise ValueError('Input SHA differs: ' + name)
        pinned[name] = actual
    prior_source = read_json(PRIOR / 'source_manifest.json')
    prior_receipt = read_json(PRIOR / 'complete.json')
    if (prior_source.get('passed') is not True or prior_source.get('model_revision') != REVISION
            or prior_source.get('request_count') != 50 or prior_receipt.get('passed') is not True
            or prior_receipt.get('source_manifest_sha256') != sha_file(PRIOR / 'source_manifest.json')):
        raise ValueError('Prior fixed model/data audit is incomplete')
    if not MODEL.is_dir() or not (MODEL / '.moe_am_verified.json').is_file():
        raise ValueError('Pinned checkpoint or its verification receipt is missing')
    pinned[str(MODEL / '.moe_am_verified.json')] = sha_file(MODEL / '.moe_am_verified.json')
    body = {'schema': SCHEMA, 'model_path': str(MODEL), 'model_revision': REVISION,
            'config': config, 'sources': sources, 'inputs': pinned,
            'limits': {'results_bytes': 24 << 30, 'disk_reserve_bytes': 20 << 30}}
    identity = digest(body)
    record = dict(body, identity=identity)
    manifest = output / 'run_config.json'
    if manifest.exists():
        if read_json(manifest) != record:
            raise ValueError('Frozen experiment identity changed')
    else:
        output.mkdir(parents=True, exist_ok=True)
        for name, expected in sources.items():
            src, dst = PROJECT / name, output / 'source_snapshot' / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and sha_file(dst) != expected:
                raise ValueError('Existing source snapshot differs: ' + name)
            if not dst.exists(): shutil.copy2(src, dst)
            if sha_file(dst) != expected: raise ValueError('Source snapshot mismatch: ' + name)
        atomic_json(manifest, record)
    verify(record, output)
    return record


def verify(record, output):
    body = {k: v for k, v in record.items() if k != 'identity'}
    if digest(body) != record.get('identity'):
        raise ValueError('Configuration identity changed')
    for name, expected in record['sources'].items():
        if sha_file(_safe_file(PROJECT, name)) != expected or sha_file(_safe_file(Path(output) / 'source_snapshot', name)) != expected:
            raise ValueError('Frozen source changed: ' + name)
    for name, expected in record['inputs'].items():
        p = Path(name)
        if p.is_symlink() or not p.is_file() or sha_file(p) != expected:
            raise ValueError('Frozen input changed: ' + name)


def check_worker_receipt(output, stage, identity):
    path = _safe_file(output, 'receipts/' + stage + '.json')
    data = read_json(path)
    if data.get('passed') is not True or data.get('stage') != stage or data.get('identity') != identity:
        raise ValueError('Stage worker receipt identity or pass status differs: ' + stage)
    outputs = data.get('outputs')
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError('Nonempty stage receipt output map is required')
    for name, expected in outputs.items():
        if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
            raise ValueError('Invalid output SHA: ' + str(name))
        if sha_file(_safe_file(output, name)) != expected:
            raise ValueError('Stage output SHA differs: ' + name)
    return path


def check_stage(output, stage, identity):
    marker = Path(output) / 'stages' / (stage + '.json')
    if not marker.is_file(): return False
    result = read_json(marker)
    worker = check_worker_receipt(output, stage, identity)
    if (result.get('passed') is not True or result.get('identity') != identity
            or result.get('stage') != stage or result.get('worker_receipt_sha256') != sha_file(worker)):
        raise ValueError('Committed stage receipt differs: ' + stage)
    return True


def _write_status(output, phase, monitor=None, **fields):
    record = {'schema': SCHEMA, 'phase': phase, 'updated_at': now(), **fields}
    if monitor is not None: record['lease_path'] = str(monitor.path)
    atomic_json(Path(output) / 'status.json', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def status(output=DEFAULT_OUTPUT):
    path = Path(output) / 'status.json'
    value = read_json(path) if path.exists() else {'phase': 'not_started'}
    lease_path = value.get('lease_path')
    lease = {}
    if lease_path and Path(lease_path).is_file():
        try: lease = read_json(lease_path)
        except (OSError, ValueError): pass
    try: pid = int(Path(lease_path).stem.split('_', 1)[0]) if lease_path else 0
    except (ValueError, TypeError): pid = 0
    alive = bool(pid and Path('/proc', str(pid)).exists())
    fresh = bool(alive and time.time() <= lease.get('expires_at', 0))
    return {'recorded': value, 'controller_alive': alive, 'lease_fresh': fresh,
            'business_idle': lease.get('idle') if fresh else None,
            'blockers': lease.get('gpu_service_blockers', []) if fresh else [],
            'output_dir': str(output)}


def run(config):
    output, execution, module, stages = validate_config(config)
    budget(64 << 20, execution=execution)
    output.mkdir(parents=True, exist_ok=True)
    execution.mkdir(parents=True, exist_ok=True)
    with (output / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            record = freeze(config)
            with BudgetMonitor(directory=execution / 'guard', execution=execution) as monitor:
                configure(monitor, output, MODEL)
                for stage in stages:
                    name = stage['name']
                    verify(record, output)
                    budget(32 << 20, execution=execution)
                    if check_stage(output, name, record['identity']):
                        continue
                    _write_status(output, name, monitor)
                    job = dict(config.get('worker_options', {}), **stage,
                        stage=name, output_dir=str(output), model_path=str(MODEL),
                        model_revision=REVISION, identity=record['identity'],
                        lease_path=str(monitor.path), run_config_path=str(output / 'run_config.json'))
                    job_path = execution / 'jobs' / (name + '.json')
                    atomic_json(job_path, job)
                    stage_module = stage.get('worker_module', module)
                    attempt = retry_container(monitor, ['python', '-m', stage_module, '--job', str(job_path)],
                                              gpu=stage['gpu'], label='local-single-' + name)
                    verify(record, output)
                    budget(execution=execution)
                    receipt = check_worker_receipt(output, name, record['identity'])
                    atomic_json(output / 'stages' / (name + '.json'), {
                        'stage': name, 'identity': record['identity'], 'passed': True,
                        'worker_receipt_sha256': sha_file(receipt), 'attempt': str(attempt),
                        'attempt_sha256': sha_file(attempt / 'complete.json'), 'completed_at': now()})
                _write_status(output, 'complete', monitor, identity=record['identity'])
        except BaseException as exc:
            _write_status(output, 'stopped_error', error_type=type(exc).__name__, error=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'status', 'verify'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.command == 'status':
        print(json.dumps(status(args.output_dir), ensure_ascii=False, indent=2)); return
    if args.command == 'verify':
        record = read_json(args.output_dir / 'run_config.json'); verify(record, args.output_dir)
        print(json.dumps({'passed': True, 'identity': record['identity']})); return
    if args.config is None: parser.error('run requires --config')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    run(read_json(args.config))


if __name__ == '__main__': main()
