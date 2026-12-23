"""Guarded entry point for the DeepSeek gamma-only system comparison.

Each stage is accepted only from its own verified receipt. The initial audit
is CPU-only and reads the previous evidence without altering it.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
from pathlib import Path
import shutil
import unittest

from .c4_guarded_docker_v1 import run_cpu_container
from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import BudgetMonitor, MODEL, budget

ROOT = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_gamma_async_system_v1')
PROJECT = Path('/opt/moe/project')
SCHEMA = 'deepseek-gamma-async-system-v1'
MAX_NEW_BYTES = 3 << 30
AUDIT_SOURCES = ('moe_am/gamma_async_system.py', 'moe_am/gamma_async_audit.py',
                 'moe_am/c4_guarded_docker_v1.py', 'moe_am/guard.py',
                 'moe_am/joint_guard.py', 'moe_am/local_single_pipeline.py',
                 'moe_am/five_core_gate_boundary.py', 'moe_am/history_capture_v2.py',
                 'moe_am/joint_collector.py', 'moe_am/common.py')
CONTRACT_MODULES = ('tests.test_gamma_async_audit', 'tests.test_gamma_async_system', 'tests.test_gamma_async_accuracy',
                    'tests.test_gamma_async_cpu_index', 'tests.test_gamma_async_lifecycle',
                    'tests.test_gamma_async_guard', 'tests.test_gamma_async_report',
                    'tests.test_local_first_rms_gate_proxy_v1')
CONTRACT_SOURCES = ('moe_am/gamma_async_system.py', 'moe_am/gamma_async_audit.py',
                    'moe_am/gamma_async_guard.py', 'moe_am/gamma_async_accuracy.py',
                    'moe_am/gamma_async_cpu_index.py', 'moe_am/gamma_async_lifecycle.py',
                    'moe_am/gamma_async_report.py', 'moe_am/local_first_rms_ab_v1.py',
                    'moe_am/local_first_rms_gate_proxy_v1.py')


def _bytes(root):
    if not root.exists(): return 0
    total = 0
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('Symlink in new experiment output: '+str(path))
        if path.is_file(): total += path.stat().st_size
    return total


def check_budget(additional=0):
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid space allowance')
    total = _bytes(ROOT)+_bytes(EXECUTION)
    if total+additional > MAX_NEW_BYTES:
        raise RuntimeError('New experiment would exceed 3 GiB')
    common = budget(additional, execution=EXECUTION)
    return {'new_bytes':total, **common}


class GammaMonitor(BudgetMonitor):
    def _combine_visibility(self, state, **kwargs):
        result = super()._combine_visibility(state, **kwargs)
        try:
            check_budget()
        except (OSError, ValueError, RuntimeError) as exc:
            self.budget_error = str(exc)
            result['idle'] = False
            result['gpu_service_blockers'] = list(result.get('gpu_service_blockers', []))+[str(exc)]
        return result


def source_identity():
    values = {}
    for name in AUDIT_SOURCES:
        path = PROJECT/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Required source missing: '+name)
        values[name] = sha_file(path)
    return values


def status():
    value = read_json(ROOT/'status.json') if (ROOT/'status.json').is_file() else {'phase':'not_started'}
    marker = ROOT/'receipts'/'audit.json'
    return {'recorded':value, 'audit_receipt':str(marker) if marker.is_file() else None,
            'output_dir':str(ROOT)}


def _status(phase, **kwargs):
    value = {'schema':SCHEMA, 'phase':phase, 'updated_at':now(), **kwargs}
    atomic_json(ROOT/'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run_audit():
    assert_host_io_cap()
    if ROOT.is_symlink() or EXECUTION.is_symlink():
        raise ValueError('Experiment paths cannot be symlinks')
    ROOT.mkdir(parents=True, exist_ok=True); EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'audit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = ROOT/'receipts'/'audit.json'; path = ROOT/'reuse_and_resource_audit.json'
        if marker.is_file():
            record = read_json(marker)
            if (record.get('passed') is not True or not path.is_file()
                    or record.get('output_sha256') != sha_file(path)):
                raise ValueError('Existing audit receipt differs')
            return record
        if path.exists():
            raise RuntimeError('Uncommitted audit retained; diagnose before retry')
        check_budget(128 << 20)
        sources = source_identity()
        for name, expected in sources.items():
            target = ROOT/'source_snapshot'/'audit'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if sha_file(target) != expected: raise ValueError('Snapshot differs: '+name)
            else: shutil.copy2(PROJECT/name, target)
        try:
            with GammaMonitor(directory=EXECUTION/'guard', execution=EXECUTION) as monitor:
                configure(monitor, ROOT, MODEL)
                while True:
                    _status('waiting_audit', lease_path=str(monitor.path))
                    monitor.wait(gpu=False)
                    try:
                        _status('audit_running', lease_path=str(monitor.path))
                        attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                            'python3', '-m', 'moe_am.gamma_async_audit', '--lease', str(monitor.path)],
                            label='gamma-async-audit')
                        break
                    except BusinessBusy:
                        if path.exists(): raise RuntimeError('Interrupted audit output requires inspection')
                        monitor.rearm()
                if source_identity() != sources:
                    raise ValueError('Audit source changed during execution')
                data = read_json(path)
                if data.get('passed') is not True or data.get('requests') != 50:
                    raise ValueError('Source audit failed')
                check_budget()
                record = {'passed':True, 'stage':'audit', 'time':now(), 'sources':sources,
                          'output_sha256':sha_file(path), 'attempt':str(attempt),
                          'attempt_complete_sha256':sha_file(attempt/'complete.json'),
                          'release_sha256':sha_file(attempt/'release.json')}
                atomic_json(marker, record)
                _status('audit_complete', audit_sha256=record['output_sha256'])
                return record
        except BaseException as exc:
            _status('audit_stopped', error_type=type(exc).__name__, error=str(exc))
            raise


def _verify_audit():
    marker, result = ROOT/'receipts'/'audit.json', ROOT/'reuse_and_resource_audit.json'
    if marker.is_symlink() or result.is_symlink() or not marker.is_file() or not result.is_file():
        raise ValueError('The completed source audit is required')
    data = read_json(marker)
    if data.get('passed') is not True or data.get('output_sha256') != sha_file(result):
        raise ValueError('Source audit receipt differs')
    return sha_file(marker)


def _contract_sources():
    """Bind old Graph dependencies and all new fixed-stage scientific code."""
    previous = read_json(ROOT.parent/'local_single_graph_fused_reuse_v1'/'run_config.json')
    names = set(previous['sources']) | set(CONTRACT_SOURCES)
    names |= {name.replace('.', '/')+'.py' for name in CONTRACT_MODULES}
    result = {}
    for name in sorted(names):
        path = PROJECT/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Required contract source missing: '+name)
        result[name] = sha_file(path)
        if name in previous['sources'] and result[name] != previous['sources'][name]:
            raise ValueError('Reused Graph source differs from its audited identity: '+name)
    return result


def _contract_log(text, expected):
    lines = text.splitlines()
    passed = [line for line in lines if re.fullmatch(
        r'test_[A-Za-z0-9_]+ \(tests\.[A-Za-z0-9_.]+\) \.\.\. ok', line)]
    summaries = [line for line in lines if re.fullmatch(r'Ran [0-9]+ tests? in [0-9.]+s', line)]
    if (len(passed) != expected or len(set(passed)) != expected or len(summaries) != 1
            or not summaries[0].startswith(f'Ran {expected} tests ') or 'OK' not in lines
            or any(re.search(r'\b(skip(?:ped)?|expected failures?|unexpected success(?:es)?)\b', x,
                             flags=re.IGNORECASE) for x in lines)):
        raise ValueError('Fixed-image contracts failed, skipped, or had unexpected coverage')
    return {'passed':True, 'tests':expected, 'skipped':0}


def _expected_contract_tests():
    suite = unittest.defaultTestLoader.loadTestsFromNames(CONTRACT_MODULES)
    count = suite.countTestCases()
    if count < 1:
        raise ValueError('Contract test suite is empty')
    return count


def _freeze_contract_sources(sources):
    for name, wanted in sources.items():
        dest = ROOT/'source_snapshot'/'contracts'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.is_symlink() or sha_file(dest) != wanted:
                raise ValueError('Contract source snapshot differs: '+name)
        else:
            shutil.copy2(PROJECT/name, dest)
            if sha_file(dest) != wanted: raise ValueError('Contract source copy differs: '+name)


def _verify_contract_receipt():
    marker = ROOT/'receipts'/'contracts.json'
    if not marker.is_file() or marker.is_symlink():
        raise ValueError('Fixed-image contract tests have not passed')
    data = read_json(marker)
    if (data.get('passed') is not True or data.get('skipped') != 0
            or data.get('audit_receipt_sha256') != _verify_audit()
            or data.get('sources') != _contract_sources()):
        raise ValueError('Contract source or audit identity differs')
    for key in ('test_log',):
        if not Path(data[key]).is_file() or sha_file(data[key]) != data[key+'_sha256']:
            raise ValueError('Contract test evidence changed: '+key)
    attempt = Path(data['attempt'])
    for name, key in (('complete.json','attempt_complete_sha256'), ('release.json','release_sha256')):
        if not (attempt/name).is_file() or sha_file(attempt/name) != data[key]:
            raise ValueError('Contract container release evidence changed')
    for name, wanted in data['sources'].items():
        path = ROOT/'source_snapshot'/'contracts'/name
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise ValueError('Contract snapshot changed: '+name)
    return data


def run_prepare():
    from .gamma_async_guard import GammaBudgetMonitor, run_budget
    assert_host_io_cap(); _verify_audit()
    if ROOT.is_symlink() or EXECUTION.is_symlink(): raise ValueError('Unsafe experiment path')
    ROOT.mkdir(parents=True, exist_ok=True); EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'contracts.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = ROOT/'receipts'/'contracts.json'
        if marker.is_file(): return _verify_contract_receipt()
        sources = _contract_sources(); expected = _expected_contract_tests()
        run_budget(additional=128 << 20); _freeze_contract_sources(sources)
        identity = digest({'schema':SCHEMA, 'audit':_verify_audit(), 'sources':sources,
                           'tests':list(CONTRACT_MODULES), 'test_count':expected,
                           'model':str(MODEL), 'revision':'604d5664dddd88a0433dbae533b7fe9472482de0'})
        try:
            with GammaBudgetMonitor() as monitor:
                configure(monitor, ROOT, MODEL)
                while True:
                    _status('waiting_contracts', lease_path=str(monitor.path), identity=identity)
                    monitor.wait(gpu=False)
                    try:
                        _status('contracts_running', lease_path=str(monitor.path), identity=identity)
                        attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                            'python3', '-m', 'unittest', '-v', *CONTRACT_MODULES],
                            label='gamma-async-contracts')
                        break
                    except BusinessBusy:
                        monitor.rearm()
                if sources != _contract_sources():
                    raise ValueError('Frozen contract sources changed during testing')
                test_log = attempt/'worker.log'
                result = _contract_log(test_log.read_text(), expected)
                result.update(identity=identity, sources=sources, modules=list(CONTRACT_MODULES),
                    audit_receipt_sha256=_verify_audit(), test_log=str(test_log),
                    test_log_sha256=sha_file(test_log), attempt=str(attempt),
                    attempt_complete_sha256=sha_file(attempt/'complete.json'),
                    release_sha256=sha_file(attempt/'release.json'), completed_at=now())
                run_budget(additional=1 << 20)
                atomic_json(marker, result)
                atomic_json(ROOT/'system_config.json', {'schema':SCHEMA, 'identity':identity,
                    'model_path':str(MODEL), 'model_revision':'604d5664dddd88a0433dbae533b7fe9472482de0',
                    'dtype':'bfloat16', 'batch_size':1, 'decoding':'greedy',
                    'max_new_tokens':65, 'target_layers':list(range(2,27)), 'seed':17,
                    'timing_request_ids':['gsm8k:test:642','gsm8k:test:504','gsm8k:test:4',
                                          'gsm8k:test:426','gsm8k:test:363'],
                    'model_placement':'prior native GPU auto placement; audit actual device distribution',
                    'previous_13gb_limit':'explicitly cancelled by user for this experiment',
                    'GPU_priority':'site GPU priority; continuous 60s idle admission',
                    'CPU_quota':4, 'GPU_job_host_memory_limit_bytes':64 << 30,
                    'results_budget_bytes':24 << 30, 'new_run_budget_bytes':MAX_NEW_BYTES,
                    'disk_reserve_bytes':20 << 30, 'source_receipt_sha256':sha_file(marker),
                    'audit_receipt_sha256':_verify_audit(), 'completed_at':now()})
                _status('contracts_complete', identity=identity, tests=expected)
                return result
        except BaseException as exc:
            _status('contracts_stopped', error_type=type(exc).__name__, error=str(exc))
            raise


def _extra_contracts(stage, module_name, test_module, monitor):
    """Newly implemented stages get an independent frozen test receipt."""
    name = 'extra_'+stage
    marker = ROOT/'receipts'/(name+'.json')
    paths = [module_name.replace('.', '/')+'.py', test_module.replace('.', '/')+'.py']
    if module_name == 'moe_am.gamma_async_experiment':
        paths += ['moe_am/gamma_async_trial.py', 'tests/test_gamma_async_trial.py']
    sources = {}
    for item in paths:
        path = PROJECT/item
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Required stage code is not yet implemented: '+item)
        sources[item] = sha_file(path)
    if marker.is_file():
        data = read_json(marker)
        if (data.get('passed') is not True or data.get('sources') != sources
                or sha_file(data['test_log']) != data['test_log_sha256']):
            raise ValueError('Stage-specific source or test evidence changed')
        for item, wanted in sources.items():
            dest = ROOT/'source_snapshot'/name/item
            if dest.is_symlink() or not dest.is_file() or sha_file(dest) != wanted:
                raise ValueError('Stage-specific source snapshot changed')
        return data
    tests = [test_module]
    if module_name == 'moe_am.gamma_async_experiment': tests.append('tests.test_gamma_async_trial')
    count = unittest.defaultTestLoader.loadTestsFromNames(tests).countTestCases()
    if count < 1: raise ValueError('Stage-specific contract suite is empty')
    for item, wanted in sources.items():
        dest = ROOT/'source_snapshot'/name/item
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.is_symlink() or sha_file(dest) != wanted: raise ValueError('Stage snapshot differs')
        else: shutil.copy2(PROJECT/item, dest)
    while True:
        monitor.wait(gpu=False)
        try:
            attempt = run_cpu_container(monitor, ['env','CUDA_VISIBLE_DEVICES=',
                'python3','-m','unittest','-v',*tests], label='gamma-'+name)
            break
        except BusinessBusy:
            monitor.rearm()
    if any(sha_file(PROJECT/item) != wanted for item,wanted in sources.items()):
        raise ValueError('Stage-specific source changed during tests')
    log = attempt/'worker.log'; outcome = _contract_log(log.read_text(),count)
    outcome.update(stage=stage, sources=sources, modules=tests, test_log=str(log),
        test_log_sha256=sha_file(log), attempt=str(attempt),
        attempt_complete_sha256=sha_file(attempt/'complete.json'),
        release_sha256=sha_file(attempt/'release.json'), completed_at=now())
    check_budget(1 << 20); atomic_json(marker,outcome)
    return outcome


def _check_gpu_result(stage, identity):
    if stage == 'fixed_gpu':
        from .gamma_async_accuracy import _completed_stage
    elif stage == 'full_devices':
        from .gamma_async_full_accuracy import _completed_stage
    else:
        raise ValueError('Unknown accuracy phase')
    return _completed_stage(ROOT/'accuracy'/stage,identity)


def run_accuracy_phase(stage):
    from .gamma_async_guard import GammaBudgetMonitor, run_budget, run_gpu_container
    assert_host_io_cap(); contract = _verify_contract_receipt()
    if stage not in ('fixed_gpu','full_devices'): raise ValueError('Unknown accuracy phase')
    identity = contract['identity']
    if stage == 'full_devices' and _check_gpu_result('fixed_gpu', identity) is None:
        raise ValueError('GPU fixed-state A/B must finish first')
    if _check_gpu_result(stage,identity) is not None:
        return _check_gpu_result(stage,identity)
    worker = 'moe_am.gamma_async_accuracy' if stage == 'fixed_gpu' else 'moe_am.gamma_async_full_accuracy'
    test = 'tests.test_gamma_async_accuracy' if stage == 'fixed_gpu' else 'tests.test_gamma_async_full_accuracy'
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with GammaBudgetMonitor() as monitor:
                configure(monitor, ROOT, MODEL)
                if stage == 'full_devices':
                    _status('testing_full_devices', lease_path=str(monitor.path), identity=identity)
                    extra = _extra_contracts(stage,worker,test,monitor)
                else:
                    extra = None
                while True:
                    _verify_contract_receipt(); run_budget(additional=128 << 20)
                    if extra is not None:
                        for item,wanted in extra['sources'].items():
                            if sha_file(PROJECT/item) != wanted: raise ValueError('Full-device source changed')
                    _status('waiting_'+stage, lease_path=str(monitor.path), identity=identity)
                    monitor.wait(gpu=True)
                    job = {'stage':stage,'gpu':True,'identity':identity,'model_path':str(MODEL),
                           'model_revision':'604d5664dddd88a0433dbae533b7fe9472482de0',
                           'lease_path':str(monitor.path),'output_dir':str(ROOT),
                           'execution_dir':str(EXECUTION)}
                    job_path = EXECUTION/'jobs'/(stage+'.json'); atomic_json(job_path,job)
                    argv = ['python','-m',worker]
                    if stage == 'fixed_gpu': argv.append('fixed')
                    argv += ['--job',str(job_path)]
                    try:
                        _status(stage+'_running', lease_path=str(monitor.path), identity=identity)
                        attempt = run_gpu_container(monitor,argv,label='gamma-'+stage.replace('_','-'))
                        break
                    except BusinessBusy:
                        monitor.rearm()
                _verify_contract_receipt()
                if extra is not None:
                    for item,wanted in extra['sources'].items():
                        if sha_file(PROJECT/item) != wanted: raise ValueError('Full-device source changed')
                result = _check_gpu_result(stage,identity)
                if not result: raise ValueError('GPU accuracy stage has no verified complete receipt')
                run_budget(additional=1 << 20)
                receipt = {'passed':True,'stage':stage,'identity':identity,
                           'stage_receipt_sha256':sha_file(ROOT/'accuracy'/stage/'complete.json'),
                           'attempt':str(attempt),'attempt_complete_sha256':sha_file(attempt/'complete.json'),
                           'release_sha256':sha_file(attempt/'release.json'),'completed_at':now()}
                atomic_json(ROOT/'receipts'/(stage+'.json'),receipt)
                _status(stage+'_complete', identity=identity)
                return receipt
        except BaseException as exc:
            _status(stage+'_stopped', error_type=type(exc).__name__, error=str(exc))
            raise


def _live_complete(stage, identity):
    marker = ROOT/stage/'complete.json'
    if not marker.exists(): return None
    if marker.is_symlink() or not marker.is_file(): raise ValueError('Unsafe live-stage receipt')
    result = read_json(marker)
    outputs = result.get('outputs')
    if (result.get('passed') is not True or result.get('identity') != identity
            or result.get('stage') != stage or not isinstance(outputs,dict) or not outputs):
        raise ValueError('Invalid live-stage receipt: '+stage)
    for relative,wanted in outputs.items():
        path = ROOT/relative
        if (not isinstance(relative,str) or Path(relative).is_absolute()
                or not path.resolve().is_relative_to(ROOT.resolve()) or path.is_symlink()
                or not path.is_file() or sha_file(path) != wanted):
            raise ValueError('Live-stage output identity differs: '+str(relative))
    return result


def run_live_phase(stage):
    from .gamma_async_guard import GammaBudgetMonitor, run_budget, run_gpu_container
    assert_host_io_cap(); contract = _verify_contract_receipt(); identity = contract['identity']
    if stage not in ('smoke','request','profile','report'): raise ValueError('Unknown live phase')
    if _check_gpu_result('full_devices',identity) is None:
        raise ValueError('Full-device offline accuracy must finish before live work')
    prior = {'request':'smoke','profile':'request','report':'request'}.get(stage)
    if prior and _live_complete(prior,identity) is None:
        raise ValueError('Prior live phase incomplete: '+prior)
    if _live_complete(stage,identity) is not None: return _live_complete(stage,identity)
    worker, test = 'moe_am.gamma_async_experiment', 'tests.test_gamma_async_experiment'
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with GammaBudgetMonitor() as monitor:
                configure(monitor,ROOT,MODEL)
                _status('testing_'+stage,lease_path=str(monitor.path),identity=identity)
                extra = _extra_contracts('live',worker,test,monitor)
                while True:
                    _verify_contract_receipt(); run_budget(additional=128 << 20)
                    for item,wanted in extra['sources'].items():
                        if sha_file(PROJECT/item) != wanted: raise ValueError('Frozen live source changed')
                    gpu = stage != 'report'
                    _status('waiting_'+stage,lease_path=str(monitor.path),identity=identity)
                    monitor.wait(gpu=gpu)
                    job = {'stage':stage,'gpu':gpu,'identity':identity,'model_path':str(MODEL),
                           'model_revision':'604d5664dddd88a0433dbae533b7fe9472482de0',
                           'lease_path':str(monitor.path),'output_dir':str(ROOT),
                           'execution_dir':str(EXECUTION)}
                    job_path = EXECUTION/'jobs'/(stage+'.json'); atomic_json(job_path,job)
                    argv = ['python','-m',worker,'--job',str(job_path)]
                    try:
                        _status(stage+'_running',lease_path=str(monitor.path),identity=identity)
                        attempt = (run_gpu_container(monitor,argv,label='gamma-'+stage) if gpu
                                   else run_cpu_container(monitor,argv,label='gamma-'+stage))
                        break
                    except BusinessBusy:
                        monitor.rearm()
                _verify_contract_receipt()
                for item,wanted in extra['sources'].items():
                    if sha_file(PROJECT/item) != wanted: raise ValueError('Frozen live source changed')
                result = _live_complete(stage,identity)
                if not result: raise ValueError('Live phase has no verified completion receipt')
                run_budget(additional=1 << 20)
                receipt = {'passed':True,'stage':stage,'identity':identity,
                           'stage_receipt_sha256':sha_file(ROOT/stage/'complete.json'),
                           'attempt':str(attempt),'attempt_complete_sha256':sha_file(attempt/'complete.json'),
                           'release_sha256':sha_file(attempt/'release.json'),'completed_at':now()}
                atomic_json(ROOT/'receipts'/(stage+'.json'),receipt)
                _status(stage+'_complete',identity=identity)
                return receipt
        except BaseException as exc:
            _status(stage+'_stopped',error_type=type(exc).__name__,error=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit','prepare','smoke','accuracy','request','profile','report','run','status'))
    args = parser.parse_args()
    if args.command == 'status': result = status()
    elif args.command == 'audit': result = run_audit()
    elif args.command == 'prepare': result = run_prepare()
    elif args.command == 'accuracy':
        run_accuracy_phase('fixed_gpu'); result = run_accuracy_phase('full_devices')
    elif args.command in ('smoke','request','profile','report'):
        result = run_live_phase(args.command)
    elif args.command == 'run':
        run_audit(); run_prepare(); run_accuracy_phase('fixed_gpu'); run_accuracy_phase('full_devices')
        for phase in ('smoke','request','profile','report'): result = run_live_phase(phase)
        _status('complete', identity=result['identity'])
    else:
        raise RuntimeError('Stage not yet installed: '+args.command)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
