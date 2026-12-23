"""Guarded, source-bound continuation of the failed layer-1 supplement.

This is a new stage under the original run's 56 MiB budget.  It never
publishes the legacy supplement marker.  The original 711 sidecars remain
read-only; each remaining request gets an exact per-step FP32-key sidecar.
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
import uuid

from moe_am import coarse_1000_layer1 as study
from moe_am import coarse1000_layer1_worker as old
from moe_am.common import atomic_json, check_lease, digest, now, read_json, sha_file

PACKAGE = Path(__file__).resolve().parent
FILES = ('__init__.py', 'resume.py', 'real_adapter.py', 'runner.py',
         'test_resume.py', 'test_runner.py', 'test_real_adapter.py')
BASE = study.EX / 'continuation_v2'
RESULT = study.ROOT / 'supplement' / 'continuation_v2'
TEST_MODULES = ('coarse1000_resume_v2.test_resume', 'coarse1000_resume_v2.test_runner',
                'coarse1000_resume_v2.test_real_adapter')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def source_hashes():
    result = {}
    require(not PACKAGE.is_symlink() and PACKAGE.is_dir(), 'Unsafe continuation package')
    for name in FILES:
        path = PACKAGE / name
        require(path.is_file() and not path.is_symlink(), 'Missing continuation source: ' + name)
        result[name] = sha_file(path)
    return result


def config_body(legacy, hashes):
    return {'schema':'coarse1000-continuation-v2', 'legacy_identity':legacy['identity'],
            'legacy_config_sha256':sha_file(study.ROOT / 'run_config.json'),
            'build_manifest_sha256':sha_file(old.BUILD), 'model_revision':old.REVISION,
            'prefix_count':711, 'remaining_count':89, 'source_sha256':hashes,
            'storage':'per-request, per-decode native FP32 keys; old sidecars read-only',
            'input_policy':'original prompt and consumed decode token IDs'}


def current_config():
    legacy = study.verify_config()
    for stage in ('contracts', 'smoke'):
        require(study.completed(stage, legacy), 'Missing accepted old stage: ' + stage)
    require(not (study.ROOT / 'phases/supplement/complete.json').exists(),
            'Legacy supplement already sealed')
    require(sha_file(old.BUILD) == legacy['input_manifest_sha256'][str(old.BUILD)],
            'Build manifest differs from old frozen configuration')
    body = config_body(legacy, source_hashes())
    return dict(body, identity=digest(body))


def prepare():
    """Freeze small new sources without modifying any previous source/receipt."""
    study.reserve_remaining()
    config = current_config()
    path = BASE / 'config.json'
    if path.exists():
        require(not path.is_symlink() and read_json(path) == config, 'Continuation config changed')
    else:
        study.budget(sum((PACKAGE/name).stat().st_size for name in FILES) + (128 << 10))
        BASE.mkdir(parents=True, exist_ok=True)
        directory = BASE / 'source' / config['identity']
        directory.mkdir(parents=True, exist_ok=True)
        for name, expected in config['source_sha256'].items():
            target = directory / name
            if target.exists():
                require(not target.is_symlink() and target.is_file() and sha_file(target)==expected,
                        'Continuation snapshot collision')
            else:
                fd, tmp = tempfile.mkstemp(prefix='.'+name+'.', suffix='.partial', dir=directory)
                try:
                    with os.fdopen(fd,'wb') as out, (PACKAGE/name).open('rb') as source:
                        shutil.copyfileobj(source,out); out.flush(); os.fsync(out.fileno())
                    require(sha_file(tmp)==expected, 'Continuation snapshot differs')
                    os.link(tmp,target,follow_symlinks=False)
                finally:
                    Path(tmp).unlink(missing_ok=True)
                require(not target.is_symlink() and sha_file(target)==expected, 'Continuation snapshot changed')
        atomic_json(path, config)
    verify_snapshot(config)
    return config


def verify_snapshot(config):
    require(config == current_config(), 'Continuation source or old identity changed')
    for name, expected in config['source_sha256'].items():
        path = BASE / 'source' / config['identity'] / name
        require(not path.is_symlink() and path.is_file() and sha_file(path)==expected,
                'Continuation snapshot missing or changed: ' + name)


def validate_job(job, config, kind):
    require(isinstance(job, dict) and job.get('kind') == kind and
            job.get('continuation_identity') == config['identity'] and
            job.get('continuation_source_sha256') == config['source_sha256'] and
            job.get('identity') == config['legacy_identity'] and
            job.get('stage') == 'supplement' and job.get('protocol') == study.protocol() and
            isinstance(job.get('attempt_id'),str) and re.fullmatch('[0-9a-f]{32}',job['attempt_id']) is not None,
            'Continuation job identity differs')
    old.validate_job(job)
    verify_snapshot(config)


def worker_contracts(job, config):
    from moe_am.coarse1000_layer1_authorization import verify_worker_runtime
    validate_job(job, config, 'contracts')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU test must hide CUDA')
    verify_worker_runtime('contracts', job)
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES))
    require(result.testsRun > 0 and not result.errors and not result.failures and not result.skipped,
            'Continuation contracts failed or skipped')
    try:
        import torch
        require(not torch.cuda.is_initialized(), 'CPU contracts initialized CUDA')
    except ImportError:
        raise RuntimeError('Fixed image must include Torch')
    check_lease(job['lease_path']); study.budget(65536)
    path = BASE / ('contracts_proof_' + config['identity'] + '.json')
    proof = {'schema':'coarse1000-continuation-contracts-v2', 'identity':config['identity'],
             'passed':True, 'tests':result.testsRun, 'skipped':0, 'cuda_initialized':False}
    if path.exists():
        require(not path.is_symlink() and read_json(path)==proof, 'Contract proof collision')
    else:
        atomic_json(path, proof)
    return path


def contract_receipt(config):
    path = BASE / ('contracts_receipt_' + config['identity'] + '.json')
    require(path.is_file() and not path.is_symlink(), 'Fixed-image continuation contracts missing')
    result = read_json(path)
    proof = BASE / ('contracts_proof_' + config['identity'] + '.json')
    require(result.get('passed') is True and result.get('identity') == config['identity'] and
            proof.is_file() and not proof.is_symlink() and result.get('proof_sha256') == sha_file(proof),
            'Continuation contract receipt changed')
    details = read_json(proof)
    require(details.get('schema') == 'coarse1000-continuation-contracts-v2' and
            details.get('identity') == config['identity'] and details.get('passed') is True and
            details.get('skipped') == 0 and details.get('cuda_initialized') is False and
            type(details.get('tests')) is int and details['tests'] > 0,
            'Continuation contract proof invalid')
    attempt = Path(result.get('attempt',''))
    require(not attempt.is_symlink() and attempt.is_dir() and
            attempt.resolve().is_relative_to((study.EX/'guard'/'attempts').resolve()),
            'Continuation contract owner path invalid')
    for name, field in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                        ('complete.json','complete_sha256')):
        file = attempt/name
        require(not file.is_symlink() and file.is_file() and sha_file(file)==result.get(field),
                'Continuation contract owner proof differs: ' + name)
    terminal, release, complete = (read_json(attempt/name) for name in
                                   ('terminal.json','release.json','complete.json'))
    require(type(terminal.get('ExitCode')) is int and terminal['ExitCode']==0 and
            terminal.get('Running') is False and type(terminal.get('Pid')) is int and terminal['Pid']==0 and
            terminal.get('OOMKilled') is False and release.get('released') is True and
            complete.get('passed') is True and complete.get('GPU') is False and
            complete.get('business_revoked') is False, 'Continuation contract owner not released')
    job = Path(result.get('job_path',''))
    require(not job.is_symlink() and job.is_file() and
            job.resolve().is_relative_to((BASE/'jobs').resolve()) and sha_file(job)==result.get('job_sha256'),
            'Continuation contract job proof differs')
    require(read_json(job).get('continuation_identity')==config['identity'],
            'Continuation contract job identity differs')
    return result


def worker_resume(job, config):
    from moe_am.coarse1000_layer1_authorization import verify_worker_runtime
    validate_job(job, config, 'resume')
    verify_worker_runtime('supplement', job)
    contract_receipt(config)
    require(study.completed('contracts', study.verify_config()) and study.completed('smoke', study.verify_config()),
            'Original contracts/smoke missing')
    study.budget(1 << 20)
    import torch
    from moe_am.history_capture_v2 import decoder_spec, load_native, runtime_precision, validate_architecture
    from moe_am.local_single_cpu_core import CpuGateBank
    from moe_am.gamma_async_cpu_index import CpuGammaGate
    from moe_am.wildchat_collect import _memory_guard, _parameter_device_bytes
    from . import resume, real_adapter
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('highest')
    expected = read_json(old.SOURCE / 'collection/build/identity.json')
    require(runtime_precision() == expected['binding']['precision'], 'Original precision/software differs')
    native_job = {'model_key':'deepseek', 'model_path':str(study.MODEL), 'revision':old.REVISION,
                  'lease_path':job['lease_path'], 'gpu_memory_gib':34, 'cpu_memory_gib':48}
    memory = _memory_guard(job['lease_path'], study.ROOT)
    model = tokenizer = modules = gate = None
    try:
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer, loading, proof = load_native(native_job)
        memory(); spec, modules = decoder_spec(model, 'deepseek')
        validate_architecture(model, spec, modules)
        require(spec['source_sha256'] == expected['binding']['model_source_sha256'],
                'Native decoder source differs from old capture')
        gate = CpuGammaGate(CpuGateBank.from_checkpoint(study.MODEL, layers=(1,2)))
        rows, binding, callbacks = real_adapter.adapters(job, model, gate,
            core_path=PACKAGE/'resume.py', adapter_path=PACKAGE/'real_adapter.py',
            owner_guard=memory, source_binding=config['source_sha256'])
        try:
            result = resume.run_remaining(rows, **callbacks)
        except resume.EmbeddingMismatch as error:
            check_lease(job['lease_path']); study.budget(65536)
            RESULT.mkdir(parents=True, exist_ok=True)
            path = RESULT / ('embedding_mismatch_' + config['identity'] + '.json')
            detail = {'passed':False, 'identity':config['identity'], 'request_id':error.request_id,
                      'decode_step':error.step, 'token_id':error.token_id,
                      'diagnostics':list(error.diagnostics)}
            if path.exists():
                require(not path.is_symlink() and read_json(path)==detail, 'Mismatch diagnosis changed')
            else:
                atomic_json(path,detail)
            raise
        torch.cuda.synchronize(); memory(); check_lease(job['lease_path'])
        verify_snapshot(config)
        require(result['new_count']==89 and result['prefix_count']==711 and
                result['old_supplement_stage_complete'] is False, 'Continuation output count differs')
        RESULT.mkdir(parents=True, exist_ok=True); study.budget(1 << 20)
        path = RESULT / ('worker_complete_' + config['identity'] + '_' + job['attempt_id'] + '.json')
        output = {'schema':'coarse1000-continuation-worker-v2', 'identity':config['identity'],
                  'attempt_id':job['attempt_id'], 'passed':True, 'result':result, 'native_source_sha256':spec['source_sha256'],
                  'precision':runtime_precision(), 'official_proof':proof,
                  'parameter_device_bytes':_parameter_device_bytes(model)}
        if path.exists():
            require(not path.is_symlink() and read_json(path)==output, 'Worker result collision')
        else:
            atomic_json(path,output)
        return path
    finally:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        modules = gate = tokenizer = model = None
        gc.collect(); memory.stop()


def verify_saved_sidecars(config, result):
    """Recheck each v2 receipt and payload before accepting owner evidence.

    The original trace hashes were verified during replay; here we bind each
    retained receipt to the unchanged manifest and rehash each saved sidecar.
    Original 711 request files remain outside the new receipt index.
    """
    from . import resume
    require(sha_file(old.BUILD)==config['build_manifest_sha256'], 'Original build manifest changed')
    build, _ = old.manifests()
    rows=build['traces']; resume._manifest(rows)
    require(isinstance(result,dict) and result.get('passed') is True and
            result.get('prefix_count')==711 and result.get('new_count')==89 and
            result.get('old_supplement_stage_complete') is False,
            'Continuation results are not complete')
    binding=result.get('binding')
    require(isinstance(binding,dict) and binding.get('legacy_identity')==config['legacy_identity'] and
            binding.get('legacy_config_sha256')==config['legacy_config_sha256'] and
            binding.get('build_manifest_sha256')==config['build_manifest_sha256'] and
            binding.get('source_binding')==config['source_sha256'] and
            binding.get('identity')==digest({k:v for k,v in binding.items() if k!='identity'}),
            'Continuation receipt binding differs')
    index=result.get('receipt_index')
    require(isinstance(index,list) and len(index)==89 and
            result.get('receipt_ids')==[row['id'] for row in rows[711:]],
            'Continuation receipt index size/order differs')
    directory=study.ROOT/'supplement'/'build_keys_v2'
    for row,item in zip(rows[711:],index,strict=True):
        require(isinstance(item,dict) and set(item)=={'id','source_sha256','receipt_sha256'} and
                item['id']==row['id'] and item['source_sha256']==row['trace_sha256'],
                'Continuation source/request index differs')
        receipt_binding={**binding,'request_id':row['id'],'source_trace_sha256':row['trace_sha256']}
        found=old._existing_receipt(directory,row,receipt_binding,lambda:None)
        require(found is not None and sha_file(found[1])==item['receipt_sha256'],
                'Continuation request receipt or data changed: '+row['id'])
    return True


def resume_receipt(config):
    """Trust a completion only with its own worker and released GPU owner."""
    receipt = RESULT / ('owner_receipt_' + config['identity'] + '.json')
    require(receipt.is_file() and not receipt.is_symlink(), 'Continuation owner receipt missing')
    data = read_json(receipt)
    attempt_id=data.get('attempt_id')
    require(data.get('passed') is True and data.get('identity')==config['identity'] and
            isinstance(attempt_id,str) and re.fullmatch('[0-9a-f]{32}',attempt_id) is not None,
            'Continuation owner identity differs')
    proof=RESULT/('worker_complete_'+config['identity']+'_'+attempt_id+'.json')
    require(not proof.is_symlink() and proof.is_file() and sha_file(proof)==data.get('proof_sha256'),
            'Continuation worker proof changed')
    result=read_json(proof)
    require(result.get('identity')==config['identity'] and result.get('attempt_id')==attempt_id and
            result.get('passed') is True and result.get('result',{}).get('new_count')==89 and
            result.get('result',{}).get('prefix_count')==711 and
            result.get('result',{}).get('old_supplement_stage_complete') is False,
            'Continuation worker proof invalid')
    attempt=Path(data.get('attempt',''))
    require(not attempt.is_symlink() and attempt.is_dir() and
            attempt.resolve().is_relative_to((study.EX/'guard'/'attempts').resolve()),
            'Continuation GPU attempt invalid')
    for name, field in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                        ('complete.json','complete_sha256')):
        file=attempt/name
        require(not file.is_symlink() and file.is_file() and sha_file(file)==data.get(field),
                'Continuation GPU owner proof differs: '+name)
    terminal,release,complete=(read_json(attempt/name) for name in
                               ('terminal.json','release.json','complete.json'))
    require(type(terminal.get('ExitCode')) is int and terminal['ExitCode']==0 and
            terminal.get('Running') is False and type(terminal.get('Pid')) is int and terminal['Pid']==0 and
            terminal.get('OOMKilled') is False and release.get('released') is True and
            release.get('gpu_release',{}).get('verified') is True and complete.get('passed') is True and
            complete.get('GPU') is True and complete.get('business_revoked') is False,
            'Continuation GPU owner not released')
    job=Path(data.get('job_path',''))
    require(not job.is_symlink() and job.is_file() and
            job.resolve().is_relative_to((BASE/'jobs').resolve()) and sha_file(job)==data.get('job_sha256'),
            'Continuation GPU job proof differs')
    body=read_json(job)
    require(body.get('continuation_identity')==config['identity'] and body.get('attempt_id')==attempt_id and
            body.get('kind')=='resume', 'Continuation GPU job identity differs')
    verify_saved_sidecars(config,result['result'])
    return data


def host_run(kind):
    from moe_am.history_prediction import configure
    from moe_am.cpu_incremental_cpu_guard import cpu_monitor_type
    from moe_am.c4_guarded_docker_v1 import run_cpu_container
    from moe_am.gamma_fullgpu_exit_guard_v3 import installed
    from moe_am.speculating_experts import usable
    with study.controller_lock():
        config = prepare()
        if kind == 'contracts' and (BASE / ('contracts_receipt_' + config['identity'] + '.json')).exists():
            return contract_receipt(config)
        if kind == 'resume':
            contract_receipt(config)
            if (RESULT / ('owner_receipt_' + config['identity'] + '.json')).exists():
                return resume_receipt(config)
        with study.guarded() as guard:
            cls = study.monitor_type(guard.GammaBudgetMonitor)
            if kind == 'contracts':
                cls = cpu_monitor_type(cls)
            with cls(output=study.ROOT, execution=study.EX, poll=1) as monitor:
                configure(monitor, study.ROOT, study.MODEL)
                attempt_id=uuid.uuid4().hex
                job = {'kind':kind, 'stage':'supplement', 'identity':config['legacy_identity'],
                       'lease_path':str(monitor.path), 'output_dir':str(study.ROOT),
                       'execution_dir':str(study.EX), 'protocol':study.protocol(),
                       'attempt_id':attempt_id,
                       'continuation_identity':config['identity'],
                       'continuation_source_sha256':config['source_sha256']}
                study.budget(65536)
                job_path = BASE / 'jobs' / (kind + '_' + uuid.uuid4().hex + '.json')
                atomic_json(job_path,job)
                argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
                if kind == 'contracts':
                    argv.append('CUDA_VISIBLE_DEVICES=')
                argv += ['python3','-m','coarse1000_resume_v2.runner','worker','--job',str(job_path)]
                if kind == 'contracts':
                    attempt = run_cpu_container(monitor, argv, label='coarse1000-resume-v2-contracts')
                else:
                    with installed(guard, study.EX/'gpu_exit_resume_v2.json',
                                   lambda:guard.guard.running_allowed(monitor.state)):
                        attempt = guard.run_gpu_container(monitor, argv, label='coarse1000-resume-v2')
        require(usable(attempt, kind == 'resume') and read_json(attempt/'complete.json').get('passed') is True,
                'Continuation owner did not complete with verified release')
        verify_snapshot(config)
        if kind == 'contracts':
            proof = BASE / ('contracts_proof_' + config['identity'] + '.json')
            receipt = BASE / ('contracts_receipt_' + config['identity'] + '.json')
        else:
            proof = RESULT / ('worker_complete_' + config['identity'] + '_' + attempt_id + '.json')
            receipt = RESULT / ('owner_receipt_' + config['identity'] + '.json')
        require(proof.is_file() and not proof.is_symlink() and read_json(proof).get('passed') is True,
                'Missing continuation worker proof')
        if kind == 'resume':
            verify_saved_sidecars(config,read_json(proof)['result'])
        data = {'passed':True, 'identity':config['identity'], 'attempt':str(attempt), 'attempt_id':attempt_id,
                'proof_sha256':sha_file(proof), 'terminal_sha256':sha_file(attempt/'terminal.json'),
                'release_sha256':sha_file(attempt/'release.json'),
                'complete_sha256':sha_file(attempt/'complete.json'), 'job_path':str(job_path),
                'job_sha256':sha_file(job_path), 'at':now()}
        study.budget(65536)
        require(not receipt.exists() and not receipt.is_symlink(), 'Receipt exists; preserve prior result')
        atomic_json(receipt, data)
        # Publish alone is not acceptance: independently reread the proof,
        # owner release and (for GPU) every retained per-request sidecar.
        return contract_receipt(config) if kind == 'contracts' else resume_receipt(config)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('contracts','resume','worker'))
    parser.add_argument('--job')
    args=parser.parse_args()
    if args.command == 'worker':
        require(args.job is not None, 'Worker job required')
        config=read_json(BASE/'config.json');job=read_json(args.job)
        if job.get('kind')=='contracts':worker_contracts(job,config)
        elif job.get('kind')=='resume':worker_resume(job,config)
        else:raise RuntimeError('Unknown continuation worker')
    else:
        require(args.job is None, 'Host does not accept worker job')
        print(host_run(args.command), flush=True)


if __name__ == '__main__':
    main()
