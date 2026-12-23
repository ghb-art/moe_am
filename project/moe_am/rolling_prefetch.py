"""Guarded entry point for the 3000-request rolling-prefetch study."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import uuid

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from .rolling_budget import ROOT, EXECUTION, RUN_LIMIT, TEMP_LIMIT, budget


def status(phase=None, **fields):
    path=ROOT/'status.json'
    if phase is not None:
        atomic_json(path,{'phase':phase,'at':now(),**fields})
    result=read_json(path) if path.exists() else {'phase':'not_started'}
    history=ROOT/'history'/'metadata'
    result['history_committed']={domain:len(list(history.glob(domain+'_*.json')))
                                 for domain in ('gsm8k','math','code')}
    result['evaluation_request_receipts']={stage:{domain:len(list(
        (ROOT/'evaluation'/stage/domain).glob('*/complete.json'))) for domain in ('gsm8k','math','code')}
        for stage in ('smoke','audit','count','timing')}
    result['sampling_complete']=(ROOT/'sampling_audit.json').is_file()
    attempts=sorted((EXECUTION/'guard'/'attempts').glob('rolling-*'),
                    key=lambda p:p.stat().st_mtime,reverse=True)
    if attempts:
        attempt=attempts[0];release=attempt/'release.json';launch=attempt/'launch.json'
        if release.exists():
            saved=read_json(release)
            result['latest_attempt']={'name':attempt.name,'state':'released' if saved.get('released') else 'release_unknown'}
        elif launch.exists():
            name=read_json(launch).get('name')
            try:
                probe=subprocess.run(['docker','inspect','--format','{{.State.Running}}',name],
                                     capture_output=True,text=True,timeout=2)
                state='running' if probe.returncode==0 and probe.stdout.strip()=='true' else 'starting_or_unknown'
            except (OSError,subprocess.TimeoutExpired):state='unknown'
            result['latest_attempt']={'name':attempt.name,'state':state}
            if state=='running' and result.get('phase','').startswith('waiting_'):
                result['controller_phase']=result['phase']
                result['phase']='worker_running'
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


@contextmanager
def guard_namespace():
    """Apply this run's authorized 32 GiB budget inside this controller only."""
    from . import gamma_async_guard as guard, local_single_pipeline as single
    from .gamma_gc_budget_guard_v1 import tree_bytes
    previous=(guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard.run_budget,guard.budget,
              guard._tree_bytes,single.budget)
    guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT=ROOT,EXECUTION,RUN_LIMIT
    guard._tree_bytes=tree_bytes
    guard.budget=single.budget=budget
    def run_budget(*,output=ROOT,execution=EXECUTION,additional=0,check_shared=True):
        if Path(output)!=ROOT or Path(execution)!=EXECUTION:
            raise ValueError('Unexpected rolling budget scope')
        if check_shared: return budget(additional,execution=execution)
        temp=tree_bytes(EXECUTION/'tmp')
        used=tree_bytes(ROOT)+tree_bytes(EXECUTION)-temp
        if used+additional>RUN_LIMIT or temp>TEMP_LIMIT:
            raise RuntimeError('Rolling output or temporary limit reached')
        return {'run_bytes':used,'temporary_bytes':temp}
    guard.run_budget=run_budget
    try:
        yield guard
    finally:
        (guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard.run_budget,guard.budget,
         guard._tree_bytes,single.budget)=previous


def prepare():
    from .c4_guarded_docker_v1 import run_cpu_container
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    ROOT.mkdir(parents=True,exist_ok=True); EXECUTION.mkdir(parents=True,exist_ok=True)
    with guard_namespace() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            status('waiting_prepare',lease_path=str(monitor.path))
            try:
                attempt=run_cpu_container(monitor,
                    ['python3','-m','moe_am.rolling_data','--lease',str(monitor.path)],
                    label='rolling-prefetch-prepare')
                release=read_json(attempt/'release.json'); outcome=read_json(attempt/'complete.json')
                if release.get('released') is not True or outcome.get('passed') is not True:
                    raise RuntimeError('Data-preparation container did not finish and release')
                audit=read_json(ROOT/'sampling_audit.json')
                if audit.get('passed') is not True or audit.get('requests_sha256')!=sha_file(ROOT/'requests.jsonl'):
                    raise RuntimeError('Prepared input receipt or SHA differs')
                atomic_json(ROOT/'prepare.complete.json',{'passed':True,'identity':audit['identity'],
                    'audit_sha256':sha_file(ROOT/'sampling_audit.json'),
                    'requests_sha256':sha_file(ROOT/'requests.jsonl'),'attempt':str(attempt),'at':now()})
                status('prepare_complete',identity=audit['identity'],counts=audit['counts']);return
            except BusinessBusy:
                monitor.rearm()
            except BaseException as exc:
                status('prepare_failed',error=repr(exc));raise


def smoke():
    """First replay the frozen 50-request one-layer reference under the guard."""
    from .history_prediction import configure
    from .local_single_pipeline import MODEL, REVISION
    from .rolling_exit import installed
    audit=read_json(ROOT/'input_audit.json')
    if audit.get('passed') is not True or audit.get('input_sha256')!=sha_file(ROOT/'requests.jsonl'):
        raise ValueError('Independent input audit must pass first')
    prior=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1/accuracy/full_devices/complete.json')
    sources=('rolling_graph.py','rolling_equivalence.py','rolling_state.py','rolling_slots.py',
             'rolling_arbiter.py','rolling_exit.py','rolling_capture.py','rolling_history_worker.py',
             'local_single_graph.py','local_single_graph_kernels.py','local_single_fused.py',
             'local_single_fused_stage.py','local_single_final_adapter.py')
    root=Path(__file__).parent
    binding={'requests_sha256':sha_file(ROOT/'requests.jsonl'),
             'input_audit_sha256':sha_file(ROOT/'input_audit.json'),
             'previous_gamma_sha256':sha_file(prior),'model_revision':REVISION,
             'sources':{name:sha_file(root/name) for name in sources}}
    identity=digest(binding); marker=ROOT/'equivalence'/'complete.json'
    if marker.exists():
        value=read_json(marker)
        if value.get('identity')!=identity or value.get('passed') is not True or value.get('events')!=80000:
            raise ValueError('Prior rolling replay identity or event coverage differs')
        status('equivalence_complete',events=80000,identity=identity,
               next_step='history collection and rolling live integration remain pending')
        return value
    tests=['tests.test_rolling_data','tests.test_rolling_exit','tests.test_rolling_state',
           'tests.test_rolling_slots','tests.test_rolling_arbiter','tests.test_rolling_capture']
    result=subprocess.run([sys.executable,'-m','unittest',*tests,'-q'],capture_output=True,text=True,timeout=120)
    atomic_json(ROOT/'equivalence'/'cpu_contracts.json',{'passed':result.returncode==0,
        'stdout':result.stdout,'stderr':result.stderr,'binding':binding,'identity':identity,'at':now()})
    if result.returncode:raise RuntimeError('Rolling CPU contract tests failed')
    with guard_namespace() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            nonce=uuid.uuid4().hex
            hint=EXECUTION/'tmp'/('equivalence_'+nonce+'.json')
            job={'stage':'equivalence','revision':REVISION,'model_path':str(MODEL),
                 'output_dir':str(ROOT),'lease_path':str(monitor.path),'identity':identity,
                 'attempt_nonce':nonce,'completion_hint':str(hint)}
            job_path=EXECUTION/'tmp'/('equivalence_job_'+nonce+'.json');atomic_json(job_path,job)
            status('waiting_equivalence_gpu',identity=identity,lease_path=str(monitor.path))
            try:
                with installed(guard,EXECUTION/('exit_'+nonce+'.json'),
                               lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                               nonce=nonce,identity=identity,stage='equivalence'):
                    attempt=guard.run_gpu_container(monitor,
                        ['python3','-m','moe_am.rolling_equivalence','--job',str(job_path)],
                        label='rolling-equivalence')
                release=read_json(attempt/'release.json');done=read_json(attempt/'complete.json')
                if not release.get('released') or not release.get('gpu_release',{}).get('verified') or not done.get('passed'):
                    raise RuntimeError('Replay worker or GPU release not verified')
                value=read_json(marker)
                if value.get('identity')!=identity or value.get('events')!=80000 or not value.get('passed'):
                    raise ValueError('Replay completion receipt differs')
                status('equivalence_complete',events=80000,identity=identity,attempt=str(attempt),
                       next_step='history collection and rolling live integration remain pending')
                return value
            except BusinessBusy:
                monitor.rearm()
            except BaseException as error:
                status('equivalence_failed',identity=identity,error=repr(error));raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('prepare','smoke','run','report','status'))
    args=parser.parse_args()
    if args.command=='status': return status()
    if args.command=='run':
        # Preparation/parity share the same lock; the later controllers take
        # their own locks so no duplicate GPU campaign can be started.
        EXECUTION.mkdir(parents=True,exist_ok=True)
        with (EXECUTION/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (ROOT/'prepare.complete.json').exists():prepare()
            if not (ROOT/'input_audit.json').exists():
                from .rolling_input_audit import audit
                audit()
            smoke()
        from .rolling_history_pipeline import run as history
        from .rolling_eval_pipeline import run as evaluation
        history();return evaluation()
    if args.command=='report':
        from .rolling_report import run as report
        return report()
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=='prepare': return prepare()
        if args.command=='smoke': return smoke()
        raise RuntimeError('Unknown rolling command')


if __name__=='__main__': main()
