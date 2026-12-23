"""Queue the input-only recall merge on the existing CPU business guard.

This controller does not publish a reviewed dataset or launch GPU work.
The fixed-input merge may be rerun after interruption, and atomic outputs are
accepted only when they reproduce the same data and have an actual CPU owner.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import EXECUTION, ROOT, budget

CONTROL=EXECUTION/'chat_merge_control_v3'
INPUTS=ROOT/'inputs'
OLD=INPUTS/'chat_recall'
EXTENDED=INPUTS/'chat_recall_extended'
MODULES=('paper1600_merge_control_v3.py','test_paper1600_merge_control_v3.py','paper1600_dataset_verify.py','test_paper1600_dataset_verify.py',
         'paper_wildchat_recall.py','paper_wildchat_recall_control.py','paper_wildchat_data.py',
         'paper_wildchat_supervisor.py','gamma_gc_budget_guard_v1.py','guard.py',
         'wildchat_data.py','coarse_sources.py','wildchat_spec.py','history_data.py','prompts.py','spec.py',
         'wildchat_400_inputs.py','wildchat_oneahead_data.py','common.py')


def need(condition, message):
    if not condition: raise ValueError(message)


def sources():
    from .paper_wildchat_recall_control import source_check
    source_check()  # includes the already frozen recall implementation
    files=[Path('/opt/moe/project/moe_am')/name for name in MODULES]
    need(all(not p.is_symlink() and p.is_file() for p in files),'Merge dependency is missing or unsafe')
    return {str(p):sha_file(p) for p in files}


def scan_ready(directory):
    """Check published scan identity without making any category decision."""
    donepath=directory/'complete.json'
    if not donepath.is_file():return False
    need(not donepath.is_symlink(),'Unsafe scan receipt')
    done=read_json(donepath)
    for name in ('config.json','checkpoint.json','new_records.jsonl','candidates.jsonl'):
        p=directory/name;need(not p.is_symlink() and p.is_file(),'Scan output missing: '+str(p))
    config=read_json(directory/'config.json');state=read_json(directory/'checkpoint.json')
    need(done.get('target_reached') is True and done.get('semantic_review_complete') is False
         and done.get('ready_for_gpu') is False and config.get('revision')=='264a684493dd7740541fa23a5310580a86b6f609'
         and config.get('seed')==17 and done.get('config_sha256')==state.get('config_sha256')==sha_file(directory/'config.json')
         and done.get('candidates_sha256')==sha_file(directory/'candidates.jsonl')
         and state.get('raw_bytes')==(directory/'new_records.jsonl').stat().st_size,
         'Scan output identity or review boundary differs')
    return True


def _state(phase, **kw):
    budget(1<<14);value={'phase':phase,'at':now(),**kw}
    atomic_json(CONTROL/'status.json',value)
    print(json.dumps(value,ensure_ascii=False,sort_keys=True),flush=True)


def _audit(attempt, inventory):
    attempt=Path(attempt)
    need(not attempt.is_symlink() and attempt.is_dir()
         and attempt.resolve().is_relative_to((EXECUTION/'attempts').resolve()),'Invalid CPU attempt path')
    for n in ('launch.json','terminal.json','complete.json','worker.log'):
        need((attempt/n).is_file() and not (attempt/n).is_symlink(),'Incomplete actual CPU owner: '+n)
    launch,terminal,done=(read_json(attempt/n) for n in ('launch.json','terminal.json','complete.json'))
    need(launch.get('gpu') is False and done.get('GPU') is False and done.get('passed') is True
         and done.get('business_revoked') is False and terminal.get('ExitCode')==0
         and terminal.get('Running') is False and terminal.get('Pid')==0 and terminal.get('OOMKilled') is False,
         'CPU worker did not exit normally')
    need(sources()==inventory,'Merge code changed while worker ran')
    order=INPUTS/'chat_recall_extended_review_order.jsonl';merged=INPUTS/'chat_recall_extended_merge.json'
    need(not order.is_symlink() and order.is_file() and not merged.is_symlink() and merged.is_file(),
         'Merge output is incomplete')
    outcome=read_json(merged)
    need(outcome.get('semantic_review_complete') is False and outcome.get('extra_order_sha256')==sha_file(order),
         'Output is not a source-bound, input-only review queue')
    hashes=outcome.get('inputs_sha256');need(isinstance(hashes,dict) and hashes,'Missing merge source hashes')
    for path,want in hashes.items():
        p=Path(path);need(p.resolve().is_relative_to(INPUTS.resolve()) and not p.is_symlink()
                        and p.is_file() and sha_file(p)==want,'Merge source changed: '+path)
    return {'schema':'paper1600-recall-merge-owner-v1','passed':True,'attempt':str(attempt),
        'attempt_sha256':{n:sha_file(attempt/n) for n in ('launch.json','terminal.json','complete.json','worker.log')},
        'source_sha256':inventory,'merge_receipt_sha256':sha_file(merged),'order_sha256':sha_file(order),
        'review_complete':False,'ready_for_gpu':False,'candidates':outcome['extended_components_after']}


def worker(lease, source_file):
    """Perform the real closure after the platform has admitted this CPU job."""
    check_lease(lease);inventory=read_json(source_file)
    need(sources()==inventory and scan_ready(OLD) and scan_ready(EXTENDED),'Frozen source/scan unavailable')
    from .paper1600_dataset_verify import prepare_extended_review
    outcome=prepare_extended_review()
    check_lease(lease);need(sources()==inventory,'Merge code changed while processing')
    need(outcome.get('semantic_review_complete') is False,'Unreviewed candidates cannot be approved')
    print(json.dumps({'phase':'queue_created','candidates':outcome['extended_components_after'],
                      'review_complete':False,'ready_for_gpu':False},ensure_ascii=False),flush=True)


def verify_owner():
    """Verify the actual completed CPU merge and its frozen inputs."""
    target=CONTROL/'accepted.json'
    need(not target.is_symlink() and target.is_file(),'Completed merge owner missing')
    owner=read_json(target)
    need(_audit(owner['attempt'],sources())==owner,'Merge owner or inputs changed')
    return owner


def run(*,wait=True,poll=30):
    need(type(poll) is int and 1<=poll<=300,'Invalid wait interval')
    CONTROL.mkdir(parents=True,exist_ok=True)
    with (CONTROL/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inventory=sources();frozen=CONTROL/'sources.json'
        if frozen.exists():need(not frozen.is_symlink() and read_json(frozen)==inventory,'Frozen merge source changed')
        else:budget(1<<16);atomic_json(frozen,inventory)
        _state('waiting_for_extended_scan',ready_for_gpu=False)
        while not scan_ready(EXTENDED):
            need(sources()==inventory,'Merge code changed while waiting')
            s=EXECUTION/'chat_recall_extended_control'/'status.json'
            if s.is_file():need(read_json(s).get('phase')!='failed','Extended scan failed; inspect its owner status')
            if not wait:return {'phase':'waiting_for_extended_scan','ready_for_gpu':False}
            time.sleep(poll)
        need(scan_ready(OLD),'Original supplemental scan incomplete')
        target=CONTROL/'accepted.json'
        if target.exists():
            need(not target.is_symlink(),'Unsafe prior merge owner')
            existing=verify_owner()
            _state('complete_awaiting_review',attempt=existing['attempt'],candidates=existing['candidates'],
                   order_sha256=existing['order_sha256'],ready_for_gpu=False)
            return existing
        _state('waiting_for_cpu_admission',ready_for_gpu=False)
        from .guard import Monitor, retry_container
        with Monitor(EXECUTION) as monitor:
            attempt=retry_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m','moe_am.paper1600_merge_control_v3',
                'worker','--lease',str(monitor.path),'--sources',str(frozen)],gpu=False,label='paper1600-chat-merge')
        receipt=_audit(attempt,inventory)
        need(not target.exists() and not target.is_symlink(),'Concurrent merge owner appeared')
        budget(1<<20);atomic_json(target,receipt)
        _state('complete_awaiting_review',attempt=str(attempt),candidates=receipt['candidates'],
               order_sha256=receipt['order_sha256'],ready_for_gpu=False)
        return receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','status','worker'))
    parser.add_argument('--no-wait',action='store_true');parser.add_argument('--lease');parser.add_argument('--sources')
    args=parser.parse_args()
    if args.command=='worker':
        need(args.lease and args.sources,'An actual CPU lease and frozen source inventory are required')
        worker(args.lease,args.sources)
    elif args.command=='run':run(wait=not args.no_wait)
    else:
        path=CONTROL/'status.json';print(json.dumps(read_json(path) if path.is_file() else {'phase':'not_started'},ensure_ascii=False))


if __name__=='__main__':main()
