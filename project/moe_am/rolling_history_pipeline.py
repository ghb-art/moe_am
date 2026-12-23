"""Guarded resumable capture of the three task-specific history banks."""
import fcntl
from pathlib import Path
import uuid

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file
from .history_prediction import configure
from .local_single_pipeline import MODEL,REVISION
from .rolling_budget import EXECUTION,ROOT,budget
from .rolling_capture import checked
from .rolling_exit import installed
from .rolling_prefetch import guard_namespace,status


def run():
    import json
    parity=read_json(ROOT/'equivalence'/'complete.json')
    if parity.get('passed') is not True or parity.get('events')!=80000 or parity.get('mismatches')!=0:
        raise ValueError('Frozen 80,000-event one-layer equivalence must pass')
    audit=read_json(ROOT/'input_audit.json'); source=ROOT/'requests.jsonl'
    if audit.get('passed') is not True or audit.get('input_sha256')!=sha_file(source):
        raise ValueError('Input audit changed')
    rows=[json.loads(line) for line in source.read_text().splitlines() if line]
    names=('rolling_capture.py','rolling_history_worker.py','rolling_history_entry.py',
           'rolling_budget.py','rolling_exit.py','history_capture_v2.py',
           'deepseek_13gb_assembly_v2.py','persistent_expert_slots.py',
           'deepseek_segmented_cache_adapter.py','local_prefetch_13g_pinned.py')
    base=Path(__file__).parent
    common={'parity_sha256':sha_file(ROOT/'equivalence'/'complete.json'),
            'input_sha256':sha_file(source),'revision':REVISION,
            'sources':{x:sha_file(base/x) for x in names},'seed':17,'max_new_tokens':65}
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with guard_namespace() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            for dataset in ('gsm8k','math','code'):
                history=sorted((r for r in rows if r['dataset']==dataset and r['role']=='history'),key=lambda r:r['id'])
                if len(history)!=100:raise ValueError('Incomplete task history inputs')
                for stage in ('history_smoke','history'):
                    selected=history[:2] if stage=='history_smoke' else history
                    identity=digest({**common,'dataset':dataset,'stage':stage,'ids':[r['id'] for r in selected]})
                    seal=ROOT/stage/dataset/'release_complete.json'
                    if seal.exists():
                        saved=read_json(seal)
                        if saved.get('identity')!=identity or saved.get('passed') is not True:
                            raise ValueError('Existing history release identity differs')
                        base_trace=ROOT/('history_smoke' if stage=='history_smoke' else 'history')
                        if any(checked(base_trace,row,identity) is None for row in selected):
                            raise ValueError('Verified history stage lost a request')
                        continue
                    while True:
                        nonce=uuid.uuid4().hex
                        hint=EXECUTION/'tmp'/('history_'+nonce+'.json')
                        job={'stage':stage,'dataset':dataset,'identity':identity,'revision':REVISION,
                             'lease_path':str(monitor.path),'model_path':str(MODEL),'output_dir':str(ROOT),
                             'attempt_nonce':nonce,'completion_hint':str(hint)}
                        job_path=EXECUTION/'tmp'/('history_job_'+nonce+'.json');atomic_json(job_path,job)
                        status('waiting_history_gpu',dataset=dataset,stage=stage,identity=identity)
                        try:
                            with installed(guard,EXECUTION/('history_exit_'+nonce+'.json'),
                                lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                                nonce=nonce,identity=identity,stage=stage):
                                attempt=guard.run_gpu_container(monitor,
                                    ['python3','-m','moe_am.rolling_history_entry','--job',str(job_path)],
                                    label='rolling-'+stage.replace('_','-')+'-'+dataset)
                            release=read_json(attempt/'release.json'); done=read_json(attempt/'complete.json')
                            report=read_json(ROOT/stage/dataset/'complete.json')
                            if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                                    or not done.get('passed') or not report.get('passed')
                                    or report.get('identity')!=identity or len(report.get('requests',[]))!=len(selected)):
                                raise RuntimeError('History results or GPU release not verified')
                            if any(checked(ROOT/('history_smoke' if stage=='history_smoke' else 'history'),
                                           row,identity) is None for row in selected):
                                raise ValueError('A committed history trace is missing')
                            atomic_json(seal,{'passed':True,'identity':identity,'attempt':str(attempt),
                                              'report_sha256':sha_file(ROOT/stage/dataset/'complete.json'),
                                              'count':len(selected),'completed_at':now()})
                            break
                        except BusinessBusy:
                            monitor.rearm()
                        except BaseException as error:
                            status('history_failed',dataset=dataset,stage=stage,identity=identity,error=repr(error))
                            raise
    status('history_complete',counts={'gsm8k':100,'math':100,'code':100},
           next_step='rolling live model integration and three-way evaluation pending')


if __name__=='__main__':run()
