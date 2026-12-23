"""Honor the user boundary: publish the current result, then do no more runs."""
import json
from pathlib import Path
import subprocess
import time

from .common import atomic_json,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_cpu_stream_v1')
UNIT='moe-cpu-stream-live-20261104-v1.service'


def main():
    instruction=read_json(ROOT/'stop_after_current_result.json')
    if instruction.get('controller')!=UNIT or instruction.get('new_gpu_variants_allowed') is not False:
        raise ValueError('Current user stop instruction required')
    # Observe the actual systemd handle, rather than inferring liveness from a
    # lock/status/receipt. This program never starts any GPU worker.
    while True:
        result=subprocess.run(['systemctl','show',UNIT,'-p','ActiveState','-p','SubState','-p','MainPID'],
            capture_output=True,text=True,timeout=3)
        state=dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
        if state.get('ActiveState') not in ('active','activating','deactivating','reloading'):
            break
        time.sleep(5)
    error=None
    try:
        from .cpu_comparison_finalize import run
        run('stream')
    except BaseException as failure:
        error=repr(failure)
    # Never stop or modify platform containers. Existing experiment guards own
    # GPU release; retain their exact evidence and report uncertainty as such.
    query=subprocess.run(['docker','ps','--filter','label=moe-am-experiment=true',
        '--format','{{.ID}} {{.Names}}'],capture_output=True,text=True,timeout=3)
    containers=query.stdout.strip().splitlines() if query.returncode==0 else None
    seals=list((ROOT/'cache/timing').glob('*/*/release_complete.json'))
    released=len(seals)==6 and all(read_json(p).get('passed') is True for p in seals)
    report=ROOT/'report/cache.json'
    record={'at':now(),'stopped_after_current_result':True,'automatic_resume':False,
        'new_gpu_variants_started':False,'controller_terminal_state':state,
        'formal_trials':len(list((ROOT/'cache/timing').glob('*/*/*/complete.json'))),
        'accepted_group_release_seals':len(seals),'all_six_groups_released':released,
        'remaining_labelled_experiment_containers':containers,'report_error':error,
        'report_sha256':sha_file(report) if report.exists() else None,
        'native_d2h_gpu_unmeasured':True}
    atomic_json(ROOT/'stopped_after_result.json',record)
    atomic_json(ROOT/'status.json',{'phase':'stopped_after_user_requested_result',**record})
    print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
