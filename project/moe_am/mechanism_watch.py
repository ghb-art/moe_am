"""Wait for the active accuracy controller, then continue only on success."""
import fcntl
import subprocess
import time

from .common import now,read_json,atomic_json
from .mechanism_comparison import EXECUTION,ROOT,benchmark,report

UNIT='moe-mechanism-accuracy-20261102-v3.service'


def main():
    with (EXECUTION/'watcher.lock').open('a') as watcher:
        fcntl.flock(watcher,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            p=subprocess.run(['systemctl','show',UNIT,'-p','ActiveState','-p','Result'],
                capture_output=True,text=True,timeout=10,check=True)
            values=dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line)
            state=values.get('ActiveState');result=values.get('Result')
            if state not in ('active','activating','deactivating','inactive','failed'):
                raise RuntimeError('Accuracy controller state unknown')
            if state in ('inactive','failed'):
                if state!='inactive' or result!='success' or not (ROOT/'accuracy/complete.json').exists():
                    atomic_json(EXECUTION/'watcher_stopped.json',{'time':now(),'reason':'accuracy did not complete successfully',
                        'service_state':state,'service_result':result})
                    raise RuntimeError('Accuracy did not complete; benchmark not started')
                data=read_json(ROOT/'accuracy/complete.json')
                if not data.get('passed') or data.get('requests')!=50:raise ValueError('Accuracy receipt incomplete')
                break
            time.sleep(20)
        with (EXECUTION/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            benchmark();report()
        atomic_json(EXECUTION/'watcher_complete.json',{'time':now(),'report':str(ROOT/'report/complete.json')})


if __name__=='__main__':main()
