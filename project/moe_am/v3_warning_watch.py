"""One-child warning watcher for the frozen layer-distance v3 controller.

No scientific module, platform service, or GPU is modified. The controller's
own guard remains responsible for releasing its experiment container. A
warning scan is best effort: polling cannot establish a hard response bound,
and Python warning de-duplication means a log count is not an event count.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid

EXECUTION = Path('/opt/moe/data/execution/deepseek_layer_distance_timing_v3')
ATTEMPTS = EXECUTION / 'guard' / 'attempts'
CONFIG = EXECUTION / 'config.json'
RECEIPTS = EXECUTION / 'warning_watcher'
PREFIX = 'distance-timing-v3-once_'
TOKENS = (b'runtimewarning', b'floatingpointerror', b'invalid value encountered', b'overflow encountered')
CHUNK = 65536


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as out:
            json.dump(value,out,ensure_ascii=False,sort_keys=True,indent=2);out.write('\n')
            out.flush();os.fsync(out.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


class WarningLogScanner:
    """Track exact new production-log bytes; reject loss or substitution."""
    def __init__(self, attempts_dir, prefix=PREFIX):
        self.directory=Path(attempts_dir);self.prefix=prefix
        if not isinstance(prefix,str) or not prefix or '/' in prefix:
            raise ValueError('Invalid attempt prefix')
        self.files={};self.started=False;self.directory_seen=False

    def _discover(self):
        try:
            if self.directory.is_symlink():raise RuntimeError('Attempt directory is symbolic')
            with os.scandir(self.directory) as entries:
                self.directory_seen=True;attempts=list(entries)
        except FileNotFoundError:
            if self.directory_seen:raise RuntimeError('Observed attempt directory disappeared')
            return {}
        result={}
        for entry in attempts:
            if not entry.name.startswith(self.prefix):continue
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                raise RuntimeError('Attempt path is not a regular directory')
            path=Path(entry.path)/'worker.log'
            try:
                info=path.lstat()
            except FileNotFoundError:
                # A just-created attempt can precede the opening of worker.log.
                continue
            if not stat.S_ISREG(info.st_mode):raise RuntimeError('Worker log is not a regular file')
            result[str(path)]=(info.st_dev,info.st_ino,info.st_size)
        return result

    @staticmethod
    def _open(path, identity):
        fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
        try:
            info=os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or (info.st_dev,info.st_ino)!=identity:
                raise RuntimeError('Worker log identity changed')
            return fd,info.st_size
        except BaseException:
            os.close(fd);raise

    def initialize(self):
        if self.started:raise RuntimeError('Scanner cannot be reinitialized')
        for path,(dev,ino,size) in self._discover().items():
            fd,actual=self._open(path,(dev,ino));os.close(fd)
            if actual<size:raise RuntimeError('Worker log shrank during startup snapshot')
            self.files[path]={'identity':(dev,ino),'initial':actual,'offset':actual,'tail':b''}
        self.started=True

    def _read(self,path,state,*,start,stop,tail):
        fd,size=self._open(path,state['identity'])
        try:
            if size<stop or start>stop:raise RuntimeError('Worker log shrank or offset became invalid')
            offset=start;events=[];lookback=max(len(t) for t in TOKENS)-1
            while offset<stop:
                chunk=os.pread(fd,min(CHUNK,stop-offset),offset)
                if not chunk:raise RuntimeError('Worker log ended during read')
                buf=tail+chunk;lower=buf.lower();base=offset-len(tail)
                for token in TOKENS:
                    at=lower.find(token)
                    if at>=0 and base+at+len(token)>start:
                        events.append({'path':path,'byte_offset':base+at,'matched':token.decode('ascii'),
                            'excerpt':buf[max(0,at-120):min(len(buf),at+240)].decode('utf-8','replace')})
                tail=buf[-lookback:];offset+=len(chunk)
            return events,tail
        finally:os.close(fd)

    def scan(self):
        if not self.started:raise RuntimeError('Scanner must be initialized before child starts')
        found=self._discover()
        missing=set(self.files)-set(found)
        if missing:raise RuntimeError('Previously observed worker log disappeared')
        events=[]
        for path,(dev,ino,size) in sorted(found.items()):
            state=self.files.get(path)
            if state is None:
                state={'identity':(dev,ino),'initial':0,'offset':0,'tail':b''};self.files[path]=state
            if state['identity']!=(dev,ino) or size<state['offset']:
                raise RuntimeError('Worker log was replaced or truncated')
            new,tail=self._read(path,state,start=state['offset'],stop=size,tail=state['tail'])
            events.extend(new);state['offset']=size;state['tail']=tail
        return events

    def final_scan(self):
        """Rescan all bytes introduced since initialize; also detect new files."""
        events=self.scan();found=self._discover()
        if set(found)!=set(self.files):raise RuntimeError('Worker logs changed during final scan')
        for path,state in sorted(self.files.items()):
            dev,ino,size=found[path]
            if state['identity']!=(dev,ino) or size<state['offset']:
                raise RuntimeError('Worker log changed during final scan')
            reread,_=self._read(path,state,start=state['initial'],stop=size,tail=b'')
            events.extend(reread)
            state['offset']=size
        return events

    def inventory(self):
        return [{'path':p,'device':s['identity'][0],'inode':s['identity'][1],
                 'initial_offset':s['initial'],'final_offset':s['offset']}
                for p,s in sorted(self.files.items())]


def watch_process(child, scanner, receipt_path, *, poll_interval=.5, sleep=time.sleep, signal_state=None):
    """Monitor one already-started controller; never signal other processes."""
    if not scanner.started or not isinstance(poll_interval,(int,float)) or not 0<poll_interval<=.5:
        raise ValueError('Initialized scanner and bounded poll interval required')
    state=signal_state if signal_state is not None else {'signal':None}
    started=_utc();alert=None;fault=None;term_sent=False;term_error=None;child_status=None
    def terminate_one():
        nonlocal term_sent,term_error
        if term_sent:return
        term_sent=True
        try:
            if child.poll() is None:child.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass
        except BaseException as error:
            term_error=repr(error)
    try:
        while True:
            try:
                found=scanner.scan()
                if found and alert is None:alert=found[0];alert['observed_at']=_utc()
            except BaseException as error:
                fault='log_scan_failed: '+repr(error)
            if alert is not None or fault is not None or state.get('signal') is not None:
                terminate_one()
            child_status=child.poll()
            if child_status is not None:break
            sleep(poll_interval)
        try:
            final=scanner.final_scan()
            if final and alert is None:alert=final[0];alert['observed_at']=_utc()
        except BaseException as error:
            fault=(fault+'; ' if fault else '')+'final_log_scan_failed: '+repr(error)
    except BaseException as error:
        fault=(fault+'; ' if fault else '')+'watcher_failed: '+repr(error)
        terminate_one()
        # Do not return while the guarded controller is still draining its own
        # container. No other process is signalled, including on repeated TERM.
        while child.poll() is None:
            try:sleep(poll_interval)
            except BaseException:continue
        child_status=child.poll()
    passed=child_status==0 and alert is None and fault is None and term_error is None and state.get('signal') is None
    receipt={'passed':passed,'started_at':started,'finished_at':_utc(),
        'child_pid':getattr(child,'pid',None),'child_exit_code':child_status,
        'term_sent_to_child':term_sent,'term_error':term_error,'wrapper_signal':state.get('signal'),
        'first_alert':alert,'failure':fault,'scan_interval_seconds':poll_interval,
        'logs':scanner.inventory(),'scope':'only bytes after prelaunch snapshot; Python warnings may be deduplicated',
        'release_scope':'waited for controller process to exit; container/GPU release is not independently verified',
        'timing_scope':'polling and Docker log forwarding have no hard response-time guarantee'}
    _atomic_json(receipt_path,receipt)
    return receipt


def _verify_config(path):
    path=Path(path)
    if path.is_symlink() or path.resolve()!=CONFIG.resolve() or not path.is_file():
        raise ValueError('Expected the dedicated v3 frozen config')
    value=json.loads(path.read_text())
    if (value.get('worker_module')!='moe_am.deepseek_layer_distance_timing_v3'
            or value.get('output_dir')!='/opt/moe/data/results/deepseek_layer_distance_timing_v3'
            or value.get('execution_dir')!=str(EXECUTION)
            or value.get('stages')!=[{'name':'layer_distance_timing_smoke','gpu':True},
                                    {'name':'layer_distance_timing','gpu':True}]
            or value.get('worker_options')!={'policies':['lru_first1','segmented192_first1','distance_first1'],'rounds':3}):
        raise ValueError('V3 controller config differs')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run',));parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args(argv)
    _verify_config(args.config)
    RECEIPTS.mkdir(parents=True,exist_ok=True)
    requested={'signal':None}
    def on_signal(signum,_frame):
        if requested['signal'] is None:requested['signal']=int(signum)
    old_handlers={sig:signal.signal(sig,on_signal) for sig in (signal.SIGTERM,signal.SIGINT)}
    receipt_path=RECEIPTS/(time.strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex+'.json')
    try:
        with (RECEIPTS/'watcher.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            scanner=WarningLogScanner(ATTEMPTS);scanner.initialize()
            if requested['signal'] is not None:raise RuntimeError('Wrapper interrupted before launch')
            command=[sys.executable,'-m','moe_am.deepseek_layer_distance_timing_v3_controller',
                     'run','--config',str(args.config)]
            if args.resume:command.append('--resume')
            child=subprocess.Popen(command)
            try:
                receipt=watch_process(child,scanner,receipt_path,signal_state=requested)
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
                    while child.poll() is None:
                        time.sleep(.5)
            print(json.dumps({'receipt':str(receipt_path),'passed':receipt['passed']},ensure_ascii=False),flush=True)
            return 0 if receipt['passed'] else 1
    finally:
        for sig,handler in old_handlers.items():signal.signal(sig,handler)

if __name__=='__main__':raise SystemExit(main())
