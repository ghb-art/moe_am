"""Read-only host observer of this campaign's own workers; no service control."""
import json,subprocess,time
from pathlib import Path
from .twoahead_resident import ROOT,EX


def run():
    known={};started=time.monotonic();count=0
    while time.monotonic()-started<7200:
        for folder in (EX/'guard/attempts').glob('two-resident-*'):
            if not any('-'+p+'_' in folder.name for p in ('smoke','timing','diagnose')):continue
            launch=folder/'launch.json'
            if folder not in known and launch.exists():
                argv=json.loads(launch.read_text())['argv'];name=argv[argv.index('--name')+1]
                out=subprocess.run(['docker','inspect','--format','{{.State.Pid}}',name],capture_output=True,text=True,timeout=2)
                if out.returncode==0 and out.stdout.strip().isdigit() and int(out.stdout)>0:known[folder]=int(out.stdout)
        for folder,pid in list(known.items()):
            proc=Path('/proc')/str(pid)
            try:
                row=dict(at_ns=time.perf_counter_ns(),attempt=folder.name,pid=pid)
                status=proc.joinpath('status').read_text()
                for line in status.splitlines():
                    if line.startswith(('VmRSS:','VmHWM:','VmLck:')):
                        k,v,*_=line.split();row[k[:-1]+'_bytes']=int(v)*1024
                cg=proc.joinpath('cgroup').read_text().split('0::',1)[1].strip();path=Path('/sys/fs/cgroup')/cg.lstrip('/')
                for name in ('memory.current','memory.peak','memory.events'):
                    row[name]=path.joinpath(name).read_text().strip()
                if count%5==0:
                    for line in proc.joinpath('smaps_rollup').read_text().splitlines():
                        if line.startswith(('Rss:','Pss:','Locked:')):
                            k,v,*_=line.split();row['smaps_'+k[:-1]+'_bytes']=int(v)*1024
                with (ROOT/'host_memory_samples.jsonl').open('a') as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
            except (FileNotFoundError,ProcessLookupError):known.pop(folder,None)
        active=subprocess.run(['systemctl','list-units','moe-twoahead-resident-gpu-*','--state=running','--no-legend'],capture_output=True,text=True,timeout=2).stdout.strip()
        if not active and not known:return
        count+=1;time.sleep(3)


if __name__=='__main__':run()
