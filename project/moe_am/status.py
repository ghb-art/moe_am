"""Read durable progress and the existing lease; no new business probes."""
import json
import os
from pathlib import Path
import subprocess
import time
from .common import read_json
from .spec import MODELS

def snapshot_status(root):
    root=Path(root)
    recorded=read_json(root/'status.json') if (root/'status.json').exists() else {}
    latest=Path('/opt/moe/data/execution/latest_lease.json')
    lease=read_json(latest) if latest.exists() else {}
    fresh=time.time()<=lease.get('expires_at',0)
    owner=None
    try:owner=int(Path(lease['lease_path']).stem.split('_',1)[0])
    except (KeyError,ValueError):pass
    owner_alive=bool(owner and Path(f'/proc/{owner}').exists())
    progress={}
    for dataset in ['c4','gsm8k','mbpp']:
        progress[dataset]={}
        for model in ['deepseek','qwen35']:
            base=root/dataset/model
            receipts=[read_json(p) for p in (base/'collect'/'requests').glob('*/complete.json')]
            receipts=[r for r in receipts if r.get('passed') is True]
            committed=lambda part:(base/part/'complete.json').is_file() and read_json(base/part/'complete.json').get('passed') is True
            progress[dataset][model]={
                'smoke_complete':committed('smoke'),
                'committed_requests':len(receipts),
                'effective_decode_forwards':sum(r['n_decode'] for r in receipts),
                'collection_complete':committed('collect'),
                'analysis_complete':committed('analysis')}
    activity=recorded.get('phase','not_started')
    if activity!='complete' and activity!='stopped_error':
        if not owner_alive or not fresh:activity='controller_stopped_or_lease_unknown'
        elif not lease.get('idle'):activity='waiting_business'
        elif lease.get('idle_seconds',0)<60:activity='waiting_continuous_idle_window'
    output={'recorded_stage':recorded,'actual_activity':activity,'controller_alive':owner_alive,
            'lease_fresh':fresh,'admission_policy':lease.get('admission_policy'),
            'gpu_service_blockers':lease.get('gpu_service_blockers',[]),'business':{k:lease.get(k) for k in
                ['idle','api_connections','business','vllm_running','vllm_waiting','error']},'progress':progress}
    p=subprocess.run(['docker','ps','--filter','label=moe-am-experiment=true','--format','{{.Names}}'],capture_output=True,text=True)
    output['running_experiment_containers']=p.stdout.splitlines() if p.returncode==0 else None
    q=Path(MODELS['qwen35']['path']);index=q/'model.safetensors.index.json'
    if index.exists():
        names=set(read_json(index)['weight_map'].values())
        output['qwen_weights']={'complete_shards':sum((q/n).is_file() for n in names),'required_shards':len(names),
            'downloaded_bytes_including_partial':sum(p.stat().st_size for n in names for p in [q/n,q/(n+'.incomplete')] if p.exists())}
    return output

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',default='/opt/moe/data/results/run_20261028_v1')
    args=parser.parse_args();print(json.dumps(snapshot_status(args.output_dir),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
