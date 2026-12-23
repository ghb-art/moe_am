"""Safe current entry: completed pilot is read-only; fresh runs export compact traces."""
import argparse,gzip,json,shutil,sys
from pathlib import Path
from contextlib import contextmanager
from .common import atomic_json,read_json,sha_file,digest
from . import shared_stream_small as campaign


def bind(output):
    output=Path(output).resolve()
    if output.parent!=Path('/opt/moe/data/results'):
        raise ValueError('Use a new direct child of the experiment results directory')
    campaign.ROOT=output;campaign.EX=Path('/opt/moe/data/execution')/output.name


def driver_config():
    paths=[Path(__file__),Path(__file__).with_name('shared_stream_profile.py'),Path(__file__).with_name('shared_stream_analysis.py')]
    value=dict(sources={str(p):sha_file(p) for p in paths},output=str(campaign.ROOT),
        purpose='Compact profiler export only; scientific math,45 timing plan and128MiB budget unchanged')
    value['identity']=digest(value);p=campaign.ROOT/'driver_config.json'
    if p.exists():
        if read_json(p)!=value:raise ValueError('Current driver source changed')
    else:
        atomic_json(p,value)
        for source in paths:
            dest=campaign.EX/'driver_source'/value['identity']/source.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)


@contextmanager
def redirected():
    from . import gamma_async_guard as guard,c4_guarded_docker_v1 as docker
    gpu,cpu=guard.run_gpu_container,docker.run_cpu_container
    def argv_for(argv):
        analysis='moe_am.shared_stream_analysis' in argv
        result=['moe_am.shared_stream_run' if x in ('moe_am.shared_stream_small','moe_am.shared_stream_analysis') else x for x in argv]
        result+=['--output',str(campaign.ROOT)]
        if analysis:result+=['--analysis-worker']
        return result
    guard.run_gpu_container=lambda monitor,argv,**kw:gpu(monitor,argv_for(argv),**kw)
    docker.run_cpu_container=lambda monitor,argv,**kw:cpu(monitor,argv_for(argv),**kw)
    try:yield
    finally:guard.run_gpu_container,docker.run_cpu_container=gpu,cpu


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','status','prepare','measure','report','worker'))
    parser.add_argument('--output',default=str(campaign.ROOT));parser.add_argument('--worker',action='store_true')
    parser.add_argument('--analysis-worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    bind(args.output)
    if args.command=='status' or (args.command=='run' and (campaign.ROOT/'final_complete.json').exists()):
        p=campaign.ROOT/'final_complete.json'
        if not p.exists():p=campaign.ROOT/'progress.json'
        print(json.dumps(read_json(p) if p.exists() else dict(phase='not_started')));return
    driver_config()
    if args.analysis_worker:
        from .common import check_lease
        from .shared_stream_analysis import analyze
        check_lease(args.lease_path);analyze();return
    if args.worker:
        import torch
        from .shared_stream_profile import compact_trace
        original=torch.profiler.profile.export_chrome_trace
        def compact_export(prof,path):
            path=Path(path);packed=Path(str(path)+'.compact.gz')
            compact_trace(prof,packed)
            with gzip.open(packed,'rb') as src,path.open('wb') as dst:shutil.copyfileobj(src,dst)
            packed.unlink()
        torch.profiler.profile.export_chrome_trace=compact_export
        try:campaign.worker(args.command,args.lease_path)
        finally:torch.profiler.profile.export_chrome_trace=original
        return
    if len(list((campaign.ROOT/'timing').glob('*.json.gz')))==45:
        if not (campaign.ROOT/'diagnostic_complete.json').exists():
            raise RuntimeError('Formal45 retained; finish missing diagnostic continuation, never rerun timing')
    else:
        with redirected():
            for phase in ('prepare','measure','report'):campaign.launch(phase)
    from .shared_stream_analysis import main as finish
    old=sys.argv
    try:
        sys.argv=[__file__,'run']
        with redirected():finish()
    finally:sys.argv=old


if __name__=='__main__':main()
