"""Resume frozen history science with a shared-observation bootstrap."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .rolling_budget import ROOT
from . import gamma_async_guard,rolling_history_pipeline


def run():
    base=Path(__file__).parent
    audit=ROOT/'history_shared_observation.json'
    record={'passed':True,'scope':'memory samples read from the existing platform GPU lease; '
             'no separate worker NVML or per-process memory query',
            'files':{name:sha_file(base/name) for name in
                ('rolling_shared_observation.py','rolling_history_entry_shared.py',
                 'rolling_history_pipeline_shared.py')},'recorded_at':now()}
    if audit.exists():
        from .common import read_json
        old=read_json(audit)
        if old.get('files')!=record['files']:raise ValueError('Shared history observation source changed')
    else:atomic_json(audit,record)
    original=gamma_async_guard.run_gpu_container
    def invoke(monitor,argv,*,label):
        argv=list(argv)
        old='moe_am.rolling_history_entry';new='moe_am.rolling_history_entry_shared'
        if argv.count(old)!=1:raise ValueError('Expected exactly one frozen history entry')
        argv[argv.index(old)]=new
        return original(monitor,argv,label=label)
    gamma_async_guard.run_gpu_container=invoke
    try:return rolling_history_pipeline.run()
    finally:gamma_async_guard.run_gpu_container=original


if __name__=='__main__':run()
