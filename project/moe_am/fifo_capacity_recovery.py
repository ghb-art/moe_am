"""Prefix JSON representation fix; frozen numerical sources stay unchanged.

JSON encodes Random.getstate() tuples as lists. Normalize that representation
only for the new capacity-prefix writer. All real value changes still fail.
"""
from contextlib import contextmanager
from pathlib import Path
import json
import sys


def prefix_value(path,value,root):
    path,root=Path(path).resolve(),Path(root).resolve()
    if path.is_relative_to(root/'prefixes'):
        return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
    return value


@contextmanager
def installed():
    from . import fifo_capacity as entry,fifo_capacity_replay as replay,c4_guarded_docker_v1 as runner
    original_seal,original_run=replay._seal,runner.run_cpu_container
    def seal(path,value):
        return original_seal(path,prefix_value(path,value,entry.ROOT))
    def run(monitor,argv,**kwargs):
        argv=list(argv)
        if 'moe_am.fifo_capacity' not in argv:raise ValueError('Unexpected recovery command')
        argv[argv.index('moe_am.fifo_capacity')]='moe_am.fifo_capacity_recovery'
        return original_run(monitor,argv,**kwargs)
    replay._seal,runner.run_cpu_container=seal,run
    try:yield
    finally:replay._seal,runner.run_cpu_container=original_seal,original_run


def main():
    from . import fifo_capacity as entry
    from .common import atomic_json,read_json,sha_file
    operation=entry.EXECUTION/'prefix_serialization_recovery'
    source=Path(__file__);revision=sha_file(source)
    snapshot=operation/'source'/revision/source.name
    snapshot.parent.mkdir(parents=True,exist_ok=True)
    if not snapshot.exists():snapshot.write_bytes(source.read_bytes())
    assert sha_file(snapshot)==revision
    atomic_json(operation/'binding.json',dict(source=str(source),source_sha256=revision,
        scope='Prefix JSON tuple/list normalization only; no predictor/index/data change',
        original_sources_unchanged=True,resume_completed_requests=True))
    with installed():entry.main()
    if '--worker' in sys.argv and len(sys.argv)>1:
        path=entry.ROOT/'phases'/(sys.argv[1]+'.json')
        if path.exists():
            proof=read_json(path);proof['prefix_serialization_recovery_sha256']=revision
            atomic_json(path,proof)


if __name__=='__main__':main()
