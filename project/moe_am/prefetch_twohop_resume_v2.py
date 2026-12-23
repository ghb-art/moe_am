"""Reuse one completed smoke after exact stopped-container reinspection.

Only the named attempt's acceptance gains a separately recorded release proof.
Its original false release/complete receipts and all scientific files remain
unchanged. All later attempts retain the original monitor and release rules.
"""
from contextlib import contextmanager
from pathlib import Path
import shutil,sys
from .common import atomic_json,read_json,sha_file,now

ATTEMPT=Path('/opt/moe/data/execution/deepseek_prefetch_twohop_full_v1/guard/attempts/twohop-smoke_20261112T222359_7495d08a')
RECOVERY=ATTEMPT.parents[2]/'recovery/completed_smoke'
PROOF_SHA='8a42b75651e737d3a0af679707f052f5bc04d4c2d14d70cad57d08e3fe821b39'

def verified(*,live=True):
    from .gamma_async_guard import BoundContainer,process_identity
    receipt=RECOVERY/'release_reverified.json';r=read_json(receipt)
    if sha_file(receipt)!=PROOF_SHA or not r['passed'] or r['attempt']!=str(ATTEMPT):
        raise RuntimeError('Named recovery proof changed')
    for path,h in r['old_hashes'].items():
        p=Path(path)
        if p.name=='gpu_inflight_or_unknown.json':p=RECOVERY/'original_inflight_marker.json'
        if sha_file(p)!=h:raise RuntimeError('Original recovery evidence changed')
    if (RECOVERY/'complete.json').is_symlink() or read_json(RECOVERY/'complete.json')['reverified_sha256']!=PROOF_SHA:
        raise RuntimeError('Recovery archive not complete')
    if not live:return r
    original=read_json(RECOVERY/'original_inflight_marker.json')
    state,_,host=BoundContainer(original['name'],original['attempt_tag'],r['container_id']).inspect(original['name'])
    if state!=read_json(ATTEMPT/'terminal.json') or state['Running'] or state['Pid'] or state['ExitCode'] or state['OOMKilled'] or host['RestartPolicy']['Name']!='no':
        raise RuntimeError('Reinspected original container changed')
    for pid in r['observations'][-1]['processes']:
        if process_identity(int(pid)) is not None:raise RuntimeError('Original recorded process exists')
    if (RECOVERY/'complete.json').is_symlink() or read_json(RECOVERY/'complete.json')['reverified_sha256']!=PROOF_SHA:
        raise RuntimeError('Recovery archive not complete')
    return r

@contextmanager
def installed():
    from . import gamma_async_guard as gpu,c4_guarded_docker_v1 as cpu,speculating_experts as accepted
    verified(live='--worker' not in sys.argv);old_gpu,old_cpu,old_usable=gpu.run_gpu_container,cpu.run_cpu_container,accepted.usable
    def redirect(argv):
        return ['moe_am.prefetch_twohop_resume_v2' if x=='moe_am.prefetch_twohop_bench' else x for x in argv]
    def run_gpu(monitor,argv,**kwargs):return old_gpu(monitor,redirect(argv),**kwargs)
    def run_cpu(monitor,argv,**kwargs):return old_cpu(monitor,redirect(argv),**kwargs)
    def usable(attempt,is_gpu):
        if is_gpu and Path(attempt).resolve()==ATTEMPT:
            verified(live='--worker' not in sys.argv);return True
        return old_usable(attempt,is_gpu)
    gpu.run_gpu_container,cpu.run_cpu_container,accepted.usable=run_gpu,run_cpu,usable
    try:yield
    finally:gpu.run_gpu_container,cpu.run_cpu_container,accepted.usable=old_gpu,old_cpu,old_usable

def main():
    from . import prefetch_twohop_bench as entry
    verified(live='--worker' not in sys.argv);source=Path(__file__);h=sha_file(source);dest=RECOVERY/'source'/h/source.name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():shutil.copyfile(source,dest)
    if sha_file(dest)!=h:raise RuntimeError('Recovery source snapshot changed')
    binding=RECOVERY/'operation_v2.json'
    value=dict(source_sha256=h,proof_sha256=PROOF_SHA,identity=entry.config()['identity'],
        scope='Only named completed smoke acceptance; no science or later release-rule change')
    if binding.exists():
        if read_json(binding)!=value:raise RuntimeError('Recovery operation changed')
    else:atomic_json(binding,value)
    seal=entry.ROOT/'receipts/smoke.json';phase=entry.ROOT/'phases/smoke.json'
    if not seal.exists():
        result=read_json(phase)
        if not result['passed'] or result['result']['requests']!=8 or result['identity']!=value['identity']:
            raise RuntimeError('Completed real smoke is not complete')
        atomic_json(seal,dict(passed=True,identity=value['identity'],attempt=str(ATTEMPT),
            output_sha256=sha_file(phase),operational_reinspection_sha256=PROOF_SHA,
            original_release_passed=False))
    with installed():entry.main()

if __name__=='__main__':main()
