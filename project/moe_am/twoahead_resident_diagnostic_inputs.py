"""Extra diagnostic timestamps only; formal timing sources are unchanged."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,time
from .common import atomic_json,read_json,sha_file,digest,check_lease
from .twoahead_resident import ROOT,EX,launch,worker


def config():
    value=dict(source=__file__,sha256=sha_file(__file__),gpu_config_sha256=sha_file(ROOT/'gpu_config.json'),
        purpose='Diagnostic producer Event timing and actual CPU D2H completion; no formal rerun')
    value['identity']=digest(value);path=ROOT/'diagnostic_inputs_config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Diagnostic timestamps changed')
    else:
        atomic_json(path,value);dest=EX/'diagnostic_inputs_source'/value['identity'];dest.mkdir(parents=True,exist_ok=True);shutil.copyfile(__file__,dest/Path(__file__).name)
    return value


@contextmanager
def installed():
    from .cpu_background_actor import InputSlots
    from .first_layer_prefetch_runtime import FirstInputs
    from . import cpu_incremental_input as native
    from .twoahead_resident_diag import Probe
    pool_init,first_init,prepare,first_prepare,finish=InputSlots.__init__,FirstInputs.__init__,native.prepare,FirstInputs.prepare,Probe.finish
    def init_pool(self,*args,**kwargs):
        pool_init(self,*args,**kwargs)
        self.producer=[self.torch.cuda.Event(enable_timing=True) for _ in self.producer]
    def init_first(self,*args,**kwargs):
        first_init(self,*args,**kwargs)
        self.produced=[self.pool.torch.cuda.Event(enable_timing=True) for _ in self.produced]
    def prepared(pool,packet,**kwargs):
        result=prepare(pool,packet,**kwargs)
        object.__setattr__(packet,'diagnostic_d2h_cpu_ready_ns',time.perf_counter_ns());return result
    def prepared_first(self,packet):
        result=first_prepare(self,packet)
        object.__setattr__(packet,'diagnostic_d2h_cpu_ready_ns',time.perf_counter_ns());return result
    def complete(probe,anchor,last,middle):
        result=finish(probe,anchor,last,middle);pool=probe.ctx.background_pool;extra=probe.ctx.first_inputs
        two=bool(extra.used and getattr(extra.packets[min(extra.used)],'generation',None)==pool.generation)
        queries=[]
        if probe.predictions and pool.used and all(pool.packets[i].kind in ('begin','predict','finish') for i in pool.used):
            for i in sorted(pool.used):
                p=pool.packets[i]
                if p.kind!='predict' or (two and p.layer==26):continue
                queries.append(dict(step=p.step,target=p.layer+1 if two else p.layer,source=p.layer-1,
                    packet_enqueue_ns=p.enqueue_ns,d2h_cpu_ready_ns=p.diagnostic_d2h_cpu_ready_ns,
                    producer_gpu_offset_ns=round(anchor['event'].elapsed_time(pool.producer[i])*1e6)))
            if two:
                for t in sorted(extra.used):
                    p=extra.packets[t]
                    queries.append(dict(step=t,target=2,source=0,packet_enqueue_ns=p.enqueue_ns,
                        d2h_cpu_ready_ns=p.diagnostic_d2h_cpu_ready_ns,
                        producer_gpu_offset_ns=round(anchor['event'].elapsed_time(extra.produced[t])*1e6)))
        result['query_readiness']=sorted(queries,key=lambda r:(r['step'],r['target']))
        result['query_readiness_scope']='GPU snapshot-producer completion;CPU D2H-ready after synchronous native copier return; not an earlier unobserved branch-output instant'
        return result
    InputSlots.__init__,FirstInputs.__init__,native.prepare,FirstInputs.prepare,Probe.finish=init_pool,init_first,prepared,prepared_first,complete
    try:yield
    finally:InputSlots.__init__,FirstInputs.__init__,native.prepare,FirstInputs.prepare,Probe.finish=pool_init,first_init,prepare,first_prepare,finish


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','diagnose'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    config()
    if a.worker:
        check_lease(a.lease_path)
        with installed():return worker('diagnose',a.lease_path)
    from . import gamma_async_guard as guard
    original=guard.run_gpu_container
    def redirect(monitor,argv,**kwargs):
        args=['moe_am.twoahead_resident_diagnostic_inputs' if x=='moe_am.twoahead_resident' else x for x in argv]
        return original(monitor,args,**kwargs)
    guard.run_gpu_container=redirect
    try:launch('diagnose')
    finally:guard.run_gpu_container=original


if __name__=='__main__':main()
