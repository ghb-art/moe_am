"""Independent CUDA lifecycle fixture; never a performance observation."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from .common import atomic_json, check_lease, now, read_json, sha_file

def execute(job):
    import torch
    from .gamma_gc_reuse_v1 import Reuse
    from .gamma_async_lifecycle import PinnedGraphDelivery
    from .gamma_gc_request_v1 import ROOT, verify
    c=verify(); check_lease(job['lease_path'])
    if c['identity']!=job['identity']: raise ValueError('Fixture worker identity differs')
    stream=torch.cuda.current_stream(); delivery=PinnedGraphDelivery(stream,'fixture',consumer=lambda *a:None)
    ctx=SimpleNamespace(torch=torch,model_stream=stream,delivery=delivery)
    original_event=torch.cuda.Event; rows=[]
    def rejects(label,fn):
        try: fn()
        except (ValueError,RuntimeError): rows.append({'test':label,'passed':True}); return
        raise AssertionError('Lifecycle accepted invalid operation: '+label)
    pool=Reuse(ctx,'A-S'); pin_ptr=delivery.slots.data_ptr(); allocated=torch.cuda.memory_allocated()
    with pool.installed():
        pool.begin(); old=pool.slots.epoch
        e=torch.cuda.Event(enable_timing=True); e.record(stream)
        p=pool.packet('begin',0)
        rejects('duplicate_packet',lambda:pool.packet('begin',0))
        rejects('early_next_request',pool.begin)
        rejects('wrong_generation',lambda:pool.slots.claim(1,old-1))
        stream.synchronize()
        rejects('cannot_reuse_before_seal',lambda:pool.finish(sealed=False))
        # A known pending Event: sleep is a fixture-only CUDA operation and is
        # never added to the model or formal worker.
        torch.cuda._sleep(100_000_000)
        rejects('cannot_reuse_undrained_stream',lambda:pool.finish(sealed=True))
        stream.synchronize(); pool.finish(sealed=True)
        pool.begin(); next_event=torch.cuda.Event(enable_timing=True)
        if next_event is not e: raise AssertionError('Event was not reused across sealed requests')
        rejects('stale_request_generation',lambda:pool.slots.claim(1,old))
        # A short request uses only a prefix; no phantom EOS/padded slots.
        pool.packet('begin',0); next_event.record(stream); stream.synchronize(); pool.finish(sealed=True)
        rows.append({'test':'sealed_cross_request_identity_and_short_prefix','passed':True})
        pool.begin()
        for _ in range(pool.timing_capacity): torch.cuda.Event(enable_timing=True)
        rejects('event_capacity',lambda:torch.cuda.Event(enable_timing=True))
        stream.synchronize(); pool.finish(sealed=True)
        if delivery.slots.data_ptr()!=pin_ptr: raise AssertionError('Pinned arena was replaced')
        if torch.cuda.memory_allocated()!=allocated: raise AssertionError('Fixture increased CUDA tensor storage')
    if torch.cuda.Event is not original_event: raise AssertionError('Event factory was not restored')
    rows.append({'test':'no_new_cuda_or_pinned_storage_and_factory_restoration','passed':True})
    out=ROOT/'validation_addendum'; out.mkdir(exist_ok=True)
    result={'passed':True,'identity':job['identity'],'tests':rows,'source_sha256':sha_file(__file__),
        'scope':'standalone lifecycle fixture, no model loaded, no performance numbers',
        'pool':pool.inventory(),'completed_at':now()}
    atomic_json(out/'pool_contracts.json',result)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--job',required=True); a=p.parse_args()
    print(json.dumps(execute(read_json(a.job)),ensure_ascii=False))

if __name__=='__main__': main()
