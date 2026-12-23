"""Check CPU serial versus bounded FIFO replay on every saved event."""
import gzip
import json
from pathlib import Path

from .common import atomic_json, digest, now, sha_file
from .cpu_prefetch_accuracy import ROOT, space
from .cpu_prefetch_core import CpuHistory


def run():
    import torch
    from .five_core_evaluation import _tensor_sha
    from .gamma_async_accuracy import _prior, _load_records, request_key
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .local_single_packet import Packet, PacketActor
    torch.set_num_threads(4)
    serial=json.loads((ROOT/'accuracy/summary.json').read_text())
    if serial.get('passed') is not True or serial.get('events')!=80000:
        raise ValueError('Complete serial CPU accuracy is required')
    manifest,_,_,_=_prior();records=_load_records(manifest,None)
    for r in records.values():r['dataset']='gsm8k'
    gate=CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path']))
    history=CpuHistory([records[k] for k in sorted(records)],gate)
    identity=digest({'serial':sha_file(ROOT/'accuracy/summary.json'),
                     'core':sha_file(Path(__file__).with_name('cpu_prefetch_core.py')),
                     'worker':sha_file(__file__)})
    receipts={}
    for rid in sorted(records):
        record=records[rid];key=request_key(rid)
        marker=ROOT/'async_replay'/key/'complete.json'
        src=ROOT/'accuracy/requests'/key/'events.jsonl.gz'
        if marker.exists():
            saved=json.loads(marker.read_text())
            if saved.get('identity')!=identity or saved.get('passed') is not True:
                raise ValueError('Existing async replay has a different identity')
        else:
            with gzip.open(src,'rt') as f:expected={(r['decode_step'],r['target_layer']):r for r in map(json.loads,f)}
            request=history.for_request(record);states={}
            class Observed:
                def begin_token(self,step):request.begin_token(step);self.step=step
                def reveal(self,*args):return request.reveal(*args)
                def first(self,layer,z):
                    result=request.predict(layer,z)
                    states[self.step,layer]=_tensor_sha(result['state'])
                    return result
                def finish_token(self):request.commit_token()
            actor=PacketActor(Observed(),max_pending_bytes=64<<20,max_messages=8192)
            for t in range(record['n_decode']):
                actor.submit(Packet('begin',t))
                for layer in range(2,27):
                    actor.submit(Packet('predict',t,layer=layer,m=record['ffn'][t,layer-2],
                                        a=record['a'][t,layer-1],z=record['router_residual'][t,layer-2]))
                actor.submit(Packet('finish',t,m=record['ffn'][t,25],a=record['a'][t,26]))
            rows,queue=actor.finish();request.end_request()
            if len(rows)!=1600 or len(states)!=1600:raise ValueError('Incomplete asynchronous event grid')
            differences=[]
            for row in rows:
                k=(row['step'],row['layer']);truth=expected[k]
                if (row['candidate']!=truth['cpu_candidate'] or row['fallback_reason']!=truth['cpu_fallback']
                    or states[k]!=truth['cpu_state_sha256'] or set(row['ids'])!=set(truth['cpu_ids'])):
                    differences.append(list(k))
            if differences:
                raise ValueError('CPU serial/FIFO events differ: '+repr(differences[:10]))
            space(1<<20);marker.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(marker,{'passed':True,'identity':identity,'request_id':rid,'events':1600,
                                'serial_events_sha256':sha_file(src),'queue':queue,'at':now()})
        receipts[rid]=sha_file(marker)
        print(json.dumps({'stage':'async_replay','requests':len(receipts),'total':50,'id':rid}),flush=True)
    if len(receipts)!=50:raise ValueError('Incomplete async replay')
    atomic_json(ROOT/'async_replay/complete.json',{'passed':True,'identity':identity,
        'requests':50,'events':80000,'request_receipts':receipts,'at':now()})
    return {'passed':True,'requests':50,'events':80000}


if __name__=='__main__':print(json.dumps(run()),flush=True)
