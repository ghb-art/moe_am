"""Compact, replayable per-request labels and physical-transfer observations."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import struct

from .common import atomic_json,now,sha_file
from .rolling_budget import budget
from .rolling_metrics import per_request_layer


MAGIC=b'MOEROLL1'
TRANSFER=struct.Struct('<BBBBIIf')
ORIGIN=struct.Struct('<BBBBIIBB')
STATES={'ready':0,'inflight':1,'missing':2}
U32_MAX=(1<<32)-1


def encode(result):
    """Build compact arrays; prefill demand remains an explicit layer summary."""
    steps=result['decode_steps'];native=result['native_ids'];start=result['request_start_ns']
    if type(steps) is not int or not 0<=steps<=64 or len(native)!=steps:
        raise ValueError('Invalid native decode geometry')
    truth=bytearray();states=bytearray([255])*(steps*26*6)
    for block in native:
        if len(block)!=26:raise ValueError('Every decode must expose 26 native routed layers')
        for selection in block:
            if len(selection)!=6 or len(set(selection))!=6 or any(type(x) is not int or not 0<=x<64 for x in selection):
                raise ValueError('Invalid actual Top-6')
            truth.extend(selection)
    demand=defaultdict(lambda:{'ready':0,'inflight':0,'missing':0,'wait_ns':0,'experts':set(),
                               'prefetch_ready':0,'prefetch_inflight':0})
    for row in result['demand_events']:
        phase,step,layer,expert,state=(row['phase'],row['step'],row['layer'],row['expert'],row['state_before_acquire'])
        if phase not in ('prefill','decode') or not 1<=layer<=26 or not 0<=expert<64 or state not in STATES:
            raise ValueError('Invalid expert demand observation')
        bucket=demand[(phase,layer)];bucket[state]+=1;bucket['wait_ns']+=row['acquire_wall_ns'];bucket['experts'].add(expert)
        if row.get('prefetch_origin') is not None and state in ('ready','inflight'):
            bucket['prefetch_'+state]+=1
        if phase=='decode':
            if type(step) is not int or not 0<=step<steps:raise ValueError('Demand decode step differs')
            try:index=native[step][layer-1].index(expert)
            except ValueError as error:raise ValueError('Demand is not in the real expert set') from error
            pos=(step*26+layer-1)*6+index
            if states[pos]!=255:raise ValueError('Duplicate native expert demand')
            states[pos]=STATES[state]
    if 255 in states:raise ValueError('A native decode expert demand is missing')
    layers=[{'phase':phase,'layer':layer,**{k:v for k,v in value.items() if k!='experts'},
             'distinct_experts':sorted(value['experts'])} for (phase,layer),value in sorted(demand.items())]
    first=bytearray([255])*(steps*25*6);latest=bytearray(first);gate_states=bytearray(first)
    metadata=bytearray();quality=[]
    for t in range(steps):
        for layer in range(2,27):
            key=(t,layer);offset=(t*25+layer-2)*6
            initial=result['first_ready'].get(key);gate=result['at_gate'].get(key)
            cutoff=result['gate_ns'].get(key)
            if type(cutoff) is not int:raise ValueError('Missing real Gate deadline')
            fids=None if initial is None else list(initial['ids'])
            ftime=None if initial is None else initial.get('ready_ns')
            fvalid=ftime is not None and ftime<=cutoff and initial.get('accepted',True)
            gids=None if gate is None else list(gate['predicted_ids'])
            gvalid=gids is not None
            if fids is not None:first[offset:offset+6]=bytes(fids)
            if gids is not None:
                latest[offset:offset+6]=bytes(gids)
                gate_states[offset:offset+6]=bytes(STATES[gate['states_at_gate'][expert]] for expert in gids)
            # Relative microseconds preserve explicit CPU observation timing,
            # rather than implying exact GPU completion time.
            def stamp(value):
                if value is None:return U32_MAX
                relative=(value-start)//1000
                if not 0<=relative<U32_MAX:raise ValueError('Prediction timestamp exceeds compact representation')
                return relative
            revision=result['revisions'].get(key,0)
            if not 0<=revision<65536:raise ValueError('Prediction revision count exceeds encoding')
            metadata.extend(struct.pack('<IIIIIHBB',stamp(cutoff),stamp(ftime),
                stamp(None if gate is None else gate.get('cpu_ready_ns')),
                stamp(None if initial is None else initial.get('launch_ns')),
                stamp(None if initial is None else initial.get('trigger_ns')),
                revision,int(fvalid),int(gvalid)))
            quality.append({'step':t,'layer':layer,'truth':native[t][layer-1],
                'first':fids,'first_timely':fvalid,'latest':gids,'latest_timely':gvalid})
    transfers=bytearray()
    for row in result['transfers']:
        phase=row.get('phase');step=row.get('step');kind=row['kind']
        if phase not in ('prefill','decode') or kind not in ('demand','prefetch'):
            raise ValueError('Unexpected transfer phase or origin')
        if phase=='decode' and (type(step) is not int or not 0<=step<steps):
            raise ValueError('Invalid transfer step')
        sub=(row['submit_ns']-start)//1000; observed=(row['observed_complete_ns']-start)//1000
        if (not 0<=sub<U32_MAX or not 0<=observed<U32_MAX or row['gpu_stream_ms'] is None
                or not math.isfinite(row['gpu_stream_ms']) or row['gpu_stream_ms']<0):
            raise ValueError('Transfer timestamps exceed compact representation')
        transfers.extend(TRANSFER.pack(255 if phase=='prefill' else step,row['layer'],row['expert'],
                            int(kind=='prefetch'),sub,observed,float(row['gpu_stream_ms'])))
    def origins(items,origin_key,used_key):
        encoded=bytearray()
        for item in items:
            origin=item[origin_key]
            if not isinstance(origin,(tuple,list)) or len(origin) not in (2,3):
                raise ValueError('Invalid prefetch origin')
            token,target=origin[:2];version=origin[2] if len(origin)==3 else 0
            generation=item['generation'];layer=item['layer'];expert=item['expert']
            if (type(token) is not int or not 0<=token<64 or type(target) is not int or not 2<=target<=26
                    or type(layer) is not int or not 1<=layer<=26 or type(expert) is not int or not 0<=expert<64
                    or type(generation) is not int or not 0<=generation<U32_MAX
                    or type(version) is not int or not 0<=version<U32_MAX):
                raise ValueError('Prefetch origin exceeds compact representation')
            old=item.get('old_version_at_gate')
            if old is not None and type(old) is not bool:raise ValueError('Invalid origin version status')
            encoded.extend(ORIGIN.pack(layer,expert,token,target,generation,version,
                                       int(item[used_key]),2 if old is None else int(old)))
        return bytes(encoded)
    sections={'native_ids':bytes(truth),'decode_demand_state':bytes(states),'first_ids':bytes(first),
              'gate_ids':bytes(latest),'gate_prediction_states':bytes(gate_states),
              'prediction_metadata':bytes(metadata),'transfer_events':bytes(transfers),
              'prefetch_origins':origins(result['prefetch_origins'],'prediction_origin','used_before_end'),
              'prefetch_evictions':origins(result['prefetch_evictions'],'prefetch_origin','used_before_eviction')}
    summary={'request_id':result['request_id'],'dataset':result['dataset'],
        'source_dataset':result['source_dataset'],'mode':result['mode'],
        'round_index':result.get('round_index',0),
        'generated_token_ids':result['generated_token_ids'],'stop_reason':result['stop_reason'],
        'decode_steps':steps,'input_token_count':result['input_token_count'],
        'request_wall_ns':result['request_wall_ns'],'text_ready_ns':result['text_ready_ns'],
        'model_done_ns':result['model_done_ns'],'tail_drain_ns':result['tail_drain_ns'],
        'prefill_wall_ns':result.get('prefill_wall_ns'),'prefill_gpu_ms':result.get('prefill_gpu_ms'),
        'decode_wall_ns':result.get('decode_wall_ns'),
        'output_text':result['output_text'],'cache_stats':result['cache_stats'],
        'queue':result['queue'],'stale_count':result['stale_count'],'arbiter_counts':result['arbiter_counts'],
        'deadline_lock_wait_ns_total':sum(result.get('deadline_lock_wait_ns',{}).values()),
        'deadline_lock_wait_ns_max':max(result.get('deadline_lock_wait_ns',{}).values(),default=None),
        'lead_by_layer':result.get('lead_by_layer',[]),
        'memory':result.get('memory'),
        'prefetch_origins_count':len(result['prefetch_origins']),
        'prefetch_evictions_count':len(result['prefetch_evictions']),
        'old_version_prefetches':sum(x.get('old_version_at_gate') is True for x in result['prefetch_origins']),
        'origin_version_unknown':sum(x.get('old_version_at_gate') is None for x in result['prefetch_origins']),
        'demand_by_layer':layers,'quality_by_layer':per_request_layer(quality),
        'prefill_demand_scope':'expert-cache acquires after grouping; not per-token routing activations',
        'timestamp_scope':'relative CPU observation in microseconds; H2D durations are CUDA stream event durations',
        'format':'MOEROLL1'}
    header=json.dumps({'sections':{k:len(v) for k,v in sections.items()},
                       'transfer_record_format':TRANSFER.format,
                       'origin_record_format':ORIGIN.format,
                       'prediction_record_format':'<IIIIIHBB'},separators=(',',':')).encode()
    payload=MAGIC+struct.pack('<I',len(header))+header+b''.join(sections.values())
    return summary,payload


def decode(payload):
    if payload[:8]!=MAGIC or len(payload)<12:raise ValueError('Invalid compact record')
    size=struct.unpack('<I',payload[8:12])[0];end=12+size
    header=json.loads(payload[12:end]);output={}
    for key,n in header['sections'].items():
        if type(n) is not int or n<0 or end+n>len(payload):raise ValueError('Truncated compact section')
        output[key]=payload[end:end+n];end+=n
    if end!=len(payload):raise ValueError('Unexpected trailing compact data')
    return output


def commit(folder,identity,result):
    """Commit one complete request; the marker is the final atomic write."""
    folder=Path(folder);budget(8<<20);summary,payload=encode(result)
    folder.mkdir(parents=True,exist_ok=True)
    temporary=folder/'.events.bin.gz.partial';target=folder/'events.bin.gz'
    with gzip.open(temporary,'wb',compresslevel=6) as stream:stream.write(payload)
    temporary.replace(target);atomic_json(folder/'summary.json',summary)
    outputs={'summary.json':sha_file(folder/'summary.json'),'events.bin.gz':sha_file(target)}
    if result.get('audit_tensors') is not None:
        from safetensors.torch import save_file
        tensors=result['audit_tensors']; estimate=sum(v.numel()*v.element_size() for v in tensors.values())
        budget(estimate+(1<<20));tmp=folder/'.audit_native.partial';dest=folder/'audit_native.safetensors'
        save_file(tensors,str(tmp));tmp.replace(dest);outputs[dest.name]=sha_file(dest)
    if result.get('audit_versions') is not None:
        from safetensors.torch import save_file
        tensors=result['audit_versions'];estimate=sum(v.numel()*v.element_size() for v in tensors.values())
        budget(estimate+(1<<20));tmp=folder/'.audit_versions.partial';dest=folder/'audit_versions.safetensors'
        save_file(tensors,str(tmp));tmp.replace(dest);outputs[dest.name]=sha_file(dest)
    budget()
    marker={'passed':True,'identity':identity,'id':result['request_id'],'mode':result['mode'],
            'outputs':outputs,
            'completed_at':now()}
    atomic_json(folder/'complete.json',marker);return marker
