"""Reuse76,800 old two-hop events; independently add3,200 source0 target2 events."""
import gzip,json,statistics,time
from pathlib import Path
from .common import atomic_json,read_json,sha_file,check_lease
from .twoahead_resident import ROOT,OLD,FIRST,MODEL,save,budget


def independent(request,z,value,middle_reference):
    import numpy as np
    import torch
    from .history_evaluation import _normalized_projected
    from .five_core_evaluation import _tensor_sha
    middle=value['intermediate_state'];first=request.first_layer;inner=request.inner
    assert _tensor_sha(middle)==middle_reference['predicted_state_sha256']
    assert value['intermediate_candidate']==middle_reference['candidate']
    candidate=value['intermediate_candidate']
    if candidate is None:raise ValueError('Source0 reference unexpectedly fell back; diagnose explicitly')
    rid,u=candidate['request_id'],candidate['decode_step']
    if rid==inner.ref['id']:m,a=first.completed[u]['m0'],first.completed[u]['a1']
    else:
        record=inner.bank.records[rid];m,a=record['ffn'][u,0],record['a'][u,1]
    q,valid,zero=_normalized_projected(inner.bank.gate,2,torch.stack([a,m]),64)
    best=None
    for area,part,n in [('offline',inner.bank.keys[2],len(inner.allowed)),('online',inner.online[2],inner.step)]:
        mask=part['a'][1][:n]&part['old'][1][:n]&part['value_a'][:n]&part['value_m'][:n]
        if area=='offline':mask &= inner.allowed
        elif n:mask[0]=False
        if not all(valid) or not mask.any():continue
        scores=np.float32(.5)*(part['a'][0][:n]@q[0]+part['old'][0][:n]@q[1]);scores[~mask]=-np.inf
        i=int(np.argmax(scores));coord=inner.bank.coordinates[i] if area=='offline' else (inner.ref['id'],i)
        row=float(scores[i]),coord,area
        if best is None or row[0]>best[0] or (row[0]==best[0] and row[1]<best[1]):best=row
    want=None if best is None else dict(request_id=best[1][0],decode_step=best[1][1])
    assert value['candidate']==want
    if best is None:state=middle
    else:
        rid,u=best[1];source=inner.bank.records[rid] if best[2]=='offline' else inner.completed[u]
        m=source['ffn'][u,1] if best[2]=='offline' else source['ffn',1]
        a=source['a'][u,2] if best[2]=='offline' else source['a',2]
        state=(middle+m)+a
    assert _tensor_sha(state)==_tensor_sha(value['state'])
    assert set(inner.bank.gate.route(2,state,'native').tolist())==set(value['ids'])


def run(lease):
    import torch
    from .cpu_background_inputs import load_inputs
    from .cpu_klook_core import history_type
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .first_layer_prefetch_core import FirstLayerHistory
    from .twoahead_resident_core import ResidentHistory
    from .first_layer_prefetch import first_reference
    from .five_core_evaluation import load_request_record,_tensor_sha
    from .cpu_twoahead_accuracy import _read_rows,quality
    from .gamma_async_accuracy import request_key
    from .speculating_report import write
    start=time.perf_counter();old=read_json(OLD/'accuracy/summary.json');old_cfg=read_json(OLD/'accuracy/config.json')
    assert old['passed'] and old['events']==80000 and old['requests']==50
    records,_,binding,precision,_=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    history=history_type(1,6)(records,CpuGammaGate(CpuGateBank.from_checkpoint(MODEL)),lease_path=lease)
    first=FirstLayerHistory(history);bank=ResidentHistory(history,first);combined=[];provenance={};checks=0
    for record in sorted(records,key=lambda r:r['id']):
        check_lease(lease);budget(2<<20);rid=record['id'];key=request_key(rid)
        folder=OLD/'accuracy/requests'/key
        assert sha_file(folder/'complete.json')==old['request_receipts'][rid]
        old_rows=_read_rows(folder,old['identity'],rid);assert old_rows is not None
        provenance[rid]=dict(complete_sha256=sha_file(folder/'complete.json'),events_sha256=sha_file(folder/'events.jsonl.gz'))
        p=ROOT/'accuracy/new_layer2'/(rid.replace(':','_')+'.json.gz')
        if p.exists():
            with gzip.open(p,'rt') as f:new_rows=json.load(f)
            assert len(new_rows)==64
        else:
            full=load_request_record(record);first_ref=first_reference(rid);request=bank.for_request(record,audit=True);new_rows=[]
            with torch.inference_mode():
                for step in range(64):
                    request.begin_token(step);request.reveal('e',0,record['embeddings'][step]);request.reveal('a',0,record['a'][step,0])
                    z0=record['embeddings'][step]+record['a'][step,0]
                    value=request.advance(1,z0);independent(request,z0,value,first_ref[step,1]);checks+=1
                    source=old_rows[step*25]
                    assert source['target_layer']==2 and source['decode_step']==step
                    row=dict(source,cpu_ids=value['ids'],cpu_state_sha256=_tensor_sha(value['state']),
                        cpu_candidate=value['candidate'],cpu_fallback=value['fallback_reason'],
                        source_layer=0,distance=2,intermediate_candidate=value['intermediate_candidate'],
                        intermediate_fallback_reason=value['intermediate_fallback_reason'])
                    assert set(row['truth_ids'])==set(full['expert_ids'][step,1].tolist())
                    new_rows.append(row)
                    for nominal in range(2,27):
                        request.reveal('ffn',nominal-2,record['ffn'][step,nominal-2])
                        request.reveal('a',nominal-1,record['a'][step,nominal-1]);request.maintain(nominal)
                    request.reveal('ffn',25,record['ffn'][step,25]);request.reveal('a',26,record['a'][step,26])
                    request.finish_token()
            request.end_request();save(p,new_rows)
        replacements={r['decode_step']:r for r in new_rows}
        combined.extend(replacements[r['decode_step']] if r['target_layer']==2 else r for r in old_rows)
        atomic_json(ROOT/'progress.json',dict(stage='accuracy',complete=len(provenance),total=50))
        print(json.dumps(dict(stage='accuracy',requests=len(provenance),total=50)),flush=True)
    result={};layer_rows=[]
    for name,layers,cold in [('main',range(2,27),False),('cold',range(2,27),True),
        ('main_layer2',[2],False),('cold_layer2',[2],True),('main_layers3_26',range(3,27),False)]:
        panel,rows=quality(combined,list(layers),cold=cold);result[name]=panel
        if name=='main':layer_rows=rows
    expected=old['results']['main_twoahead_3_26']
    assert abs(result['main_layers3_26']['twoahead_recall']-expected['twoahead_recall'])<1e-14
    write(ROOT/'accuracy/by_request_layer.csv',layer_rows)
    by_layer=[]
    for layer in range(2,27):
        rows=[r for r in layer_rows if r['target_layer']==layer]
        by_layer.append(dict(layer=layer,**{n:statistics.mean(r[n] for r in rows) for n in
            ('oneahead_recall','twoahead_recall','oneahead_exact','twoahead_exact','oneahead_fallback','twoahead_fallback')}))
    write(ROOT/'accuracy/by_layer.csv',by_layer)
    value=dict(passed=True,events=80000,new_target2_events=3200,reused_layers3_26_events=76800,
        new_independent_checks_this_attempt=checks,old_request_receipts=provenance,
        model_input_binding=binding,precision=precision,old_accuracy_config_sha256=sha_file(OLD/'accuracy/config.json'),
        results=result,wall_seconds=time.perf_counter()-start,cuda_initialized=torch.cuda.is_initialized())
    assert not value['cuda_initialized'];atomic_json(ROOT/'accuracy/summary.json',value);return value
