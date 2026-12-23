"""CPU-only K/lookahead quality and actual-actor proof on the same50 traces."""
import gzip
import json
from pathlib import Path
import statistics
import time

from .common import atomic_json, check_lease, now, read_json, sha_file


def write_rows(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder/'events.jsonl.gz'; partial = p.with_suffix('.gz.partial')
    with gzip.open(partial, 'wt') as f:
        for row in rows: f.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    partial.replace(p)
    return p


def read_rows(folder, identity, rid):
    seal = folder/'complete.json'
    if not seal.exists(): return None
    proof = read_json(seal); path = folder/'events.jsonl.gz'
    if (not proof.get('passed') or proof.get('identity') != identity
            or proof.get('request_id') != rid or proof.get('events') != 1600
            or sha_file(path) != proof.get('events_sha256')):
        raise ValueError('K-look request reference changed')
    with gzip.open(path, 'rt') as f: rows = [json.loads(line) for line in f]
    if (len(rows) != 1600 or {(r['decode_step'],r['target_layer']) for r in rows}
            != {(t,l) for t in range(64) for l in range(2,27)}):
        raise ValueError('K-look event grid incomplete')
    return rows


def reference(arm, rid):
    from . import cpu_klook_24g as campaign
    from .gamma_async_accuracy import request_key
    summary = read_json(campaign.ROOT/'accuracy/summary.json')
    folder = campaign.ROOT/'accuracy'/arm/'requests'/request_key(rid)
    if (not summary.get('passed') or summary['arms'][arm]['request_receipts'][rid]
            != sha_file(folder/'complete.json')):
        raise ValueError('K-look method reference not sealed')
    rows = read_rows(folder, summary['identity'], rid)
    return {(r['decode_step'],r['target_layer']): {
        'predicted_experts':r['ids'], 'predicted_state_sha256':r['state_sha256'],
        'candidate':r['candidate'], 'fallback_reason':r['fallback_reason'],
        'intermediate_candidate':r.get('intermediate_candidate'),
        'intermediate_fallback_reason':r.get('intermediate_fallback_reason')} for r in rows}


def quality(rows, rid, k):
    results = {}; by_layer = []
    for cold in (False, True):
        for label,layers in [('all_2_26',range(2,27)),('common_3_26',range(3,27)),('boundary2',(2,))]:
            per_layer = []
            for layer in layers:
                part = [r for r in rows if r['target_layer']==layer and (r['decode_step']==0)==cold]
                if len(part)!=(1 if cold else 63): raise ValueError('Quality grid differs')
                scores=[]
                for r in part:
                    predicted,truth=set(r['ids']),set(r['truth_ids'])
                    if len(predicted)!=k or len(truth)!=6: raise ValueError('Prediction/model cardinality differs')
                    n=len(predicted&truth)
                    scores.append((n/6,n/k,float(predicted==truth),float(n==k),float(r['fallback_reason'] is not None)))
                names=('recall_at6','precision_atk','exact_set_rate','all_predicted_correct','fallback_rate')
                avg={name:statistics.mean(x[i] for x in scores) for i,name in enumerate(names)}
                per_layer.append(avg)
                if label=='all_2_26':
                    by_layer.append({'request_id':rid,'scope':'cold' if cold else 'main',
                                     'target_layer':layer,'events':len(part),**avg})
            scope=('cold_' if cold else 'main_')+label
            results[scope]={name:statistics.mean(v[name] for v in per_layer) for name in names}
    return results,by_layer


def run(lease_path):
    from .cpu_background_accuracy import configure_environment
    configure_environment()
    import torch
    from . import cpu_klook_24g as campaign
    from .cpu_klook_core import history_type,load
    from .cpu_klook_runtime import actor_type
    from .cpu_incremental_actor import RealResidual
    from .cpu_incremental_accuracy import CpuReadyIncrementalPool,cpu_reference as one_reference
    from .cpu_twoahead_accuracy import cpu_reference as two_reference
    from .gamma_async_accuracy import _prior,_load_records,request_key
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .local_single_packet import Packet
    from .five_core_evaluation import _tensor_sha
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Pinned CPU-only runtime required')
    frozen=read_json(campaign.ROOT/'run_config.json');identity=frozen['identity']
    if frozen['sources']!=campaign.campaign.sources() or frozen['parent_evidence']!=campaign.evidence():
        raise ValueError('K-look source/dependencies changed')
    check_lease(lease_path);campaign.space(32<<20)
    started=time.monotonic();manifest,_,_,binding=_prior()
    records=_load_records(manifest,lease_path)
    for record in records.values():
        record['dataset']='gsm8k'
        if record['n_decode']!=64:raise ValueError('Expected64 true decode per request')
    module=load();gate=CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path']))
    out=campaign.ROOT/'accuracy';out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'config.json',{'identity':identity,'source_binding':binding,'traces':manifest['traces'],
        'model_path':manifest['model_path'],'native_build':campaign.build_evidence(),
        'threads':1,'native_model_top_k':6,'cuda_initialized':False,'at':now()})
    arm_results={};actor_results={};layer_rows=[]
    for arm in campaign.ARMS[1:]:
        distance,k=campaign.parameters(arm)
        history=history_type(distance,k,native_module=module)(
            [records[rid] for rid in sorted(records)],gate,lease_path=lease_path)
        receipts={};actors={};request_metrics=[]
        for rid in sorted(records):
            check_lease(lease_path);campaign.space(4<<20)
            record=records[rid];folder=out/arm/'requests'/request_key(rid)
            baseline=one_reference(rid) if distance==1 else two_reference(rid)
            rows=read_rows(folder,identity,rid)
            if rows is None:
                if folder.exists() and any(folder.iterdir()):raise ValueError('Unsealed CPU request requires diagnosis')
                request=history.for_request(record);residual=RealResidual();rows=[]
                with torch.inference_mode():
                    for step in range(64):
                        request.begin_token(step);residual.begin_token(step)
                        for nominal in range(2,27):
                            m,a=record['ffn'][step,nominal-2],record['a'][step,nominal-1]
                            z=residual.accept(nominal,m,a,record['router_residual'][step,0] if nominal==2 else None)
                            if not torch.equal(z.reshape(-1).view(torch.int16),record['router_residual'][step,nominal-2].reshape(-1).view(torch.int16)):
                                raise ValueError('Reconstructed true source differs')
                            request.reveal('m',nominal-2,m);request.reveal('a',nominal-1,a)
                            values=([request.first(nominal,z)] if distance==1 else request.advance(nominal,z))
                            for value in values:
                                target=value.get('target_layer',nominal);ref=baseline[step,target]
                                state=_tensor_sha(value['state'])
                                if (value['candidate']!=ref['candidate'] or value['fallback_reason']!=ref['fallback_reason']
                                        or state!=ref['predicted_state_sha256']
                                        or (k==6 and value['ids']!=ref['predicted_experts'])):
                                    raise ValueError('LegacyK6 or K-independent state/match differs')
                                if len(value['ids'])!=k:raise ValueError('Wrong prediction cardinality')
                                rows.append({'request_id':rid,'decode_step':step,'target_layer':target,
                                    'source_layer':value.get('source_layer',target-1),
                                    'distance':value.get('distance',1),'ids':value['ids'],
                                    'state_sha256':state,'candidate':value['candidate'],
                                    'fallback_reason':value['fallback_reason'],
                                    'truth_ids':record['expert_ids'][step,target-1].tolist(),
                                    'intermediate_candidate':value.get('intermediate_candidate'),
                                    'intermediate_fallback_reason':value.get('intermediate_fallback_reason')})
                        request.reveal('m',25,record['ffn'][step,25]);request.reveal('a',26,record['a'][step,26])
                        request.commit_token();residual.finish_token()
                request.end_request()
                path=write_rows(folder,rows)
                atomic_json(folder/'complete.json',{'passed':True,'identity':identity,'request_id':rid,
                    'arm':arm,'events':1600,'events_sha256':sha_file(path),'at':now()})
            receipts[rid]=sha_file(folder/'complete.json')
            expected={(r['decode_step'],r['target_layer']):r for r in rows}
            afolder=campaign.ROOT/'async_replay'/arm/'requests'/request_key(rid);marker=afolder/'complete.json'
            if marker.exists():
                proof=read_json(marker)
                if (not proof.get('passed') or proof.get('identity')!=identity or proof.get('events')!=1600
                        or proof.get('serial_sha256')!=sha_file(folder/'events.jsonl.gz')
                        or proof.get('mismatch_events')!=0
                        or proof.get('queue',{}).get('residual_audit_events')!=1600):raise ValueError('Actor proof changed')
            else:
                request=history.for_request(record);seen=set();pool=CpuReadyIncrementalPool()
                class Observed:
                    def begin_token(self,step):self.step=step;request.begin_token(step)
                    def reveal(self,*args):return request.reveal(*args)
                    def seal(self,value,target):
                        ref=expected[self.step,target]
                        if (_tensor_sha(value['state'])!=ref['state_sha256'] or value['ids']!=ref['ids']
                                or value['candidate']!=ref['candidate'] or value['fallback_reason']!=ref['fallback_reason']
                                or value.get('intermediate_candidate')!=ref.get('intermediate_candidate')
                                or value.get('intermediate_fallback_reason')!=ref.get('intermediate_fallback_reason')):
                            raise ValueError('Actual actor differs from serial')
                        seen.add((self.step,target));return value
                    def first(self,layer,z):return self.seal(request.first(layer,z),layer)
                    def advance(self,nominal,z):
                        for value in request.advance(nominal,z):yield self.seal(value,value['target_layer'])
                    def finish_token(self):return request.commit_token()
                def source_audit(step,nominal,z):
                    if not torch.equal(z.reshape(-1).view(torch.int16),record['router_residual'][step,nominal-2].reshape(-1).view(torch.int16)):
                        raise ValueError('Actual FIFO source-z differs')
                actor=actor_type(distance,k)(Observed(),pool,lease_path=lease_path,audit_real_residual=source_audit)
                try:
                    for step in range(64):
                        actor.submit(Packet('begin',step,enqueue_ns=time.perf_counter_ns()))
                        for nominal in range(2,27):
                            actor.submit(Packet('predict',step,layer=nominal,
                                m=record['ffn'][step,nominal-2],a=record['a'][step,nominal-1],
                                z=record['router_residual'][step,0] if nominal==2 else None,
                                enqueue_ns=time.perf_counter_ns(),snapshot_bytes=12288 if nominal==2 else 8192,branch_bytes=8192))
                        actor.submit(Packet('finish',step,m=record['ffn'][step,25],a=record['a'][step,26],
                            enqueue_ns=time.perf_counter_ns(),snapshot_bytes=8192,branch_bytes=8192))
                    delivered,queue=actor.finish();request.end_request()
                    if (len(delivered)!=1600 or len(seen)!=1600 or pool.prepared!=1728 or pool.logical_vectors!=3392
                            or queue.get('residual_audit_events')!=1600):
                        raise ValueError('Actual incremental actor coverage incomplete')
                    for value in delivered:
                        ref=expected[value['step'],value['layer']]
                        if value['ids']!=ref['ids'] or value['candidate']!=ref['candidate'] or value['fallback_reason']!=ref['fallback_reason']:
                            raise ValueError('Actor delivery changed')
                    atomic_json(marker,{'passed':True,'identity':identity,'request_id':rid,'arm':arm,'events':1600,
                        'serial_sha256':sha_file(folder/'events.jsonl.gz'),'mismatch_events':0,'queue':queue,'at':now()})
                finally:
                    if actor.worker.is_alive():actor.finish()
            actors[rid]=sha_file(marker)
            metric,part=quality(rows,rid,k);request_metrics.append(metric)
            layer_rows.extend(dict(row,arm=arm) for row in part)
            print(json.dumps({'stage':'cpu_klook_accuracy','arm':arm,'requests':len(receipts),'total':50,'id':rid}),flush=True)
        scopes={scope:{name:statistics.mean(v[scope][name] for v in request_metrics)
                       for name in request_metrics[0][scope]} for scope in request_metrics[0]}
        arm_results[arm]={'requests':50,'events':80000,'main_events':78750,'cold_events':1250,
                          'distance':distance,'prediction_k':k,'results':scopes,'request_receipts':receipts}
        actor_results[arm]={'requests':50,'events':80000,'mismatch_events':0,'request_receipts':actors}
        del request,history
    if torch.cuda.is_initialized():raise ValueError('CPU accuracy initialized CUDA')
    from .cpu_overlap_report import _csv
    _csv(out/'quality_by_request_layer.csv',layer_rows)
    result={'passed':True,'identity':identity,'arms':arm_results,'requests':50,'events_per_arm':80000,
        'source_sha256':sha_file(__file__),'native_build':campaign.build_evidence(),
        'wall_seconds':time.monotonic()-started,'cuda_initialized':False,'at':now()}
    atomic_json(out/'summary.json',result)
    atomic_json(campaign.ROOT/'async_replay/complete.json',{'passed':True,'identity':identity,'arms':actor_results,
        'serial_summary_sha256':sha_file(out/'summary.json'),'cuda_initialized':False,
        'scope':'ActualFIFO withCPU-ready inputs; GPU D2H remains real-smoke validation.','at':now()})
    return result
