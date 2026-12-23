"""Guarded serial real-model checks and request latency for noextra variants."""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from .common import BusinessBusy,atomic_json,check_lease,digest,read_json,sha_file
from .full_trace_precheck import OLD,NEW,LIMIT
from .history_common import MODEL_PATH,MODEL_REVISION
from .history_v2_budget import v2_budget
from . import local_cross_layer_request as previous

ROOT=Path('/opt/moe/data/results/local_cross_layer_noextra_v1')


class LeanObserver(previous.SerialObserver):
    """Same event boundaries, with validation hooks retained in audit mode."""
    def attention(self,layer):
        if self.expected_trace is not None:return super().attention(layer)
        def hook(module,args,output):
            if self.phase=='decode':self.predictor.reveal('a',layer,self.tensor_output(output).detach())
        return hook
    def norm(self,layer):
        if self.expected_trace is not None:return super().norm(layer)
        def hook(module,args,kwargs):
            if self.phase!='decode':return
            target=layer+1;z=self.hidden_input(args,kwargs).detach();self.z[target]=z
            self.predictor.first(target,z)
            self.ready[target]=1;self.prediction_count+=1
        return hook
    def moe(self,layer):
        if self.expected_trace is not None:return super().moe(layer)
        def hook(module,args,output):
            if self.phase!='decode':return
            value=self.tensor_output(output).detach()
            self.predictor.reveal('m',layer,value)
            if 1<=layer<=25:
                target=layer+1;z=self.z.pop(target)
                self.predictor.correct(target,z,value)
                if self.ready.get(target)!=1:raise RuntimeError('Correction preceded first prediction')
                self.ready[target]=2;self.prediction_count+=1
        return hook


class LiveAuditPredictor:
    """Compare live serial predictions with independently recorded A events."""
    def __init__(self,inner,path):
        self.inner=inner;self.stream=gzip.open(path,'rt',encoding='utf-8')
        self.event=None;self.checked=0;self.step=None
    def begin_token(self,step):self.step=step;return self.inner.begin_token(step)
    def reveal(self,*args):return self.inner.reveal(*args)
    def finish_token(self):return self.inner.finish_token()
    def _check(self,layer,stage,result):
        from .noextra_equivalence import _tensor_hash
        if stage=='first':
            line=self.stream.readline()
            if not line:raise ValueError('Live A event reference ended early')
            self.event=json.loads(line)
            if (self.event['decode_step'],self.event['target_layer'])!=(self.step,layer):
                raise ValueError('Live A event coordinates changed')
        event=self.event;want=event['stages'][stage]['old_local'];audit=event['audit'][stage]
        if (result['candidate']!=want['candidate'] or result['fallback_reason']!=want['fallback_reason'] or
            result['raw_candidates']!=want['raw_candidates'] or result['valid_candidates']!=want['valid_candidates'] or
            set(result['ids'])!=set(want['predicted_experts']) or
            _tensor_hash(result['state'])!=audit['A_state_sha256'] or
            _tensor_hash(result['selected_a'])!=audit['A_selected_a_sha256'] or
            _tensor_hash(result['selected_m'])!=audit['A_selected_m_sha256']):
            raise ValueError(f'Live prediction differs from A at step={self.step}, layer={layer}, stage={stage}')
        self.checked+=1
        return result
    def first(self,layer,z):return self._check(layer,'first',self.inner.first(layer,z))
    def correct(self,layer,z,m):return self._check(layer,'corrected',self.inner.correct(layer,z,m))
    def close(self):
        try:
            if self.stream.readline():raise ValueError('Unused live A event reference')
        finally:self.stream.close()


def _trial(*args,lean=False,**kwargs):
    # This is a single serial worker; restore the frozen A observer after each
    # trial, including when a trial fails. No model/gate hook is mutated.
    original=previous.SerialObserver
    try:
        if lean:previous.SerialObserver=LeanObserver
        return previous._trial(*args,**kwargs)
    finally:previous.SerialObserver=original


def _csv(path,rows):
    tmp=path.with_name('.'+path.name+'.partial')
    with tmp.open('w',newline='',encoding='utf-8') as stream:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(stream,fieldnames=keys);w.writeheader();w.writerows(rows)
        stream.flush();os.fsync(stream.fileno())
    tmp.replace(path)


def _memory():
    from .noextra_measure import memory_snapshot
    return memory_snapshot()


def _identity(job,pre,version,enabled):
    from . import noextra_candidates
    return digest({'mode':job['mode'],'version':version,'enabled':list(enabled),
       'trial_set':job.get('trial_set','primary'),
       'previous_version':job.get('previous_version') if job['mode']=='step' else None,
       'previous_enabled':job.get('previous_enabled') if job['mode']=='step' else None,
       'model_revision':MODEL_REVISION,'source_requests_sha':pre['requests_sha256'],
       'inputs_sha':sha_file(ROOT/'inputs/gsm8k_50.jsonl'),
       'source_sha':sha_file(__file__),'candidate_sha':sha_file(noextra_candidates.__file__),
       'a_source_sha':sha_file(Path(previous.__file__))})


def _require_completion(folder,identity,version,enabled,ids,methods,rounds,kind):
    """Validate complete per-request atomic groups, including live evidence."""
    folder=Path(folder);value=read_json(folder/'complete.json')
    if (not value.get('passed') or value.get('identity')!=identity or value.get('version')!=version or
        value.get('enabled')!=list(enabled) or value.get('mode')!=kind or value.get('request_ids')!=list(ids) or
        value.get('rounds')!=rounds or value.get('methods')!=list(methods) or
        value.get('requests')!=len(ids) or value.get('full_token_ids_equal') is not True or
        value.get('trials')!=len(ids)*len(methods)*rounds):
        raise ValueError('Request completion identity or coverage differs')
    inventory=value.get('trials_sha256');groups=value.get('group_receipts_sha256')
    if (not isinstance(inventory,dict) or len(inventory)!=len(ids)*len(methods)*rounds or
        not isinstance(groups,dict) or len(groups)!=len(ids) or
        sha_file(folder/'request_latency.csv')!=value.get('latency_sha256')):
        raise ValueError('Request completion output inventory incomplete')
    seen=set();covered=set()
    for group_name,group_sha in groups.items():
        if Path(group_name).name!=group_name:raise ValueError('Unsafe group receipt path')
        path=folder/'groups'/group_name
        if sha_file(path)!=group_sha:raise ValueError('Group receipt changed')
        group=read_json(path);rid=group.get('request_id');session=group.get('session')
        if (not group.get('passed') or group.get('identity')!=identity or rid not in ids or rid in covered or
            not isinstance(session,str) or not session):
            raise ValueError('Bad or repeated request group')
        covered.add(rid);items=group.get('trials_sha256')
        if not isinstance(items,dict) or len(items)!=len(methods)*rounds:raise ValueError('Incomplete request group')
        for name,wanted in items.items():
            if Path(name).name!=name or inventory.get(name)!=wanted:raise ValueError('Group inventory differs')
            p=folder/'trials'/name
            if sha_file(p)!=wanted:raise ValueError('Trial receipt changed')
            trial=read_json(p);key=(rid,trial.get('method'),trial.get('round'))
            if (key in seen or key[1] not in methods or key[2] not in range(rounds) or
                not trial.get('passed') or trial.get('identity')!=identity or trial.get('request_id')!=rid or
                trial.get('session')!=session):raise ValueError('Duplicate or mismatched trial')
            seen.add(key)
            n=trial.get('real_decode_forwards',0)
            if kind=='verify' and (n<=0 or trial.get('live_prediction_events_verified')!=n*25*2):
                raise ValueError('Live prediction event evidence incomplete')
            if kind=='smoke':
                counts=trial.get('bitwise_native_smoke_checks')
                expected={k:n*(27 if k in ('a','ffn') else 26) for k in ('a','ffn','residual','logits','weights','ids')}
                if n<=0 or counts!=expected:raise ValueError('Native bitwise smoke evidence incomplete')
    if covered!=set(ids) or len(seen)!=len(ids)*len(methods)*rounds:
        raise ValueError('Request completion coordinates missing')
    return value


def run(job):
    import gc
    import torch
    from .history_capture_v2 import GateBank,validate_architecture,runtime_precision
    from .history_live_b import _device_map,_load_records
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_cross_layer_index import SharedLocalIndex
    from .noextra_candidates import candidate_for_request

    root=Path(job['output_dir']).resolve();mode=job['mode'];version=job.get('version','A')
    enabled=tuple(job.get('enabled', []))
    if (root!=ROOT.resolve() or Path(job['source_dir']).resolve()!=OLD.resolve() or
        Path(job['model_path']).resolve()!=MODEL_PATH.resolve() or job.get('revision')!=MODEL_REVISION or
        job.get('seed')!=17 or job.get('result_limit_bytes')!=LIMIT or mode not in ('smoke','verify','run','step')):
        raise ValueError('Wrong guarded request identity')
    check_lease(job['lease_path']);v2_budget(32<<20,limit_bytes=LIMIT)
    audit=read_json(root/'audit.json');inputs_receipt=read_json(root/'inputs/complete.json')
    inputs_path=root/'inputs/gsm8k_50.jsonl';pre=read_json(job['precheck_path'])
    if (not audit.get('passed') or not inputs_receipt.get('passed') or
        inputs_receipt.get('inputs_sha256')!=sha_file(inputs_path) or not pre.get('passed') or
        sha_file(job['precheck_path'])!=audit['precheck_sha256']):raise ValueError('Input audit not valid')
    if mode in ('smoke','run','step') and version!='A':
        eq=read_json(root/'equivalence'/version/'full'/'complete.json')
        if not eq.get('passed') or eq.get('requests')!=50:raise ValueError('Candidate full equivalence absent')
        if list(enabled)!=eq.get('enabled'):raise ValueError('Enabled changes differ from equivalence')
        verify_path=root/'request'/version/'verify'/'complete.json'
        _require_completion(verify_path.parent,_identity(dict(job,mode='verify',trial_set='primary'),pre,version,enabled),version,enabled,
                            sorted(x['id'] for x in pre['traces']),('final',),1,'verify')
    if mode=='verify' and version!='A':
        eq=read_json(root/'equivalence'/version/'full'/'complete.json')
        if not eq.get('passed') or eq.get('requests')!=50 or eq.get('enabled')!=list(enabled):
            raise ValueError('Matching 50-request candidate equivalence required')
    if mode in ('run','step'):
        _require_completion(root/'request'/version/'smoke',_identity(dict(job,mode='smoke',trial_set='primary'),pre,version,enabled),
                            version,enabled,pre['timing_request_ids'][:1],('A','final'),1,'smoke')
        selection=read_json(root/'eligible'/f'{version}.json')
        if not selection.get('passed') or selection.get('version')!=version or selection.get('enabled')!=list(enabled):
            raise ValueError('A checked, matching selection receipt is required')
        required={f'equivalence/{version}/full/complete.json',f'accuracy/{version}/complete.json'}
        memory_rel=selection.get('memory_comparison_rel',f'memory/{version}/comparison.complete.json')
        allowed_memory={f'memory/{version}/comparison.complete.json',f'memory/{version}/repeat1/comparison.complete.json'}
        if version!='A' and memory_rel not in allowed_memory:raise ValueError('Invalid memory comparison path')
        if version!='A':required|={f'request/{version}/verify/complete.json',memory_rel,f'benchmark/A-{version}/complete.json'}
        if not required.issubset(selection.get('evidence_sha256',{})):
            raise ValueError('Selection evidence inventory incomplete')
        for rel,expected in selection.get('evidence_sha256',{}).items():
            path=(root/rel).resolve()
            if not path.is_relative_to(root) or sha_file(path)!=expected:raise ValueError('Selection evidence changed')
        if version!='A':
            mem=read_json(root/memory_rel)
            if not mem.get('passed') or not mem.get('comparison_passed'):
                raise ValueError('Candidate memory acceptance did not pass')
    previous_version=job.get('previous_version');previous_enabled=job.get('previous_enabled')
    if mode=='step':
        if previous_version not in ('B','C','D') or not isinstance(previous_enabled,list):
            raise ValueError('Incremental comparison requires the previously accepted candidate')
        previous_decision=read_json(root/'decisions'/f'{previous_version}.json')
        if previous_decision.get('status')!='accepted' or previous_decision.get('enabled')!=previous_enabled:
            raise ValueError('Previous candidate was not independently accepted')
    inputs={r['id']:r['prompt'] for r in previous._load_rows(inputs_path)}
    start=time.perf_counter();records,metas,timing_ids=_load_records(job,pre);disk_seconds=time.perf_counter()-start
    byid={str(r['id']):r for r in records}
    if set(byid)!=set(inputs):raise ValueError('Recovered prompts differ from original requests')
    trial_set=job.get('trial_set','primary')
    if trial_set not in ('primary','repeat1') or (mode!='run' and trial_set!='primary'):
        raise ValueError('Unsupported request trial set')
    ident=_identity(job,pre,version,enabled)
    folder=root/'request'/version/(mode if trial_set=='primary' else mode+'_'+trial_set)
    folder.mkdir(parents=True,exist_ok=True);(folder/'trials').mkdir(exist_ok=True);(folder/'groups').mkdir(exist_ok=True)
    complete=folder/'complete.json'
    if complete.is_file():
        done=read_json(complete)
        if not done.get('passed') or done.get('identity')!=ident:raise ValueError('Existing request receipt differs')
        for name,h in done['trials_sha256'].items():
            if sha_file(folder/'trials'/name)!=h:raise ValueError('Trial receipt changed')
        for name,h in done.get('group_receipts_sha256',{}).items():
            if sha_file(folder/'groups'/name)!=h:raise ValueError('Request group receipt changed')
        if sha_file(folder/'request_latency.csv')!=done.get('latency_sha256'):
            raise ValueError('Request latency output changed')
        return done
    calibration=read_json(OLD/'route_replay_audit.json')
    if calibration.get('precision')!=runtime_precision():raise ValueError('Runtime precision differs from native audit')
    t=time.perf_counter();model,tokenizer,loading,proof=load_native(job);load_seconds=time.perf_counter()-t
    if proof!=pre['model_proof']:raise ValueError('Model proof differs from original')
    actual_devices=_device_map(model)
    prior_setup=read_json(Path('/opt/moe/data/results/local_cross_layer_optimized_v1/request/run/setup.json'))
    wanted=prior_setup['actual_parameter_device_counts']['parameter_elements_by_device']
    if actual_devices.get('parameter_elements_by_device')!=wanted:
        raise ValueError('Actual model parameter residency differs from A')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    t=time.perf_counter();shared=SharedLocalIndex(records,bank,lease_path=job['lease_path']);build_seconds=time.perf_counter()-t
    atomic_json(folder/'setup.json',{'passed':True,'identity':ident,'model_load_seconds':load_seconds,
        'trace_load_seconds':disk_seconds,'index_build_seconds':build_seconds,'model_devices':actual_devices,
        'runtime_precision':runtime_precision(),
        'bf16_reduced_precision_reduction':getattr(torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction',None),
        'fp16_reduced_precision_reduction':getattr(torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction',None),
        'gpu_model_memory':_memory(),'execution':'serial','consumer':'cpu'})
    selected=sorted(byid) if mode=='verify' else timing_ids[:1] if mode=='smoke' else timing_ids
    rounds=4 if mode in ('run','step') else 1
    methods=(('pure','baseline','A','final') if mode=='run' else ('previous','final') if mode=='step'
             else ('A','final') if mode=='smoke' else ('final',))
    def predictor_for(m,row):
        if m not in ('A','previous','final'):return None
        candidate_version='A' if m=='A' else previous_version if m=='previous' else version
        flags=[] if m=='A' else previous_enabled if m=='previous' else enabled
        return candidate_for_request(shared,row,version=candidate_version,capacity=64,enabled=flags)
    def is_lean(m):return ('C' in previous_enabled if m=='previous' else 'C' in enabled if m=='final' else False)
    paths=[];groups={};session=uuid.uuid4().hex
    for rid in selected:
        row=byid[rid];meta=metas[rid];prompt=inputs[rid]
        group_key=hashlib.sha256(rid.encode()).hexdigest()[:24];group_path=folder/'groups'/(group_key+'.json')
        if group_path.exists():
            group=read_json(group_path)
            if (not group.get('passed') or group.get('identity')!=ident or group.get('request_id')!=rid or
                len(group.get('trials_sha256',{}))!=rounds*len(methods)):
                raise ValueError('Committed request group differs')
            group_paths=[];coordinates=set()
            for name,h in group['trials_sha256'].items():
                path=folder/'trials'/name
                if Path(name).name!=name or sha_file(path)!=h:raise ValueError('Group trial changed')
                item=read_json(path);coordinates.add((item.get('method'),item.get('round')))
                if item.get('identity')!=ident or item.get('request_id')!=rid or item.get('session')!=group['session']:
                    raise ValueError('Trial session or request identity differs')
                group_paths.append(path)
            if coordinates!={(m,r) for m in methods for r in range(rounds)}:
                raise ValueError('Group method/round coverage differs')
            paths.extend(group_paths);groups[group_path.name]=sha_file(group_path);continue
        group_paths=[]
        if mode in ('run','step'):
            for m in methods:
                check_lease(job['lease_path'])
                pred=predictor_for(m,row)
                _trial(model,tokenizer,spec,modules,bank,pred,row,prompt,meta,
                       'optimized_local' if pred is not None else m,job['lease_path'],9,
                       lean=is_lean(m))
                del pred;gc.collect()
        for round_id in range(rounds):
            offset=round_id%len(methods);order=methods[offset:]+methods[:offset]
            for m in order:
                check_lease(job['lease_path']);key=hashlib.sha256(f'{rid}\0{m}\0{round_id}'.encode()).hexdigest()[:24]
                # Uncommitted older sessions are retained for audit but cannot
                # contribute to a new request's paired timing group.
                path=folder/'trials'/(key+'_'+session+'.json')
                v2_budget(2<<20,limit_bytes=LIMIT);before=_memory()
                pred=predictor_for(m,row)
                audit_pred=None
                if mode=='verify' and m=='final':
                    from .history_full_accuracy import _folder
                    index=sorted(byid).index(rid)
                    event_dir=root/'equivalence/A/full/requests'/_folder(index,rid)
                    event_receipt=read_json(event_dir/'complete.json');event_path=event_dir/'events.jsonl.gz'
                    a_complete=read_json(root/'equivalence/A/full/complete.json')
                    if (not a_complete.get('passed') or a_complete.get('requests')!=50 or
                        a_complete.get('request_receipts',{}).get(event_dir.name)!=sha_file(event_dir/'complete.json') or
                        not event_receipt.get('passed') or event_receipt.get('request_id')!=rid or
                        sha_file(event_path)!=event_receipt.get('events_sha256')):
                        raise ValueError('Live A reference receipt differs')
                    audit_pred=LiveAuditPredictor(pred,event_path);pred=audit_pred
                after_index=_memory();torch.cuda.reset_peak_memory_stats(0)
                result,count=_trial(model,tokenizer,spec,modules,bank,pred,row,prompt,meta,
                    'optimized_local' if pred is not None else m,job['lease_path'],9 if mode=='smoke' else 65,
                    verify_inputs=(mode=='smoke'),lean=is_lean(m))
                if audit_pred is not None:
                    audit_pred.close()
                    if audit_pred.checked!=(len(result['generated_token_ids'])-1)*25*2:
                        raise ValueError('Live prediction audit did not cover all events')
                peak={'allocated_bytes':torch.cuda.max_memory_allocated(0),'reserved_bytes':torch.cuda.max_memory_reserved(0)}
                del pred;gc.collect();after=_memory()
                result.update(identity=ident,passed=True,method=m,version=version,round=round_id,
                    session=session,
                    prediction_event_count=count,memory_before=before,memory_after_index=after_index,
                    memory_after=after,gpu_peak=peak,
                    live_prediction_events_verified=audit_pred.checked if audit_pred is not None else None)
                check_lease(job['lease_path']);atomic_json(path,result);group_paths.append(path)
        if len(group_paths)!=rounds*len(methods):raise ValueError('Incomplete request group')
        group={'passed':True,'identity':ident,'request_id':rid,'session':session,
               'trials_sha256':{p.name:sha_file(p) for p in group_paths}}
        check_lease(job['lease_path']);atomic_json(group_path,group)
        paths.extend(group_paths);groups[group_path.name]=sha_file(group_path)
        print(json.dumps({'phase':'request_'+mode,'version':version,'request_id':rid}),flush=True)
    if len(paths)!=len(selected)*rounds*len(methods):raise ValueError('Incomplete request trial inventory')
    rows=[read_json(p) for p in paths];_csv(folder/'request_latency.csv',rows)
    result={'passed':True,'identity':ident,'version':version,'enabled':list(enabled),'mode':mode,
        'requests':len(selected),'rounds':rounds,'trials':len(paths),'request_ids':selected,
        'methods':list(methods),'full_token_ids_equal':True,'latency_sha256':sha_file(folder/'request_latency.csv'),
        'trials_sha256':{p.name:sha_file(p) for p in paths},'group_receipts_sha256':groups,
        'incomplete_sessions_excluded':True,'trial_set':trial_set,
        'previous_version':previous_version if mode=='step' else None,
        'previous_enabled':previous_enabled if mode=='step' else None}
    check_lease(job['lease_path']);atomic_json(complete,result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
    try: print(json.dumps(run(read_json(a.job)),ensure_ascii=False))
    except BusinessBusy: raise SystemExit(75)


if __name__=='__main__':main()
