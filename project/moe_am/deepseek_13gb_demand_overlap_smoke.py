"""One-shot real-model smoke for one current-Gate demand lookahead.

Four frozen cache/predictor arms are replayed on one actual prompt and three
decode forwards. The original model Gate remains authoritative. Prefill never
uses lookahead. This is a heavily instrumented correctness check, not timing.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import (REVISION, budget, check_stage, check_worker_receipt,
                                    validate_config, verify)
from .deepseek_13gb_lru_timing_v4 import (ROOT as PRIOR_ROOT, STAGE as PRIOR_STAGE,
    SMOKE_STAGE as PRIOR_SMOKE_STAGE, POLICIES, SMOKE_REQUEST_ID, STATS,
    cache_stats_delta, checked_trial, schedule, trial_key, validate_sources,
    validate_segmented_prior, validate_prediction_reference)
from .deepseek_13gb_native_smoke_v5 import (ROOT as NATIVE_ROOT, STAGE as NATIVE_STAGE,
    EXPERT_BYTES, TOTAL_LIMIT_BYTES, SampledMemoryGuard, TraceVerifier, nvml_compute_processes,
    validate_cap_probe_prior)
from .cuda_driver_uuid import verify_current_cuda_uuid

ROOT = Path('/opt/moe/data/results/deepseek_13gb_demand_overlap_smoke_v1')
STAGE = 'actual_demand_overlap_smoke'
OVERLAP_RECEIPT = Path('/opt/moe/data/execution/deepseek_demand_overlap_contracts_v1/tests/complete.json')
STEPS = 3
LAYERS = 26
OVERLAP_FIELDS = ('attempts','started','skipped_busy','skipped_victim_busy','skipped_staging_busy',
                  'already_resident_or_inflight','ready_at_use','inflight_at_use')


def validate_job(job):
    if (job.get('stage') != STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve() != ROOT.resolve() or ROOT.is_symlink()
            or job.get('model_revision') != REVISION or not job.get('identity')
            or not job.get('run_config_path')):
        raise ValueError('Expected the dedicated guarded actual-demand smoke')
    return True


def validate_overlap_events(events, *, steps, layer_count=LAYERS):
    if type(steps) is not int or steps < 1 or type(layer_count) is not int or layer_count < 1:
        raise ValueError('Invalid native decode event coverage')
    if not isinstance(events, list): raise ValueError('Overlap events must be a list')
    total = {name:0 for name in OVERLAP_FIELDS}; seen = set()
    for event in events:
        if not isinstance(event, dict): raise ValueError('Invalid overlap event')
        step, layer, values = event.get('step'), event.get('layer'), event.get('stats')
        coord = (step, layer)
        if (type(step) is not int or not 0 <= step < steps or type(layer) is not int
                or not 1 <= layer <= layer_count or coord in seen or not isinstance(values,dict)
                or set(values) != set(OVERLAP_FIELDS)
                or any(type(values[k]) is not int or values[k] < 0 for k in OVERLAP_FIELDS)):
            raise ValueError('Invalid or duplicate native overlap event')
        if (values['started'] != values['ready_at_use']+values['inflight_at_use']
                or values['skipped_busy'] != values['skipped_victim_busy']+values['skipped_staging_busy']
                or values['attempts'] != values['started']+values['skipped_busy']+values['already_resident_or_inflight']):
            raise ValueError('Actual-demand overlap counters do not conserve')
        seen.add(coord)
        for name in OVERLAP_FIELDS: total[name] += values[name]
    if seen != {(step,layer) for step in range(steps) for layer in range(1,layer_count+1)}:
        raise ValueError('Native overlap layer/step coverage incomplete')
    total['events'] = len(events)
    return total


def validate_policy_counts(limit, events, predicted_events, stats_before, stats_after,
                           transport_before, transport_after, *, steps=STEPS):
    if limit not in (0,1) or type(limit) is not int:
        raise ValueError('Only no prediction and LocalFirst one-prefetch are permitted')
    if (type(transport_before) is not int or type(transport_after) is not int
            or transport_before < 0 or transport_after < transport_before):
        raise ValueError('Transport counters are invalid')
    overlap = validate_overlap_events(events, steps=steps)
    delta = cache_stats_delta(stats_before, stats_after)
    if (delta['demand_hits']+delta['demand_misses'] != steps*LAYERS*6
            or overlap['started'] > delta['demand_misses']):
        raise ValueError('Native demand or early actual load count differs')
    if not isinstance(predicted_events, list): raise ValueError('Prediction events must be a list')
    if not limit:
        if predicted_events or delta['prefetch_started'] or delta['prefetch_skipped']:
            raise ValueError('Demand-only arm cannot perform predicted prefetch')
    else:
        seen = set(); starts = skips = 0
        for event in predicted_events:
            if not isinstance(event, dict): raise ValueError('Prediction event is malformed')
            step, layer = event.get('step'), event.get('layer')
            if (type(step) is not int or not 0<=step<steps or type(layer) is not int
                    or not 2<=layer<=26 or (step,layer) in seen):
                raise ValueError('Prediction coordinates differ')
            seen.add((step,layer)); actions = event.get('actions')
            if not isinstance(actions,list) or len(actions)>1:
                raise ValueError('LocalFirst may submit at most one predicted expert')
            for action in actions:
                if (not isinstance(action,dict) or type(action.get('started')) is not bool
                        or type(action.get('expert')) is not int or not 0<=action['expert']<64
                        or action.get('status') not in ('started_not_proven_complete','skipped')
                        or (action['status']=='started_not_proven_complete') != action['started']):
                    raise ValueError('Predicted prefetch action malformed')
                starts += int(action['started']); skips += int(not action['started'])
        if (seen != {(step,layer) for step in range(steps) for layer in range(2,27)}
                or starts != delta['prefetch_started'] or skips != delta['prefetch_skipped']):
            raise ValueError('LocalFirst prediction/prefetch coverage differs')
    if transport_after-transport_before != delta['demand_misses']+delta['prefetch_started']:
        raise ValueError('Actual transfers do not match native demand plus predicted prefetch')
    return {'cache_delta':delta, 'actual_demand_lookahead':overlap,
            'transport_started':transport_after-transport_before}


class ResidualVerifier:
    """Check both native BF16 residual additions at all 27 physical layers."""
    def __init__(self,model,*,steps,observe):
        if type(steps) is not int or steps<1 or not callable(observe):
            raise ValueError('Residual verification requires steps and a guard')
        self.model,self.steps,self.observe=model,steps,observe
        self.step=None;self.current={};self.seen=set();self.handles=[]

    def _save(self,layer,name,value):
        import torch
        if self.step is None:return
        self.observe()
        if (not isinstance(value,torch.Tensor) or value.dtype!=torch.bfloat16
                or tuple(value.shape)!=(1,1,2048)):
            raise ValueError('Native residual component shape/dtype differs')
        key=(self.step,layer,name)
        if key in self.current:raise RuntimeError('Duplicate native residual component')
        self.current[key]=value.detach()

    def _finish(self,layer,output):
        import torch
        if self.step is None:return
        self._save(layer,'out',output)
        prefix=(self.step,layer)
        if prefix in self.seen:raise RuntimeError('Duplicate residual verification')
        values=[self.current.pop((*prefix,name)) for name in ('in','attention','post_attention','ffn','out')]
        inp,attention,post,ffn,out=values
        if (not torch.equal((inp+attention).contiguous().view(torch.int16),post.contiguous().view(torch.int16))
                or not torch.equal((post+ffn).contiguous().view(torch.int16),out.contiguous().view(torch.int16))):
            raise RuntimeError('Native BF16 residual arithmetic differs at '+repr(prefix))
        self.seen.add(prefix);self.observe()

    def __enter__(self):
        from .adapters import hidden_input,tensor_output
        if len(self.model.model.layers)!=27:raise ValueError('Expected all 27 decoder layers')
        try:
            for layer,block in enumerate(self.model.model.layers):
                def pre(_m,args,kwargs,_l=layer):self._save(_l,'in',hidden_input(args,kwargs))
                def attention(_m,_args,out,_l=layer):self._save(_l,'attention',tensor_output(out))
                def norm(_m,args,kwargs,_l=layer):self._save(_l,'post_attention',hidden_input(args,kwargs))
                def ffn(_m,_args,out,_l=layer):self._save(_l,'ffn',tensor_output(out))
                def post(_m,_args,out,_l=layer):self._finish(_l,tensor_output(out))
                self.handles.append(block.register_forward_pre_hook(pre,with_kwargs=True))
                self.handles.append(block.self_attn.register_forward_hook(attention))
                self.handles.append(block.post_attention_layernorm.register_forward_pre_hook(norm,with_kwargs=True))
                self.handles.append(block.mlp.register_forward_hook(ffn))
                self.handles.append(block.register_forward_hook(post))
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,_type,_error,_traceback):
        for handle in self.handles:handle.remove()
        self.handles.clear();self.current.clear()
        return False

    def validate(self):
        if self.current or self.seen!={(step,layer) for step in range(self.steps) for layer in range(27)}:
            raise RuntimeError('Residual arithmetic coverage is incomplete')
        return {'layers':27,'decode_steps':self.steps,'residual_addition_checks':len(self.seen)*2}


def validate_prerequisites(record):
    """Require completed four-arm full timing, native smoke, and CPU contracts."""
    from .deepseek_demand_overlap_tests import NAMES, PROJECT, TEST_COUNT
    inputs=record.get('inputs',{}); prior_path=PRIOR_ROOT/'run_config.json'
    prior=read_json(prior_path);verify(prior,PRIOR_ROOT)
    native_path=NATIVE_ROOT/'run_config.json';native=read_json(native_path);verify(native,NATIVE_ROOT)
    paths=[prior_path,native_path,OVERLAP_RECEIPT]
    for root, stage, identity in ((PRIOR_ROOT,PRIOR_SMOKE_STAGE,prior['identity']),
                                  (PRIOR_ROOT,PRIOR_STAGE,prior['identity']),
                                  (NATIVE_ROOT,NATIVE_STAGE,native['identity'])):
        if not check_stage(root,stage,identity): raise ValueError('Prior committed stage is incomplete: '+stage)
        paths.extend((root/'stages'/(stage+'.json'),check_worker_receipt(root,stage,identity),
                      root/stage/'summary.json'))
    for path in paths:
        if path.is_symlink() or not path.is_file() or inputs.get(str(path))!=sha_file(path):
            raise ValueError('Prior prerequisite is not SHA-bound: '+str(path))
    smoke=read_json(PRIOR_ROOT/PRIOR_SMOKE_STAGE/'summary.json')
    formal=read_json(PRIOR_ROOT/PRIOR_STAGE/'summary.json')
    native_summary=read_json(NATIVE_ROOT/NATIVE_STAGE/'summary.json')
    if (smoke.get('passed') is not True or smoke.get('identity')!=prior['identity']
            or smoke.get('scope_tag')!='short_smoke_not_benchmark' or smoke.get('trial_count')!=4
            or formal.get('passed') is not True or formal.get('identity')!=prior['identity']
            or formal.get('scope_tag')!='formal_full_requests' or formal.get('trial_count')!=80
            or native_summary.get('passed') is not True or native_summary.get('decode_steps')!=3
            or native_summary.get('native_reference_tokens_equal') is not True):
        raise ValueError('Four-arm full timing or native reference is incomplete')
    expected_counts={'attention':81,'ffn':81,'residual':78,'router_logits':78,
                     'expert_weights':78,'expert_ids':78}
    for policy,limit in POLICIES.items():
        job={'request_id':SMOKE_REQUEST_ID,'round':0,'policy':policy}
        trial=checked_trial(PRIOR_ROOT/PRIOR_SMOKE_STAGE/'trials'/trial_key(job),prior['identity'],job)
        if (trial is None or trial.get('native_bitwise_smoke_counts')!=expected_counts
                or (limit and trial.get('old_local_prediction_checks')!=75)):
            raise ValueError('Prior four-arm native/LocalFirst smoke is incomplete')
    trial_rows=formal.get('trials')
    if not isinstance(trial_rows,list) or len(trial_rows)!=80:
        raise ValueError('Prior four-arm trial inventory is incomplete')
    cfg=prior['config']; jobs=[row.get('job') for row in trial_rows]
    # The exact order need not match resume order, but every frozen trial appears once.
    ids=read_json(PRIOR_ROOT/PRIOR_STAGE/'setup.json')['schedule']
    if (len(ids)!=80 or len({trial_key(x) for x in ids})!=80
            or {trial_key(x) for x in jobs}!={trial_key(x) for x in ids}):
        raise ValueError('Prior four-arm trial schedule differs')
    contract=read_json(OVERLAP_RECEIPT)
    if (contract.get('passed') is not True or contract.get('gpu_requested') is not False
            or contract.get('test_count')!=TEST_COUNT or not isinstance(contract.get('source_sha256'),dict)
            or set(contract['source_sha256'])!={str(PROJECT/name) for name in NAMES}):
        raise ValueError('Fixed-image actual-demand overlap CPU contracts are incomplete')
    for name,expected in contract['source_sha256'].items():
        if sha_file(name)!=expected:raise ValueError('Overlap contract source changed: '+name)
    log=Path(contract['attempt'])/'worker.log'
    if log.is_symlink() or sha_file(log)!=contract.get('worker_log_sha256'):
        raise ValueError('Overlap CPU contract log changed')
    return {'four_policy_identity':prior['identity'], 'native_identity':native['identity'],
            'four_policy_summary_sha256':sha_file(PRIOR_ROOT/PRIOR_STAGE/'summary.json'),
            'overlap_cpu_receipt_sha256':sha_file(OVERLAP_RECEIPT)}


def run(job):
    validate_job(job)
    record=read_json(job['run_config_path']);verify(record,ROOT)
    if record.get('identity')!=job['identity']:raise ValueError('Frozen smoke identity differs')
    _,execution,_,_=validate_config(record['config'])
    check_lease(job['lease_path']);budget(32<<20,execution=execution)
    prior=validate_prerequisites(record)
    manifest,rows,metas,ids=validate_sources(record)
    if ids[0]!=SMOKE_REQUEST_ID:raise ValueError('Frozen first smoke request differs')
    validate_segmented_prior(record)
    prediction_prior=validate_prediction_reference(record,SMOKE_REQUEST_ID,manifest)
    cap_prior=validate_cap_probe_prior(record)
    from .cache_transfer_probe import nvml_snapshot,enforce_device_limit
    from .deepseek_13gb_assembly_v2 import (MemoryPlan, configure_allocator_cap, load_fixed_deepseek_cpu,
        move_nonrouted_to_cuda, allocate_expert_cache, CachedExpertForwardContext)
    from .deepseek_13gb_segmented_smoke import adopt_empty_cache
    from .deepseek_13gb_local_prefetch import LocalFirstPrefetch,verify_gatebank_against_native
    from .deepseek_13gb_grouped_prefetch import GroupedPrefetchProxy
    from .deepseek_demand_overlap import demand_overlap_forward
    guard=SampledMemoryGuard(nvml_snapshot,enforce_device_limit,job['lease_path'],
        process_snapshot=nvml_compute_processes,fault_path=ROOT/(STAGE+'_fatal.json')).start()
    try:
        import torch
        from safetensors import safe_open
        from .history_capture_v2 import GateBank,runtime_precision
        from .five_core_live import _records,_prediction_reference
        from .local_cross_layer_index import SharedLocalIndex
        if torch.__version__!='2.11.0+cu130' or torch.version.cuda!='13.0':
            raise ValueError('Pinned Torch/CUDA runtime differs')
        if runtime_precision()!=metas[SMOKE_REQUEST_ID]['identity']['binding']['precision']:
            raise ValueError('Precision differs from saved reference')
        plan=MemoryPlan(fixed_nonrouted_bytes=3_000_000_000,per_expert_bytes=EXPERT_BYTES,expert_slots=320,
            pinned_staging_slots=2,external_context_reserve=2_000_000_000,kv_reserve=900_000_000,
            workspace_reserve=800_000_000,prediction_reserve=300_000_000,allocator_slack=400_000_000,
            total_gpu_limit=TOTAL_LIMIT_BYTES)
        guard();cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,
            expected_torch_git=cap_prior['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
        if cap.physical_bytes!=cap_prior['device_total_bytes'] or binding['cuda_uuid']!=cap_prior['cuda_uuid']:
            raise ValueError('GPU identity differs from allocator probe')
        torch.cuda.reset_peak_memory_stats(0);torch.manual_seed(17);guard()
        model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,
                                                              plan=plan,allocator_receipt=cap)
        move=move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
        history=_records(manifest,'local_first',PRIOR_ROOT.parent/'deepseek_five_core_comparison_v1')
        source=next(item for item in history if item['id']==SMOKE_REQUEST_ID)
        gatebank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
        gate_audit=verify_gatebank_against_native(model,gatebank,observe=guard)
        index=SharedLocalIndex(history,gatebank,lease_path=job['lease_path'])
        item=next(item for item in manifest['traces'] if item['id']==SMOKE_REQUEST_ID)
        with safe_open(item['trace_path'],framework='pt',device='cpu') as handle:
            names=('a','ffn','router_residual','router_logits','expert_weights','expert_ids',
                   'decode_steps','input_token_ids','next_token_ids')
            if not set(names)<=set(handle.keys()):raise ValueError('Frozen native trace is incomplete')
            reference={name:handle.get_tensor(name)[:STEPS].contiguous() for name in names}
        expected=metas[SMOKE_REQUEST_ID]['generated_token_ids']; row=rows[SMOKE_REQUEST_ID]
        if (reference['decode_steps'].tolist()!=list(range(STEPS))
                or reference['input_token_ids'].tolist()!=expected[:STEPS]
                or reference['next_token_ids'].tolist()!=expected[1:STEPS+1]):
            raise ValueError('Frozen decode coordinates differ')
        trials=[]
        for policy,limit in POLICIES.items():
            guard();check_lease(job['lease_path'])
            predictor=index.for_request(source,capacity=64) if limit else None
            comparison=(_prediction_reference(PRIOR_ROOT.parent/'deepseek_five_core_comparison_v1',
                         SMOKE_REQUEST_ID,'local_first',maximum=STEPS) if limit else None)
            cache,allocation=allocate_expert_cache(model,layout,'cuda:0',plan=plan,
                allocator_receipt=cap,move_receipt=move,observe=guard)
            if policy.startswith('segmented192'):
                base=cache;cache=adopt_empty_cache(base,observe=guard);del base
            if cache._by_key:raise RuntimeError('Smoke prefill must start with a cold cache')
            observer=LocalFirstPrefetch(predictor,GroupedPrefetchProxy(cache),limit=limit,
                                         observe=guard,check_prediction=comparison).attach(model)
            events=[];predicted=[];outputs=[];prefill_calls=0;started=time.perf_counter_ns()
            def completed(layer,values):
                if observer.step is None:raise RuntimeError('Lookahead callback fired during prefill')
                events.append({'step':observer.step,'layer':layer,'stats':values})
            def runner(experts,layer,hidden,actual_ids,actual_weights,real_cache):
                nonlocal prefill_calls
                decode=observer.step is not None
                if not decode:prefill_calls+=1
                return demand_overlap_forward(experts,layer,hidden,actual_ids,actual_weights,
                                               real_cache,decode=decode,on_complete=completed)
            try:
                with torch.inference_mode(),CachedExpertForwardContext(model,cache,layout=layout,runner=runner):
                    with TraceVerifier(model,reference,decode_steps=STEPS,observe=guard) as verifier, \
                            ResidualVerifier(model,steps=STEPS,observe=guard) as residual_verifier:
                        tokens=tokenizer.encode(row['prompt'],add_special_tokens=True,truncation=False)
                        if tokens!=metas[SMOKE_REQUEST_ID]['input_ids']:
                            raise ValueError('Tokenizer does not reproduce frozen input IDs')
                        inp=torch.tensor([tokens],dtype=torch.long,device='cuda:0');mask=torch.ones_like(inp)
                        output=model(input_ids=inp,attention_mask=mask,use_cache=True);past=output.past_key_values
                        first=int(output.logits[:,-1,:].argmax(dim=-1).item())
                        if first!=expected[0]:raise ValueError('Prefill token differs from native reference')
                        outputs.append(first)
                        if prefill_calls!=LAYERS or events:
                            raise RuntimeError('Lookahead must remain off for all prefill MoE layers')
                        stats_before=dict(cache.stats);transport_before=cache.transport.started
                        for step in range(STEPS):
                            guard();observer.begin_decode(step);verifier.step=step;residual_verifier.step=step
                            inp=torch.tensor([[outputs[-1]]],dtype=torch.long,device='cuda:0')
                            mask=torch.ones((1,len(tokens)+step+1),dtype=torch.long,device='cuda:0')
                            output=model(input_ids=inp,attention_mask=mask,past_key_values=past,use_cache=True)
                            past=output.past_key_values
                            selected=int(output.logits[:,-1,:].argmax(dim=-1).item())
                            if selected!=expected[step+1]:raise ValueError('Real generated token differs')
                            outputs.append(selected);predicted.extend(observer.finish_decode())
                        verifier.step=None;residual_verifier.step=None
                        counts=verifier.validate();residual_counts=residual_verifier.validate()
                        if policy.startswith('segmented192'):cache.assert_consistent()
                        stats_after=dict(cache.stats);transport_after=cache.transport.started
                        accounting=validate_policy_counts(limit,events,predicted,stats_before,stats_after,
                                                          transport_before,transport_after,steps=STEPS)
                        if accounting['actual_demand_lookahead']['started']<1:
                            raise RuntimeError('Actual demand lookahead was never exercised')
                        if comparison is not None and len(comparison.seen)!=STEPS*25:
                            raise RuntimeError('LocalFirst old-event checks are incomplete')
                torch.cuda.synchronize();guard()
                if outputs!=expected[:STEPS+1]:raise ValueError('Output token sequence differs')
                trials.append({'policy':policy,'cold_before_prefill':True,'prefill_moe_calls':prefill_calls,
                    'generated_token_ids':outputs,'native_bitwise_counts':counts,
                    'native_residual_arithmetic':residual_counts,
                    'old_local_prediction_checks':None if comparison is None else len(comparison.seen),
                    'old_local_events_sha256':None if comparison is None else comparison.events_sha256,
                    'diagnostic_wall_ns':time.perf_counter_ns()-started,'cache_allocation':allocation,
                    'stats_before_decode':stats_before,'stats_after_decode':stats_after,
                    'accounting':accounting,'overlap_events':events,'predicted_events':predicted})
            finally:
                observer.detach()
            del cache,predictor,comparison,observer,inp,mask,output,past,verifier,residual_verifier
        peaks={'allocated_bytes':int(torch.cuda.max_memory_allocated(0)),
               'reserved_bytes':int(torch.cuda.max_memory_reserved(0)),
               'allocated_current_bytes':int(torch.cuda.memory_allocated(0)),
               'reserved_current_bytes':int(torch.cuda.memory_reserved(0))}
        if peaks['reserved_bytes']>cap.stored_limit_bytes:
            raise RuntimeError('Allocator peak exceeds checked stored cap')
        guard();sampled=guard.stop()
        summary_path=ROOT/STAGE/'summary.json'
        atomic_json(summary_path,{'passed':True,'identity':job['identity'],'completed_at':now(),
            'request_id':SMOKE_REQUEST_ID,'policies':trials,'prerequisites':prior,
            'prediction_prior':prediction_prior,'model_proof':proof,'gatebank_audit':gate_audit,
            'cuda_nvml_device_binding':binding,'allocator_cap':vars(cap),'memory_plan':vars(plan),
            'torch_peaks':peaks,'sampled_memory':sampled,
            'timing_scope':'Heavy verification; diagnostic only, no latency conclusion',
            'accounting_scope':'Earlier actual demand is a logical miss; speculative LocalFirst prefetch is separate',
            'memory_scope':'13e9 target; finite-rate device-wide sampling is not a hard process limit'})
        check_lease(job['lease_path']);budget(1<<20,execution=execution)
        atomic_json(ROOT/'receipts'/(STAGE+'.json'),{'passed':True,'stage':STAGE,
            'identity':job['identity'],'completed_at':now(),
            'outputs':{str(summary_path.relative_to(ROOT)):sha_file(summary_path)}})
    finally:
        guard.stop_event.set()
        if guard.thread is not None:guard.thread.join(timeout=10)
        if guard.watchdog is not None:guard.watchdog.join(timeout=10)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
