"""Bounded CPU evidence for optional compact query preparation.

No real generation or GPU operation. The original full50 history is shared;
only receipts and SHA chains are saved, never another set of trace vectors.
"""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import resource
import statistics
import time
import unittest

from .common import atomic_json,check_lease,now,sha_file


def require(value,message):
    if not value:raise ValueError(message)


def _write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def _project_records(records,gate,module,lease):
    import torch
    from .five_core_evaluation import load_request_record
    counts=Counter();chain=hashlib.sha256();inputs={}
    for descriptor in sorted(records,key=lambda r:r['id']):
        check_lease(lease);current=load_request_record(descriptor)
        require(current['a'].dtype==current['ffn'].dtype==torch.bfloat16,'Raw branch dtype differs')
        for key in ('trace_file','sidecar_file'):
            inputs[current[key]]=sha_file(current[key])
        for step in range(descriptor['n_decode']):
            for layer in range(1,27):
                a=current['a'][step,layer-1]
                m=current['embeddings'][step] if layer==1 else current['ffn'][step,layer-2]
                gamma,weight=gate.layers[layer]
                reference=module.project_reference(a,m,gamma,weight)
                candidate=module.project_compact(a,m,gamma,weight)
                require(torch.equal(reference.view(torch.int32),candidate.view(torch.int32)),
                    f'Projection FP32 bit mismatch: {descriptor["id"]}/{step}/{layer}')
                chain.update(reference.numpy().tobytes())
                counts['source0' if layer==1 else 'targets2_26']+=1
        del current
        print(json.dumps(dict(stage='compact_projection_bits',request_id=descriptor['id'],
            targets2_26=counts['targets2_26'],source0=counts['source0'])),flush=True)
    require(dict(counts)==dict(source0=3200,targets2_26=80000),'Projection event coverage differs')
    return dict(passed=True,requests=50,counts=dict(counts),fp32_output_sha256=chain.hexdigest(),inputs=inputs)


def _profile(cases,module,lease):
    """Actual CPU operators/allocations separate from steady timing."""
    import torch
    records={}
    for name,method in (('reference',module.project_reference),('compact',module.project_compact)):
        check_lease(lease)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                profile_memory=True,record_shapes=True) as profiler:
            for case in cases[:32]:result=method(*case)
            del result
        rows=[]
        for event in profiler.key_averages():
            rows.append(dict(operator=event.key,calls=event.count,
                cpu_total_us=event.cpu_time_total,cpu_self_us=event.self_cpu_time_total,
                self_cpu_memory_bytes=event.self_cpu_memory_usage,
                cpu_memory_bytes=event.cpu_memory_usage))
        records[name]=rows
    return dict(passed=True,scope='Independent32-projection CPU profiling; not steady predictor/model time',
        projections_per_variant=32,operators=records,cuda_initialized=torch.cuda.is_initialized())


def _quiet(cases,module,lease):
    from .prefetch_multihop_report import paired_interval,quantile
    for method in (module.project_reference,module.project_compact):
        for case in cases[:200]:result=method(*case)
    rows=[]
    for repeat in range(10):
        for name in (('reference','compact') if repeat%2==0 else ('compact','reference')):
            check_lease(lease);method=getattr(module,'project_'+name)
            start=time.perf_counter_ns()
            for case in cases:result=method(*case)
            elapsed=time.perf_counter_ns()-start
            require(result.shape==(2,64),'Query projection geometry changed')
            rows.append(dict(round=repeat,method=name,events=len(cases),wall_ms=elapsed/1e6,
                             amortized_projection_us=elapsed/len(cases)/1000))
    lookup={(r['round'],r['method']):r for r in rows}
    differences=[lookup[i,'compact']['amortized_projection_us']-lookup[i,'reference']['amortized_projection_us']
                 for i in range(10)]
    mean,low,high=paired_interval(differences)
    summary={name:dict(mean_us=statistics.mean(r['amortized_projection_us'] for r in rows if r['method']==name),
        p50_round_amortized_us=quantile([r['amortized_projection_us'] for r in rows if r['method']==name],.5),
        p95_round_amortized_us=quantile([r['amortized_projection_us'] for r in rows if r['method']==name],.95))
             for name in ('reference','compact')}
    return rows,dict(passed=True,summary=summary,paired_compact_minus_reference_us=mean,
        paired_95_low_us=low,paired_95_high_us=high,rounds=10,events_per_variant_round=len(cases),
        warmup_events_each=200,benefit_supported=high<0,
        scope='Projection preparation plus same ATen linear; amortized serial CPU cost, not individual predictor or model latency')


def _event_comparison(value,want,lead,ranked_route=None):
    from .five_core_evaluation import _tensor_sha
    require(value['candidate']==want['candidate'] and value['fallback_reason']==want['fallback_reason']
        and _tensor_sha(value['state'])==want['predicted_state_sha256']
        and set(value['ids'])==set(want['predicted_experts']),
        'Compact matcher changed candidate/fallback/BF16 state or Top6')
    if lead>=2:
        require(list(value['ids'])==want['predicted_experts']
            and value['intermediate_candidate']==want['intermediate_candidate']
            and value['intermediate_fallback_reason']==want['intermediate_fallback_reason']
            and list(value['hop_records'])==want['hops']
            and value['failed_hop']==want['failed_hop'],'Multi-hop lookup/ranked IDs changed')
        require([_tensor_sha(v) for v in value['intermediate_states']]+[_tensor_sha(value['state'])]
            ==want['hop_state_sha256'],'An intermediate BF16 state changed')
    else:
        require(list(value['ids'])==list(ranked_route),'Ranked CPU Gate output changed')


def _full_equivalence(records,gate,module,lease,root,reference=None):
    """One new matcher pass; baseline candidates/states come from sealed logs."""
    import torch
    from .cpu_klook_core import history_type
    from .first_layer_prefetch_core import FirstLayerHistory
    from .five_core_evaluation import load_request_record,_tensor_sha
    from .gamma_async_cpu_index import CpuGammaGate
    from .oneahead_top3_policy import load as ranked_load
    from .prefetch_multihop_core import MultiHopHistory
    from .prefetch_multihop_quality import replay_token
    from .prefetch_multihop_bench import prediction_reference
    reference=reference or (lambda lead,rid:prediction_reference(f'd{lead}k4',rid))
    base=history_type(1,6,native_module=module)(records,CpuGammaGate(gate),lease_path=lease)
    first=FirstLayerHistory(base)
    ranked_old=ranked_load().Matcher(*base.numpy_blas,6)
    # The old ranked route uses only existing parameter tensors; no history
    # bank, projected table or extra FP32 parameter copy is built.
    for layer in base.layers:
        from .cpu_native_core import _area
        keys=base.keys[layer]
        # A zero-length view keeps the API valid without allocating another
        # history/mask. This object is used for routing only, never matching.
        small={name:tuple(v[:0] for v in keys[name]) for name in ('a','old')}
        small.update(value_a=keys['value_a'][:0],value_m=keys['value_m'][:0])
        allowed=keys['value_a'][:0]
        ranked_old.add_layer(layer,*gate.layers[layer],_area(small,allowed),_area(small,allowed))
    totals=Counter();receipts={}
    with torch.inference_mode():
        for lead in (1,2,3):
            history=MultiHopHistory(base,first,max_lead=lead)
            for descriptor in sorted(records,key=lambda r:r['id']):
                check_lease(lease);rid=descriptor['id'];want=reference(lead,rid)
                current=load_request_record(descriptor)
                request=history.for_request(dict(id=rid,document_group=descriptor['document_group']),audit=True)
                seen=set();chain=hashlib.sha256()
                for step in range(64):
                    check_lease(lease)
                    if lead==1:
                        request.begin_token(step)
                        values=[]
                        for layer in range(2,27):
                            request.reveal('m',layer-2,current['ffn'][step,layer-2])
                            request.reveal('a',layer-1,current['a'][step,layer-1])
                            value=request.first(layer,current['router_residual'][step,layer-2])
                            old_ids=ranked_old.route(layer,value['state'],value['state'],value['state'],False)[1].tolist()
                            _event_comparison(value,want[step,layer],lead,old_ids)
                            values.append((layer,value))
                        request.reveal('m',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26])
                        request.finish_token()
                    else:
                        values=[]
                        for value in replay_token(request,current,step):
                            layer=value['target_layer'];_event_comparison(value,want[step,layer],lead)
                            values.append((layer,value))
                    for layer,value in values:
                        key=step,layer
                        require(key not in seen,'Duplicate prediction in equivalence replay');seen.add(key)
                        chain.update(json.dumps(dict(step=step,layer=layer,candidate=value['candidate'],
                            fallback=value['fallback_reason'],state=_tensor_sha(value['state']),ids=value['ids']),
                            sort_keys=True,separators=(',',':')).encode())
                request.end_request()
                require(seen=={(t,l) for t in range(64) for l in range(2,27)},'Partial compact equivalence grid')
                marker=Path(root)/'equivalence'/f'd{lead}'/(rid.replace(':','_')+'.json')
                atomic_json(marker,dict(passed=True,request_id=rid,lead=lead,events=1600,
                    candidate_fallback_state_top6_exact=True,intermediate_states_exact=lead>=2,
                    output_sha256=chain.hexdigest()))
                receipts[f'{lead}:{rid}']=sha_file(marker);totals[lead]+=1600
                del current,request
                print(json.dumps(dict(stage='compact_equivalence',lead=lead,events=totals[lead],request_id=rid)),flush=True)
    require(dict(totals)=={1:80000,2:80000,3:80000},'Incomplete three-distance compact equivalence')
    return dict(passed=True,total_events=240000,events_by_lead=dict(totals),request_receipts=receipts,
                history_copies=1,estimated_queries_checked=True)


def run(lease, *, root, model, budget, reference=None):
    """Called only by the root's resource-constrained CPU worker."""
    import torch
    from . import cpu_projection_compact as compact
    from .cpu_background_inputs import load_inputs
    from .local_single_cpu_core import CpuGateBank
    from .five_core_evaluation import load_request_record
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
        and not torch.cuda.is_initialized(),'Fixed one-thread CPU environment required')
    check_lease(lease);budget(6<<20);started=time.perf_counter()
    root=Path(root)/'cpu';root.mkdir(parents=True,exist_ok=True)
    build_path=compact.DEFAULT_BUILD/'build.json'
    build=compact.load() if build_path.exists() else compact.build()
    module=compact.load()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
        ('tests.test_cpu_projection_compact','tests.test_cpu_projection_compact_torch')))
    require(tests.wasSuccessful() and not tests.skipped,'Compact CPU contracts failed')
    records,_,binding,precision,prior=load_inputs(dict(model_path=str(model),lease_path=lease))
    require(len(records)==50 and all(r['n_decode']==64 for r in records),'Expected unchanged full50 histories')
    gate=CpuGateBank.from_checkpoint(model)
    bits=_project_records(records,gate,module,lease)
    descriptor=next(r for r in records if r['id']=='gsm8k:test:425')
    current=load_request_record(descriptor)
    cases=[(current['a'][step,layer-1],current['ffn'][step,layer-2],*gate.layers[layer])
           for step in range(64) for layer in range(2,27)]
    profiler=_profile(cases,module,lease)
    rows,quiet=_quiet(cases,module,lease)
    _write(root/'projection_quiet.csv',rows)
    atomic_json(root/'projection_profile.json',profiler);atomic_json(root/'projection_bits.json',bits)
    atomic_json(root/'projection_quiet.json',quiet)
    del current,cases
    equivalence=_full_equivalence(records,gate,module,lease,root,reference) if quiet['benefit_supported'] else None
    accepted=equivalence is not None
    value=dict(passed=True,candidate_eligible_for_system_test=accepted,
        projection_bitwise_checks=bits['counts'],projection_quiet=quiet,
        all_lead_equivalence=equivalence,tests=tests.testsRun,cuda_initialized=torch.cuda.is_initialized(),
        fixed_history_copies=1,no_additional_persistent_weight_key_or_GPU_storage=True,
        known_transient_change='2x2048 FP32 product replaces BF16 stack, FP32 conversion, converted gamma and product temporaries',
        acceptance_scope='Only primitive timing and exact correctness; final real-request speedup still requires paired system test',
        input_binding=binding,precision=precision,prior=prior,build_sha256=sha_file(build_path),
        wall_seconds=time.perf_counter()-started,max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,at=now())
    require(not value['cuda_initialized'],'CPU profile initialized CUDA')
    atomic_json(root/'complete.json',value);budget();return value
