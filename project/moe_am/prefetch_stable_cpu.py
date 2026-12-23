"""Independent CPU evidence for finite-mask commit batching.

The caller owns resource admission and experiment receipts. This module never
launches a process, model forward, controller or GPU operation. Historical
vectors and projection keys are reused; only small receipts are exported.
"""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import csv
import hashlib
import json
import resource
import statistics
import time
import unittest

from .common import atomic_json,check_lease,now,read_json,sha_file

OLD_GRID=Path('/opt/moe/data/results/deepseek_prefetch_fused_grid_v1')
OLD_GRID_FINAL='0937cf7128e5a45f5ed5257c34ff7646c5c7ac204eba199911482bda0a83feb4'
CPU_TESTS=('tests.test_cpu_finite_commit','tests.test_cpu_finite_commit_torch')


def require(value,message):
    if not value:raise ValueError(message)


def _write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def compact_evidence(enabled=None):
    """Reuse only the already measured compact projection, if requested."""
    from .cpu_projection_compact import DEFAULT_BUILD,verify_source
    from .oneahead_top3_policy import load as original_load
    require(enabled is None or type(enabled) is bool,'Compact choice must be None or explicit bool')
    path=OLD_GRID/'cpu/complete.json';old=read_json(path)
    config=read_json(OLD_GRID/'config.json')
    require(sha_file(OLD_GRID/'final_complete.json')==OLD_GRID_FINAL,'Sealed grid completion changed')
    require(old['passed'] and not old['cuda_initialized'],'Original CPU proof is incomplete')
    proof=old.get('all_lead_equivalence')
    eligible=(old.get('candidate_eligible_for_system_test') is True and isinstance(proof,dict)
              and proof.get('passed') is True and proof.get('total_events')==240000)
    if enabled is None:enabled=eligible
    if enabled:
        require(eligible,'Compact projection is not an accepted exact CPU implementation')
        verify_source()
        names=('cpu_projection_compact.py','cpu_projection_compact.cpp','cpu_projection_compact_profile.py')
        for name in names:
            source=Path(__file__).with_name(name)
            require(config['sources'][str(source)]==sha_file(source),'Prior compact implementation changed')
        build=DEFAULT_BUILD/'build.json'
        require(sha_file(build)==old['build_sha256'],'Prior compact binary receipt changed')
        from .cpu_projection_compact import load
        module=load()
    else:
        from .oneahead_top3_policy import BUILD
        build=BUILD/'build.json';module=original_load()
    return module,dict(enabled=enabled,shared_across_baseline_and_finite=True,
        previous_cpu_proof_sha256=sha_file(path),previous_final_sha256=OLD_GRID_FINAL,
        matcher_build_sha256=sha_file(build),matcher_build_path=str(build),
        scope='Common projection choice; finite comparison changes only commit masks')


def _prepared(record):
    """Small dictionaries contain shared references, never copied vectors."""
    steps=record['n_decode']
    require(steps==64,'Finite timing requires the original complete64-decode request')
    normals=[];firsts=[]
    for step in range(steps):
        current={('a',layer):record['a'][step,layer] for layer in range(1,27)}
        current.update({('ffn',layer):record['ffn'][step,layer] for layer in range(26)})
        normals.append(current)
        firsts.append(dict(e=record['embeddings'][step],a0=record['a'][step,0],
                           m0=record['ffn'][step,0],a1=record['a'][step,1]))
    return normals,firsts


def _requests(lease):
    import numpy as np
    layers=tuple(range(2,27))
    normal=SimpleNamespace(bank=SimpleNamespace(layers=layers,lease_path=lease),step=None,current={},
        predicted=set(layers),completed=[],version=0,
        online={layer:dict(value_a=np.zeros(64,bool),value_m=np.zeros(64,bool)) for layer in layers})
    first=SimpleNamespace(predicted=True,step=None,current={},completed=[],
        online=dict(value_m=np.zeros(64,bool),value_a=np.zeros(64,bool)))
    return normal,first


def _chain(normal,first,normals,firsts,*,source0,limit=64):
    """Mirror the original first-table then normal-table publication order."""
    from .cpu_prefetch_core import CpuRequest
    from .first_layer_prefetch_core import FirstLayerRequest
    require(not normal.completed and not first.completed,'A timing request must start empty')
    for step in range(limit):
        normal.step,normal.current=step,normals[step]
        if source0:
            first.step,first.current=step,firsts[step]
            FirstLayerRequest.finish_token(first)
        CpuRequest.commit_token(normal)
    require(len(normal.completed)==limit and normal.current=={} and normal.step is None,
            'Normal finite timing request failed to commit')
    if source0:require(len(first.completed)==limit and first.current=={} and first.step is None,
                      'First-layer finite timing request failed to commit')


def _reset(normal,first):
    normal.completed.clear();normal.version=0;normal.step=None;normal.current={}
    first.completed.clear();first.step=None;first.current={}
    for layer in normal.online:
        for values in normal.online[layer].values():values.fill(False)
    for values in first.online.values():values.fill(False)


def _mask_snapshot(normal,first,source0):
    parts=[normal.online[layer][name].tobytes() for layer in normal.bank.layers
           for name in ('value_a','value_m')]
    if source0:parts.extend(first.online[name].tobytes() for name in ('value_m','value_a'))
    return b''.join(parts)


def finite_quiet(record,module,lease):
    """Ten paired rounds of complete64-token commit work, outside matching."""
    from .cpu_finite_commit import installed
    from .prefetch_multihop_report import paired_interval,quantile
    normals,firsts=_prepared(record);normal,first=_requests(lease)
    rows=[];mask_shas={}
    for source0 in (False,True):
        for native in (False,True):
            _reset(normal,first)
            with installed(enabled=native,module=module):
                _chain(normal,first,normals,firsts,source0=source0,limit=8)
        for repeat in range(10):
            order=(False,True) if repeat%2==0 else (True,False)
            for native in order:
                check_lease(lease);_reset(normal,first)
                with installed(enabled=native,module=module):
                    start=time.perf_counter_ns()
                    _chain(normal,first,normals,firsts,source0=source0)
                    elapsed=time.perf_counter_ns()-start
                snapshot=_mask_snapshot(normal,first,source0)
                label='finite' if native else 'original'
                key=source0,label;mask_shas[key]=hashlib.sha256(snapshot).hexdigest()
                if (source0,'original') in mask_shas and (source0,'finite') in mask_shas:
                    require(mask_shas[source0,'original']==mask_shas[source0,'finite'],
                            'Quiet finite commit changed publication masks')
                rows.append(dict(source0=source0,finite_vectors_per_nonzero_token=52 if source0 else 50,
                    round=repeat,method=label,tokens=64,wall_ms=elapsed/1e6,
                    amortized_commit_us_per_token=elapsed/64/1000))
    panels=[]
    for source0 in (False,True):
        subset=[r for r in rows if r['source0']==source0]
        lookup={(r['round'],r['method']):r for r in subset}
        differences=[lookup[i,'finite']['amortized_commit_us_per_token']-
                     lookup[i,'original']['amortized_commit_us_per_token'] for i in range(10)]
        difference,lo,hi=paired_interval(differences)
        summary={}
        for name in ('original','finite'):
            values=[r['amortized_commit_us_per_token'] for r in subset if r['method']==name]
            summary[name]=dict(mean_us_per_token=statistics.mean(values),
                round_amortized_p50_us=quantile(values,.5),round_amortized_p95_us=quantile(values,.95))
        panels.append(dict(source0=source0,vectors_per_nonzero_token=52 if source0 else 50,
            tokens_per_round=64,warmup_tokens_per_method=8,rounds=10,summary=summary,
            finite_minus_original_us_per_token=difference,paired95_low_us=lo,paired95_high_us=hi,
            primitive_benefit_supported=hi<0,mask_sha256=mask_shas[source0,'finite']))
    return rows,dict(passed=True,panels=panels,
        scope='Commit publication only: includes lease check, required/epoch checks, reference gathering, mask writes and history publication; excludes matcher, projection, Gate, D2H/H2D and model')


def finite_operator_profile(record,module,lease):
    """Separate two-token CPU operator allocation diagnosis, not timing."""
    import torch
    from .cpu_finite_commit import installed
    normals,firsts=_prepared(record);normal,first=_requests(lease)
    results={}
    for native in (False,True):
        check_lease(lease);_reset(normal,first)
        with installed(enabled=native,module=module),torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as profiler:
            _chain(normal,first,normals,firsts,source0=True,limit=2)
        rows=[]
        for event in profiler.key_averages():
            rows.append(dict(operator=event.key,calls=event.count,cpu_total_us=event.cpu_time_total,
                cpu_self_us=event.self_cpu_time_total,self_cpu_memory_bytes=event.self_cpu_memory_usage,
                cpu_memory_bytes=event.cpu_memory_usage))
        results['finite' if native else 'original']=rows
    return dict(passed=True,scope='Independent2-token source0+normal commit profile; first token publishes no masks',
                nonzero_mask_vectors=52,operators=results,cuda_initialized=torch.cuda.is_initialized())


class FiniteCallAudit:
    """CPU correctness phase only; never used to claim steady latency."""
    def __init__(self,module):self.module,self.calls,self.vector_counts=module,0,Counter()
    def finite_batch(self,values):
        result=self.module.finite_batch(values)
        self.calls+=1;self.vector_counts[len(values)]+=1
        return result


def run_cpu_finite(lease,*,root,execution,budget,reference,compact=None):
    import torch
    from . import cpu_finite_commit as finite
    from .cpu_background_inputs import load_inputs
    from .local_single_cpu_core import CpuGateBank
    from .five_core_evaluation import load_request_record
    from .cpu_projection_compact_profile import _full_equivalence
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
        and not torch.cuda.is_initialized(),'Fixed one-thread CPU-only runtime required')
    check_lease(lease);budget(6<<20);started=time.perf_counter()
    root,execution=Path(root),Path(execution)
    output=root/'cpu';output.mkdir(parents=True,exist_ok=True)
    build=execution/'cpu_finite/native'
    if not (build/'build.json').exists():finite.build(build)
    module=finite.load(build)
    # Direct the actual tests to this new experiment's explicit binary, never
    # create or mutate the prototype's old/default build directory.
    with patch.object(finite,'load',return_value=module):
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(CPU_TESTS))
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun==13,
            'Actual finite-commit CPU contracts failed')
    # The original loader requires the fixed checkpoint identity. The callable
    # API deliberately does not accept a different model/checkpoint option.
    model=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
    records,_,binding,precision,prior=load_inputs(dict(model_path=str(model),lease_path=lease))
    require(len(records)==50 and all(r['n_decode']==64 for r in records),'Unchanged full50 histories required')
    matcher,projection=compact_evidence(compact)
    gate=CpuGateBank.from_checkpoint(model)
    record=load_request_record(next(r for r in records if r['id']=='gsm8k:test:425'))
    profile=finite_operator_profile(record,module,lease)
    quiet_rows,quiet=finite_quiet(record,module,lease)
    _write(output/'finite_quiet.csv',quiet_rows)
    atomic_json(output/'finite_profile.json',profile);atomic_json(output/'finite_quiet.json',quiet)
    del record
    audit=FiniteCallAudit(module)
    with finite.installed(module=audit):
        equivalence=_full_equivalence(records,gate,matcher,lease,output/'finite',reference)
    require(equivalence['passed'] and equivalence['total_events']==240000
            and audit.calls==15750 and dict(audit.vector_counts)=={50:9450,2:6300},
            'Actual finite helper did not cover each required commit mask batch')
    require(not torch.cuda.is_initialized(),'CPU finite stage initialized CUDA')
    result=dict(passed=True,tests=tests.testsRun,cuda_initialized=False,
        build_sha256=sha_file(build/'build.json'),finite_source_sha256=sha_file(finite.SOURCE),
        projection=projection,quiet=quiet,all_lead_equivalence=equivalence,
        finite_calls=audit.calls,finite_batches_by_vector_count=dict(audit.vector_counts),
        finite_vectors_checked=sum(n*count for n,count in audit.vector_counts.items()),
        candidate_eligible_for_system_test=all(p['primitive_benefit_supported'] for p in quiet['panels']),
        candidate_scope='Finite commit only; compact projection is common to baseline/new masks when enabled',
        no_extra_persistent_tensor_GPU_key_weight_storage=True,
        real_state_source='Sealed native CPU traces; live fused-real-residual arithmetic is independently validated in real smoke',
        input_binding=binding,precision=precision,prior=prior,
        wall_seconds=time.perf_counter()-started,max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,at=now())
    atomic_json(output/'finite_complete.json',result);budget();return result
