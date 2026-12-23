"""Guarded exploratory CPU safe-BLAS packet smoke and same-worker timing.

Uses the audit-only cached-attention safe adapter and records per-event
NumPy error-policy diagnostics. Results are exploratory and must not be
called a production speedup.
"""
from __future__ import annotations
import contextlib
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from .common import BusinessBusy, atomic_json, check_lease, read_json, sha_file
from .five_core_prepare import REVISION, TIMING_IDS
from .local_single_benchmark import _commit, _inputs, _receipt, _stage_receipt
from .local_single_cpu_benchmark import LAYERS, REQUIRED_SOURCES, _csv, _trial, assemble_input
from .local_single_cpu_packet_smoke import packet_transport, normalize_captured, compare_captured
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap
from .local_single_pipeline import PRIOR, budget, check_worker_receipt, validate_config, verify

ROOT = Path('/opt/moe/data/results/local_single_cpu_blas_safe_live_v1')
AUDIT = Path('/opt/moe/data/results/local_single_cpu_blas80k_v5')
AUDIT_STAGE = 'cpu_blas80k_v5'
CACHED_AUDIT = Path('/opt/moe/data/results/local_single_cpu_blas_cached80k_v1')
CACHED_STAGE = 'cpu_blas_cached80k_v1'
CACHED_BUILD = Path('/opt/moe/data/execution/local_single_cpu_blas_safe_v3/tests/build/build.json')
STAGES = ('blas_safe_smoke', 'blas_safe_benchmark')
METHODS = ('pure', 'baseline_packet', 'safe_packet')
EXTRA = frozenset({'moe_am/local_single_cpu_blas_safe_live.py',
    'moe_am/local_single_cpu_blas_safe_v3.py', 'moe_am/local_single_cpu_blas_cached.py',
    'moe_am/native/local_single_cpu_blas_cached.cpp',
    'moe_am/local_single_cpu_blas_search.py', 'moe_am/native/local_single_cpu_blas_search.cpp',
    'moe_am/local_single_cpu_packet.py', 'moe_am/local_single_cpu_packet_smoke.py',
    'moe_am/local_single_cpu_prestage.py', 'moe_am/local_single_cpu_staged.py',
    'tests/test_local_single_cpu_blas_safe_live.py'})


def design():
    order = list(METHODS); random.Random(17).shuffle(order)
    return [(rid, method, rnd) for rnd in range(4) for i, rid in enumerate(TIMING_IDS)
            for method in order[(rnd+i)%3:] + order[:(rnd+i)%3]]


def validate_audit(config):
    old = read_json(AUDIT/'run_config.json'); verify(old, AUDIT)
    receipt = check_worker_receipt(AUDIT, AUDIT_STAGE, old['identity'])
    summary_path = AUDIT/AUDIT_STAGE/'summary.json'; summary = read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('events') != 80000
            or summary.get('requests') != 50 or summary.get('mismatches') != 0
            or summary.get('compared_score_mask_candidate_state_top6_bit_parity') is not True):
        raise ValueError('GPU-key 80k diagnostic is not complete')
    for path in (AUDIT/'run_config.json', receipt, summary_path):
        if config.get('inputs', {}).get(str(path)) != sha_file(path):
            raise ValueError('80k audit evidence must be SHA bound')
    for name, digest in old['sources'].items():
        if config.get('sources', {}).get(name) != digest:
            raise ValueError('Previously tested source changed: '+name)
    from .local_single_cpu_blas80k_v5 import PRIOR, prior_gate
    prior, _ = prior_gate(config)
    cached = read_json(CACHED_AUDIT/'run_config.json'); verify(cached,CACHED_AUDIT)
    cached_receipt = check_worker_receipt(CACHED_AUDIT,CACHED_STAGE,cached['identity'])
    cached_summary_path=CACHED_AUDIT/CACHED_STAGE/'summary.json'; cached_summary=read_json(cached_summary_path)
    if (cached_summary.get('passed') is not True or cached_summary.get('events')!=80000
            or cached_summary.get('requests')!=50 or cached_summary.get('mismatches')!=0
            or cached_summary.get('compared_score_mask_candidate_state_top6_bit_parity') is not True):
        raise ValueError('Cached-attention 80k diagnostic is not complete')
    for path in (CACHED_AUDIT/'run_config.json',cached_receipt,cached_summary_path,CACHED_BUILD):
        if config.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('Cached-attention audit/build must be SHA bound')
    for name in ('moe_am/local_single_cpu_blas_safe_v3.py','moe_am/local_single_cpu_blas_cached.py',
                 'moe_am/native/local_single_cpu_blas_cached.cpp'):
        if config.get('sources',{}).get(name)!=cached.get('sources',{}).get(name):
            raise ValueError('Cached-attention audited source changed: '+name)
    build=read_json(CACHED_BUILD);binary=Path(build['library'])
    if binary.is_symlink() or sha_file(binary)!=build['library_sha256'] or config.get('inputs',{}).get(str(binary))!=sha_file(binary):
        raise ValueError('Cached-attention binary differs from pinned build')
    return {'audit_identity':old['identity'], 'audit_summary_sha256':sha_file(summary_path),
            'audit_receipt_sha256':sha_file(receipt), 'prior_summary_sha256':sha_file(PRIOR),
            'cached_audit_identity':cached['identity'],'cached_audit_sha256':sha_file(cached_summary_path)}, prior, binary


def policy_event(step, layer, policy, candidate):
    expected = {'divide', 'over', 'under', 'invalid'}
    if set(policy) != expected or any(not isinstance(policy[k], str) for k in expected):
        raise ValueError('NumPy policy must contain exactly four categories')
    allowed = all(policy[k] == 'ignore' for k in expected)
    return {'decode_step':step, 'target_layer':layer, 'policy':dict(policy),
            'dispatch':('native' if allowed else 'numpy_fallback') if candidate else 'numpy_baseline'}


def validate_policy(events, steps, candidate):
    expected = {(t, layer) for t in range(steps) for layer in LAYERS}; seen = set()
    counts = {'native':0, 'numpy_fallback':0, 'numpy_baseline':0}
    for event in events:
        key = (event['decode_step'], event['target_layer'])
        if key not in expected or key in seen or event != policy_event(*key, event['policy'], candidate):
            raise ValueError('Actor policy event, native dispatch, or coordinates differ')
        seen.add(key); counts[event['dispatch']] += 1
    if seen != expected: raise ValueError('Actor policy coverage is incomplete')
    return counts


def _history_adapter(history, engine, candidate):
    from .local_single_cpu_prestage import PrestagedCpuRequest
    from .local_single_cpu_blas_safe_v3 import CachedNativeSearchRequest, borrow_cached_request
    class Baseline(PrestagedCpuRequest):
        def _predict(self, layer, z, true_m, q_m, m_valid, m_zero, stage):
            import numpy as np
            self.policy_log.append(policy_event(self.step, layer, np.geterr(), False))
            return super()._predict(layer, z, true_m, q_m, m_valid, m_zero, stage)
    class Safe(CachedNativeSearchRequest):
        def reveal(self, branch, layer, value):
            return super().reveal(branch, layer, value.detach().reshape(-1).to('cpu', copy=True))
        def _predict(self, layer, z, true_m, q_m, m_valid, m_zero, stage):
            import numpy as np
            entry=policy_event(self.step, layer, np.geterr(), True)
            self.policy_log.append(entry); self._observed_native_branch=False
            result=super()._predict(layer, z, true_m, q_m, m_valid, m_zero, stage)
            if self._observed_native_branch != (entry['dispatch']=='native'):
                raise RuntimeError('Observed native branch disagrees with actor error policy')
            return result
        def _cached_native_predict(self, layer, z, true_m, q_m, m_valid, m_zero, stage):
            self._observed_native_branch=True
            return super()._cached_native_predict(layer,z,true_m,q_m,m_valid,m_zero,stage)
    class History:
        def __init__(self): self.logs = []
        def __getattr__(self, name): return getattr(history, name)
        def for_request(self, record, *, capacity=64, audit=False):
            left = history.for_request(record, capacity=capacity, audit=audit)
            if candidate:
                req = borrow_cached_request(left, engine); req.__class__ = Safe; req.audit = bool(audit)
            else:
                req = left; req.__class__ = Baseline
            req.policy_log = []; self.logs.append(req.policy_log)
            return req
    return History()


class CaptureWithoutProfiling:
    """Smoke-only snapshots; the frozen native candidate rejects profile=True."""
    def __init__(self, inner): self.inner, self.step, self.rows = inner, None, []
    def begin_token(self, step): self.inner.begin_token(step); self.step = step
    def reveal(self, branch, layer, value): self.inner.reveal(branch, layer, value)
    def first(self, layer, z):
        result = self.inner.first(layer, z)
        self.rows.append({'step':self.step, 'layer':layer, 'ids':list(result['ids']),
            'state':result['state'].detach().clone(), 'candidate':result.get('candidate'),
            'fallback_reason':result.get('fallback_reason'), 'raw_candidates':result.get('raw_candidates'),
            'valid_candidates':result.get('valid_candidates'), 'cpu_profile_ms':None})
        return result
    def finish_token(self): self.inner.finish_token(); self.step = None


@contextlib.contextmanager
def nonprofiling_capture():
    from . import local_single_cpu_benchmark as base
    old = base.CaptureCpuPrediction; base.CaptureCpuPrediction = CaptureWithoutProfiling
    try: yield
    finally: base.CaptureCpuPrediction = old


def _one(model, tokenizer, spec, modules, history, engine, record, prompt, meta, *, method,
         maximum, lease, stream, rnd, diagnostic):
    chosen = None if method == 'pure' else _history_adapter(history, engine, method == 'safe_packet')
    with packet_transport(method != 'pure'), nonprofiling_capture():
        row, events, clock, captured, maintenance = _trial(model, tokenizer, spec, modules,
            chosen if chosen else history, record, prompt, meta,
            method='pure' if method == 'pure' else 'cpu_async', maximum=maximum,
            lease=lease, round_index=rnd, prediction_stream=stream, diagnostic=diagnostic)
    policy = [] if chosen is None else chosen.logs[0]
    if chosen is not None and len(chosen.logs) != 1: raise ValueError('Expected one actor request policy log')
    row['policy_counts'] = (None if chosen is None else validate_policy(policy, row['real_decode_forwards'], method == 'safe_packet'))
    row['transport'] = method
    row['policy_note'] = 'Actor policy recorded at dispatch; native branch entry is independently observed. Native branch count is not an SGEMV kernel-call count. No policy is set by this worker.'
    return row, events, clock, captured, maintenance, policy


def run(job):
    if (job.get('stage') not in STAGES or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected dedicated guarded safe-BLAS live stage')
    config = read_json(job['run_config_path']); verify(config, ROOT)
    if config.get('identity') != job.get('identity') or not (REQUIRED_SOURCES | EXTRA).issubset(config['sources']):
        raise ValueError('Worker source identity differs')
    _, execution, _, _ = validate_config(config['config']); check_lease(job['lease_path']); budget(64<<20, execution=execution)
    prior_info, prior, binary = validate_audit(config)
    if job['stage'] == 'blas_safe_benchmark':
        check_worker_receipt(ROOT, 'blas_safe_smoke', job['identity'])
    import gc
    import torch
    from .local_single_cpu_blas_cached import CachedSearch
    from .local_single_cpu_prestage_benchmark import enforce_predictions
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_single_async_v2 import ReusablePredictionStream
    from .local_single_cpu_core import CpuGateBank
    from .local_single_cpu_benchmark import _history_bytes, _resources, _rss
    from .local_single_cpu_prestage import PrestagedCpuHistory
    from .five_core_live import _load_diagnostic
    records, gpu_gate, manifest, prompts, items, binding, precision, settings = _inputs(dict(job, stage='smoke' if job['stage']=='blas_safe_smoke' else 'benchmark'))
    started=time.perf_counter_ns(); cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    cpu_gate_load_ms=(time.perf_counter_ns()-started)/1e6
    started=time.perf_counter_ns()
    history=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    torch.cuda.synchronize(); history_ms=(time.perf_counter_ns()-started)/1e6
    started=time.perf_counter_ns()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    model_load_ms=(time.perf_counter_ns()-started)/1e6
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize();stream=ReusablePredictionStream(torch,device='cuda:0')
    byid={str(r['id']):r for r in records};base=ROOT/job['stage'];base.mkdir(parents=True,exist_ok=True)
    entries=([(rid,m,0) for rid in TIMING_IDS[:2] for m in ('baseline_packet','safe_packet')]
             if job['stage']=='blas_safe_smoke' else design())
    rows=[];outputs=[];warmed=set();captured_by_request={}
    with CachedSearch(binary,expected_openblas_sha256=prior['blas']['mapped_openblas_sha256']) as engine:
        for rid, method, rnd in entries:
            check_lease(job['lease_path']);budget(8<<20,execution=execution)
            token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            folder=base/'trials'/token; identity=hashlib.sha256((job['identity']+':'+job['stage']+':'+token).encode()).hexdigest()
            done=_receipt(folder/'complete.json',identity)
            if done is None:
                meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
                diagnostic=job['stage']=='blas_safe_smoke'
                record=(_load_diagnostic(items[rid],plain,PRIOR)[0] if diagnostic else dict(byid[rid],**plain))
                if not diagnostic and (rid,method) not in warmed:
                    warm,*_= _one(model,tokenizer,spec,modules,history,engine,record,prompts[rid]['prompt'],meta,
                        method=method,maximum=9,lease=job['lease_path'],stream=stream,rnd=-1,diagnostic=False)
                    if warm['real_decode_forwards']!=8:raise ValueError('Warmup decode coverage differs')
                    warmed.add((rid,method))
                row,events,clock,captured,maintenance,policy=_one(model,tokenizer,spec,modules,history,engine,record,
                    prompts[rid]['prompt'],meta,method=method,maximum=9 if diagnostic else 65,
                    lease=job['lease_path'],stream=stream,rnd=rnd,diagnostic=diagnostic)
                if method!='pure':
                    quality=compare_recorded_predictions(rid,events,row['real_decode_forwards']);enforce_predictions(quality)
                    row['reference_quality']=quality
                if diagnostic and (row['real_decode_forwards']!=8 or len(captured)!=200):raise ValueError('Smoke coverage differs')
                if not diagnostic and captured:raise ValueError('Diagnostic snapshots entered timing')
                folder.mkdir(parents=True,exist_ok=True)
                atomic_json(folder/'request.json',row);atomic_json(folder/'clock.json',clock)
                atomic_json(folder/'policy.json',policy);atomic_json(folder/'predictions.json',normalize_captured(captured))
                _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
                done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},
                    ['request.json','clock.json','policy.json','predictions.json','events.csv','maintenance.csv'])
            row=read_json(folder/'request.json');policy=read_json(folder/'policy.json')
            if row.get('transport')!=method or row.get('token_ids_equal') is not True:raise ValueError('Resumed request identity differs')
            if job['stage']=='blas_safe_benchmark' and row.get('stop_reason_equal') is not True:raise ValueError('Stop reason differs')
            if method!='pure':
                enforce_predictions(row['reference_quality'])
                if validate_policy(policy,row['real_decode_forwards'],method=='safe_packet')!=row['policy_counts']:
                    raise ValueError('Resumed actor policy audit differs')
            if job['stage']=='blas_safe_smoke':captured_by_request.setdefault(rid,{})[method]=read_json(folder/'predictions.json')
            rows.append(row);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
            stream.require_idle();gc.collect()
    if job['stage']=='blas_safe_smoke':
        for rid in TIMING_IDS[:2]:
            diff=compare_captured(captured_by_request[rid]['baseline_packet'],captured_by_request[rid]['safe_packet'])
            if diff:raise ValueError('Safe/NumPy real-forward candidate-state mismatch: '+json.dumps(diff[:5]))
        report={'passed':True,'requests':2,'trials':4,'paired_events':400,'mismatches':0,'rows':rows}
    else:
        means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['transport']==m)
                  for rid in TIMING_IDS} for m in METHODS}
        report={'passed':True,'requests':5,'rounds':4,'trials':len(rows),'rows':rows,
            'request_mean_ms':{m:statistics.mean(means[m].values()) for m in METHODS},
            'paired':{f'{m}_vs_pure':paired_bootstrap([(means[m][rid],means['pure'][rid]) for rid in TIMING_IDS])
                      for m in ('baseline_packet','safe_packet')},
            'safe_vs_baseline':paired_bootstrap([(means['safe_packet'][rid],means['baseline_packet'][rid]) for rid in TIMING_IDS])}
    dispatch_totals={name:sum((row.get('policy_counts') or {}).get(name,0) for row in rows)
                     for name in ('native','numpy_fallback','numpy_baseline')}
    safe_total=dispatch_totals['native']+dispatch_totals['numpy_fallback']
    report.update({'prior_80k':prior_info,'model_proof':proof,'history_build_ms':history_ms,
        'cpu_gate_load_ms':cpu_gate_load_ms,'model_load_ms':model_load_ms,
        'shared_history_key_bytes':_history_bytes(history),'cpu_gate':cpu_gate.description(),
        'runtime_resources':_resources(torch),'end_cpu_memory':_rss(),
        'gpu_allocated_end_bytes':torch.cuda.memory_allocated(0),'gpu_reserved_end_bytes':torch.cuda.memory_reserved(0),
        'dispatch_totals':dispatch_totals,'safe_native_branch_fraction':dispatch_totals['native']/safe_total if safe_total else None,
        'precision':precision,'precision_settings':settings,'source':binding,'blas':engine.description,
        'policy_scope':'NumPy error policy recorded per actor dispatch; never modified by this worker.',
        'scope':'Exploratory audit-only cached-attention adapter; records policy each event. Candidate construction temporarily allocates an extra online area before dropping its left request. Full-request times include this instrumentation and initialization; not a production optimization or isolated GIL test.'})
    path=base/'summary.json';atomic_json(path,report);outputs.append(path)
    return _stage_receipt(job,outputs,trials=len(rows))


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--job',required=True,type=Path);job=read_json(p.parse_args().job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)

if __name__=='__main__':main()
