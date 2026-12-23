"""Independent profiling, replay timing and memory inventory for no-extra storage.

This worker must be launched only by the guarded controller. It shares the
original immutable history and one three-key bank and creates one request view
at a time. Profiling is a distinct pass, never mixed into timing samples.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget

LIMIT = 24 << 30
ROOT = Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
VERSIONS = ('A', 'B', 'C', 'D')
LAYERS = tuple(range(2, 27))


def _now_ms(start):
    return (time.perf_counter_ns() - start) / 1e6


def _rss_pss():
    values = {}
    try:
        with open('/proc/self/smaps_rollup', encoding='ascii') as stream:
            for line in stream:
                if line.startswith(('Rss:', 'Pss:', 'Private_Clean:', 'Private_Dirty:')):
                    name, value = line.split(':', 1)
                    values[name.lower() + '_bytes'] = int(value.split()[0]) * 1024
    except OSError:
        return {'rss_bytes': None, 'pss_bytes': None}
    return values


def memory_snapshot():
    """Observe current process residency; unavailable values remain None."""
    result = _rss_pss()
    try:
        import torch
        if torch.cuda.is_available():
            result.update(cuda_allocated_bytes=int(torch.cuda.memory_allocated()),
                          cuda_reserved_bytes=int(torch.cuda.memory_reserved()))
        else:
            result.update(cuda_allocated_bytes=None, cuda_reserved_bytes=None)
    except ImportError:
        result.update(cuda_allocated_bytes=None, cuda_reserved_bytes=None)
    result['time_ns'] = time.monotonic_ns()
    return result


def reset_gpu_peak():
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_peak_snapshot():
    import torch
    if not torch.cuda.is_available():
        return {'peak_allocated_bytes': None, 'peak_reserved_bytes': None}
    return {'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
            'peak_reserved_bytes': int(torch.cuda.max_memory_reserved())}


def storage_inventory(**groups):
    """Count unique tensor/ndarray backing storage without retaining tensors.

    Traverse only explicit containers; pass model parameters, history, key and
    request-view structures explicitly rather than walking arbitrary modules.
    """
    import numpy as np
    import torch
    by_group, all_seen = {}, {}

    def visit(obj, seen, walked):
        oid = id(obj)
        if oid in walked:
            return
        walked.add(oid)
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            key = ('torch', str(obj.device), int(storage.data_ptr()), int(storage.nbytes()))
            seen[key] = int(storage.nbytes())
        elif isinstance(obj, np.ndarray):
            base = obj
            while isinstance(base.base, np.ndarray):
                base = base.base
            ptr = int(base.__array_interface__['data'][0])
            key = ('numpy', 'cpu', ptr, int(base.nbytes))
            seen[key] = int(base.nbytes)
        elif isinstance(obj, dict):
            for value in obj.values():
                visit(value, seen, walked)
        elif isinstance(obj, (list, tuple)):
            for value in obj:
                visit(value, seen, walked)

    for name, obj in groups.items():
        found = {}
        visit(obj, found, set())
        all_seen.update(found)
        by_group[name] = {'unique_storages': len(found), 'bytes': sum(found.values()),
                          'cpu_bytes': sum(n for k, n in found.items() if k[1] == 'cpu'),
                          'gpu_bytes': sum(n for k, n in found.items() if k[1] != 'cpu')}
    return {'groups': by_group, 'unique_storages': len(all_seen), 'bytes': sum(all_seen.values()),
            'cpu_bytes': sum(n for k, n in all_seen.items() if k[1] == 'cpu'),
            'gpu_bytes': sum(n for k, n in all_seen.items() if k[1] != 'cpu')}


def assess_memory(reference, candidate):
    """Strict capacity gate; missing peak evidence can never be called a pass.

    RSS/PSS remain observations because allocator/page noise needs paired
    diagnosis, not a numeric budget that permits new storage.
    """
    fields = ('persistent_cpu_bytes', 'persistent_gpu_bytes', 'workspace_cpu_bytes',
              'workspace_gpu_bytes', 'cpu_transient_peak_bytes', 'gpu_allocated_peak_bytes',
              'gpu_reserved_peak_bytes')
    missing = [name for name in fields if reference.get(name) is None or candidate.get(name) is None]
    increased = {name: candidate[name] - reference[name] for name in fields
                 if name not in missing and candidate[name] > reference[name]}
    return {'passed': not missing and not increased, 'missing': missing, 'increased_bytes': increased,
            'reason': 'missing_peak_evidence' if missing else 'memory_increased' if increased else None}


class _VersionBank:
    """Adapt a single shared bank to the unchanged replay timing harness."""
    def __init__(self, bank, version):
        self.bank, self.version = bank, version

    @property
    def gate(self): return self.bank.gate
    @gate.setter
    def gate(self, value): self.bank.gate = value
    @property
    def lease_path(self): return self.bank.lease_path
    @lease_path.setter
    def lease_path(self, value): self.bank.lease_path = value

    def for_request(self, record, *, capacity):
        if self.version == 'A':
            return self.bank.for_request(record, capacity=capacity, audit=False)
        from .noextra_candidates import candidate_for_request
        return candidate_for_request(self.bank, record, version=self.version, capacity=capacity, audit=False)


def _csv(path, rows):
    rows = list(rows)
    if not rows: raise ValueError('Empty output')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.partial')
    with tmp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def _context(job):
    from . import history_full_accuracy as prior
    from .local_cross_layer_index import SharedLocalIndex
    if Path(job['output_dir']).resolve() != ROOT.resolve(): raise ValueError('Wrong output directory')
    if job.get('result_limit_bytes') != LIMIT or job.get('seed') != 17: raise ValueError('Budget or seed differs')
    check_lease(job['lease_path']); v2_budget(64 << 20, limit_bytes=LIMIT)
    pre = read_json(job['source_precheck_path']); chosen = pre.get('timing_request_ids', [])
    if not pre.get('passed') or len(chosen) != 5 or len(set(chosen)) != 5: raise ValueError('Fixed 5 request precheck missing')
    start = time.perf_counter(); _, records, gate, _, binding = prior._source(job)
    load_s = time.perf_counter() - start
    start = time.perf_counter(); shared = SharedLocalIndex(records, gate, lease_path=job['lease_path'])
    build_s = time.perf_counter() - start
    return pre, records, gate, shared, binding, {'load_seconds': load_s, 'index_build_seconds': build_s}


def _require_equivalence(root, version):
    receipt = read_json(root/'equivalence'/version/'full'/'complete.json')
    if not receipt.get('passed') or receipt.get('requests') != 50 or receipt.get('events') != 80000:
        raise ValueError('Full 50-request equivalence required for ' + version)
    return sha_file(root/'equivalence'/version/'full'/'complete.json')


def benchmark(job):
    """Three-round fixed replay. All methods use one raw history and shared bank."""
    import torch
    from .local_opt_benchmark import replay
    from . import noextra_candidates as implementation
    root = Path(job['output_dir']).resolve(); lease = job['lease_path']
    versions = job.get('versions', ['A'])
    if not isinstance(versions, list) or not versions or len(set(versions)) != len(versions) or any(v not in VERSIONS for v in versions):
        raise ValueError('versions must be a nonempty unique subset of A/B/C/D')
    equi = {v: _require_equivalence(root, v) for v in versions}
    pre, records, gate, bank, binding, setup = _context(job)
    by_id = {r['id']: r for r in records}; chosen = pre['timing_request_ids']
    rounds = int(job.get('rounds', 3))
    if rounds < 3: raise ValueError('At least three rounds required')
    identity = digest({'source': binding, 'versions': versions, 'rounds': rounds,
                       'implementation_sha': sha_file(implementation.__file__),
                       'measurement_sha': sha_file(__file__), 'equi': equi,
                       'precheck_sha': sha_file(job['source_precheck_path'])})
    output = root/'benchmark'/('-'.join(versions)); output.mkdir(parents=True, exist_ok=True)
    all_events, all_tokens, all_requests, inventory = [], [], [], {}
    with torch.inference_mode():
        for i, rid in enumerate(chosen):
            check_lease(lease); folder = output/'requests'/f'{i:04d}_{hashlib.sha256(rid.encode()).hexdigest()[:12]}'
            receipt_path = folder/'complete.json'; folder.mkdir(parents=True, exist_ok=True)
            if receipt_path.exists():
                entry = read_json(receipt_path)
                if entry.get('identity') != identity or not entry.get('passed') or entry.get('request_id') != rid:
                    raise ValueError('Existing replay receipt differs')
                for name, expected in entry['outputs'].items():
                    if sha_file(folder/name) != expected: raise ValueError('Existing replay output changed')
            else:
                rows, tokens, requests = [], [], []
                for v in versions:
                    replay(by_id[rid], gate, 'optimized_local', shared=_VersionBank(bank,v),
                           kind='warmup', steps=8, lease_path=lease)
                for round_id in range(rounds):
                    for v in versions[round_id % len(versions):] + versions[:round_id % len(versions)]:
                        e, t, total = replay(by_id[rid], gate, 'optimized_local', shared=_VersionBank(bank,v),
                                             round_id=round_id, kind='main', lease_path=lease)
                        for item in e: item['method'] = v
                        for item in t: item['method'] = v
                        rows.extend(e); tokens.extend(t)
                        requests.append({'request_id':rid,'method':v,'round':round_id,'request_wall_ms':total})
                check_lease(lease); v2_budget(16 << 20, limit_bytes=LIMIT)
                for name, data in [('events.csv', rows), ('tokens.csv', tokens), ('requests.csv', requests)]: _csv(folder/name,data)
                entry = {'passed':True,'identity':identity,'request_id':rid,'rounds':rounds,
                         'outputs':{n:sha_file(folder/n) for n in ('events.csv','tokens.csv','requests.csv')}}
                atomic_json(receipt_path,entry)
            inventory[folder.name] = sha_file(receipt_path)
            for name, target in [('events.csv',all_events),('tokens.csv',all_tokens),('requests.csv',all_requests)]:
                with (folder/name).open(encoding='utf-8',newline='') as stream: target.extend(csv.DictReader(stream))
            print(json.dumps({'phase':'benchmark','request_id':rid}),flush=True)
    if len(inventory) != 5: raise ValueError('Incomplete benchmark')
    summary = []
    for v in versions:
        for stage in ('first','corrected'):
            for period in ('all','early','late'):
                for layer in ('all',*LAYERS):
                    rows = [r for r in all_events if r['method']==v and r['stage']==stage
                            and (period=='all' or r['token_period']==period) and (layer=='all' or int(r['layer'])==layer)]
                    values = sorted(float(r['total_ms']) for r in rows)
                    if not values: continue
                    def quantile(q):
                        pos=(len(values)-1)*q; lo=math.floor(pos); hi=math.ceil(pos)
                        return values[lo]+(values[hi]-values[lo])*(pos-lo)
                    summary.append({'method':v,'stage':stage,'period':period,'layer':layer,'n':len(values),
                                    'mean_ms':statistics.mean(values),'p50_ms':quantile(.5),'p95_ms':quantile(.95)})
        values = sorted(float(r['token_wall_ms']) for r in all_tokens if r['method']==v)
        if values:
            summary.append({'method':v,'stage':'both_token_wall','period':'all','layer':'all','n':len(values),
                            'mean_ms':statistics.mean(values),'p50_ms':statistics.median(values),
                            'p95_ms':values[round((len(values)-1)*.95)]})
    for name, data in [('timing_events.csv',all_events),('timing_tokens.csv',all_tokens),
                       ('timing_requests.csv',all_requests),('timing_summary.csv',summary)]: _csv(output/name,data)
    names=('timing_events.csv','timing_tokens.csv','timing_requests.csv','timing_summary.csv')
    receipt={'passed':True,'identity':identity,'versions':versions,'requests':5,'rounds':rounds,
             'consumer':'cpu','setup':setup,'request_receipts':inventory,
             'outputs':{name:sha_file(output/name) for name in names},'completed_at':now()}
    check_lease(lease);atomic_json(output/'complete.json',receipt);return receipt


class _ProfileGate:
    """Same native operations, annotated and timed only in profiling passes."""
    def __init__(self, inner):
        self.inner = inner; self.device = inner.device; self.active = False; self.samples = []

    def _mark(self):
        import torch
        event = torch.cuda.Event(enable_timing=True); event.record(); return event

    def project(self, layer, vector):
        import torch
        import torch.nn.functional as F
        norm, gate = self.inner.layers[layer]
        if not self.active: return self.inner.project(layer, vector)
        started = time.perf_counter_ns(); e0 = self._mark()
        with torch.profiler.record_function('noextra.query.input_and_cast'):
            x = torch.as_tensor(vector, device=self.device).to(torch.float32)
        e1 = self._mark()
        with torch.profiler.record_function('noextra.query.weight_cast_and_projection'):
            result = F.linear(x * norm.weight.to(torch.float32), gate.weight.to(torch.float32))
        e2 = self._mark()
        self.samples.append({'kind':'projection','cpu_submit_ms':_now_ms(started),'events':(e0,e1,e2)})
        return result

    def route(self, layer, z, mode):
        import torch
        if not self.active: return self.inner.route(layer, z, mode)
        if mode != 'native': raise ValueError('Only native routing is calibrated')
        norm, gate = self.inner.layers[layer]
        x = torch.as_tensor(z, device=self.device)
        if x.dtype != torch.bfloat16 or x.numel() != norm.weight.numel():
            raise ValueError('Native router requires one BF16 residual vector')
        t = time.perf_counter_ns(); e0 = self._mark()
        with torch.profiler.record_function('noextra.route.rmsnorm'):
            normalized = norm(x.reshape(1,1,-1))
        e1 = self._mark()
        with torch.profiler.record_function('noextra.route.gate_topk'):
            _, _, ids = gate(normalized)
        e2 = self._mark(); before_cpu = time.perf_counter_ns()
        with torch.profiler.record_function('noextra.route.id_to_cpu'):
            result = ids.detach().reshape(-1).cpu()
        self.samples.append({'kind':'route','cpu_total_ms':_now_ms(t),
                             'id_delivery_wait_ms':_now_ms(before_cpu),'events':(e0,e1,e2)})
        return result

    def flush_samples(self):
        samples, self.samples = self.samples, []
        for sample in samples:
            e0, e1, e2 = sample.pop('events')
            # A profile pass may synchronize; timed benchmark never calls this.
            e2.synchronize()
            if sample['kind'] == 'projection':
                sample['input_and_cast_gpu_ms'] = e0.elapsed_time(e1)
                sample['weight_cast_and_projection_gpu_ms'] = e1.elapsed_time(e2)
            else:
                sample['rmsnorm_gpu_ms'] = e0.elapsed_time(e1)
                sample['gate_topk_gpu_ms'] = e1.elapsed_time(e2)
        return samples


def _profiler_events(prof, window):
    result = []
    for item in prof.key_averages():
        result.append({'window':window,'operator':item.key,'count':int(item.count),
            'cpu_total_us':float(item.cpu_time_total),
            'device_total_us':float(getattr(item,'device_time_total',0.0) or 0),
            'self_cpu_memory_bytes':int(getattr(item,'self_cpu_memory_usage',0) or 0),
            'self_device_memory_bytes':int(getattr(item,'self_device_memory_usage',0) or 0)})
    return result


def profile(job):
    """Full causal request, with isolated first/last eight-step profiler windows."""
    import numpy as np
    import torch
    from . import history_evaluation as old
    from .local_opt_benchmark import replay
    root=Path(job['output_dir']).resolve(); lease=job['lease_path']
    pre,records,gate,bank,binding,setup=_context(job)
    rid=pre['timing_request_ids'][0];record=next(r for r in records if r['id']==rid)
    count=int(record['a'].shape[0])
    if count < 16: raise ValueError('First/last eight-token profiling requires at least 16 steps')
    identity=digest({'source':binding,'request_id':rid,'measurement_sha':sha_file(__file__),
                     'precheck_sha':sha_file(job['source_precheck_path']),'window_steps':8,'input_placement':'gpu_current_simulated_from_trace'})
    output=root/'profile_live';output.mkdir(parents=True,exist_ok=True);marker=output/'complete.json'
    if marker.is_file():
        result=read_json(marker)
        if not result.get('passed') or result.get('identity')!=identity: raise ValueError('Prior profile identity differs')
        for name,wanted in result['outputs'].items():
            if sha_file(output/name)!=wanted: raise ValueError('Profile artifact changed')
        return result
    with torch.inference_mode():
        replay(record,gate,'optimized_local',shared=_VersionBank(bank,'A'),kind='warmup',steps=8,lease_path=lease)
    runtime=bank.for_request(record,capacity=count); proxy=_ProfileGate(gate)
    bank.gate=proxy; old_norm=old._normalized_projected; old_finite=old._finite
    timing=[]; operators=[]; context={'active':False,'step':None,'layer':None,'stage':None}
    normalize_samples=[]; finite_samples=[]

    def normalized(g,layer,values,expert_count):
        if not context['active']: return old_norm(g,layer,values,expert_count)
        if values.shape[0]==0:
            return np.empty((0,expert_count),np.float32),np.empty((0,),bool),np.empty((0,),bool)
        started=time.perf_counter_ns()
        with torch.profiler.record_function('noextra.query.gate_projection'):
            projected_gpu=g.project(layer,values).detach()
        projected_ms=_now_ms(started);started=time.perf_counter_ns()
        with torch.profiler.record_function('noextra.query.projected_d2h'):
            projected=projected_gpu.to(device='cpu',dtype=torch.float32).numpy()
        d2h_ms=_now_ms(started)
        if projected.shape!=(values.shape[0],expert_count):raise ValueError('Projected geometry differs')
        started=time.perf_counter_ns()
        with torch.profiler.record_function('noextra.query.numpy_center_normalize'):
            finite=np.isfinite(projected).all(axis=1)
            centered=projected-projected.mean(axis=1,keepdims=True,dtype=np.float32)
            lengths=np.linalg.norm(centered,axis=1);finite &= np.isfinite(lengths)
            zero=finite & (lengths==0);valid=finite & ~zero
            out=np.zeros_like(centered,dtype=np.float32);out[valid]=centered[valid]/lengths[valid,None]
        normalize_samples.append({'step':context['step'],'layer':context['layer'],'stage':context['stage'],
                                  'projection_cpu_submit_ms':projected_ms,'projection_d2h_wall_ms':d2h_ms,
                                  'numpy_center_normalize_wall_ms':_now_ms(started)})
        return out,valid,zero

    def finite(value):
        if not context['active']: return old_finite(value)
        t=time.perf_counter_ns()
        with torch.profiler.record_function('noextra.semantic_finite_check'):
            result=old_finite(value)
        finite_samples.append({'step':context['step'],'layer':context['layer'],'stage':context['stage'],
                               'finite_check_wall_ms':_now_ms(t)})
        return result

    old._normalized_projected=normalized;old._finite=finite
    profiler=None;window=None;traces=[]
    try:
        with torch.inference_mode():
            for step in range(count):
                check_lease(lease)
                if step in (0,count-8):
                    window='early' if step==0 else 'late'
                    profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True)
                    profiler.__enter__()
                active=step<8 or step>=count-8
                context.update(active=active,step=step,layer=None,stage='maintenance')
                proxy.active=active;runtime.profile=active
                m0=record['ffn'][step,0].to(gate.device)  # replay preparation, outside measured boundary
                t=time.perf_counter_ns();runtime.begin_token(step);runtime.reveal('ffn',0,m0)
                maintenance_ms=_now_ms(t)
                for layer in LAYERS:
                    context.update(layer=layer,stage='first')
                    a_current=record['a'][step,layer-1].to(gate.device)  # replay preparation
                    z=record['router_residual'][step,layer-2].to(gate.device)  # replay preparation
                    t=time.perf_counter_ns();runtime.reveal('a',layer-1,a_current);maintenance_ms+=_now_ms(t)
                    t=time.perf_counter_ns()
                    with torch.profiler.record_function('noextra.first'):
                        first=runtime.first(layer,z)
                    first_wall=_now_ms(t)
                    if active:
                        for x in proxy.flush_samples():timing.append({'step':step,'layer':layer,'stage':'first',**x})
                        timing.append({'step':step,'layer':layer,'stage':'first','kind':'event','wall_ms':first_wall,**(first.get('profile') or {})})
                    context['stage']='corrected'
                    m_current=record['ffn'][step,layer-1].to(gate.device)  # replay preparation
                    t=time.perf_counter_ns();runtime.reveal('ffn',layer-1,m_current);maintenance_ms+=_now_ms(t)
                    t=time.perf_counter_ns()
                    with torch.profiler.record_function('noextra.corrected'):
                        corrected=runtime.correct(layer,z,m_current)
                    corrected_wall=_now_ms(t)
                    if active:
                        for x in proxy.flush_samples():timing.append({'step':step,'layer':layer,'stage':'corrected',**x})
                        timing.append({'step':step,'layer':layer,'stage':'corrected','kind':'event','wall_ms':corrected_wall,**(corrected.get('profile') or {})})
                context.update(layer=None,stage='history_commit')
                a_final=record['a'][step,26].to(gate.device)  # replay preparation
                t=time.perf_counter_ns();runtime.reveal('a',26,a_final);maintenance_ms+=_now_ms(t)
                t=time.perf_counter_ns()
                with torch.profiler.record_function('noextra.history_commit'):
                    runtime.finish_token()
                if active:
                    for x in proxy.flush_samples():timing.append({'step':step,'layer':None,'stage':'history_commit',**x})
                    timing.append({'step':step,'layer':None,'stage':'history_commit','kind':'maintenance',
                                   'reveal_wall_ms':maintenance_ms,'commit_wall_ms':_now_ms(t)})
                    profiler.step()
                if step in (7,count-1):
                    profiler.__exit__(None,None,None)
                    trace=output/('torch_profile_'+window+'.json')
                    v2_budget(64<<20,limit_bytes=LIMIT);profiler.export_chrome_trace(str(trace))
                    traces.append(trace.name);operators.extend(_profiler_events(profiler,window));profiler=None
    finally:
        if profiler is not None:profiler.__exit__(None,None,None)
        bank.gate=gate;old._normalized_projected=old_norm;old._finite=old_finite
    check_lease(lease);v2_budget(8<<20,limit_bytes=LIMIT)
    for name,value in [('component_samples.json',timing),('query_samples.json',normalize_samples),
                       ('finite_samples.json',finite_samples),('operator_summary.json',operators)]:
        atomic_json(output/name,value)
    names=['component_samples.json','query_samples.json','finite_samples.json','operator_summary.json',*traces]
    result={'passed':True,'identity':identity,'request_id':rid,'decode_steps':count,'window_steps':8,
            'profiled_windows':['early','late'],'input_placement':'gpu_current_simulated_from_trace','replay_preparation_note':'Trace H2D preparation lies outside component wall boundaries and is not real decode cost. The profiler trace includes those preparation copies.','consumer':'cpu','candidate_row_handoff':'not_applicable_cpu_argmax',
            'semantic_finite_check':'required for nonfinite-composed-state fallback',
            'profiling_synchronization':'independent instrumented pass; event synchronizations are not used in main timing',
            'setup':setup,'outputs':{name:sha_file(output/name) for name in names},'completed_at':now()}
    check_lease(lease);atomic_json(marker,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        if job.get('mode')=='profile_live': result=profile(job)
        elif job.get('mode')=='benchmark': result=benchmark(job)
        else: raise ValueError('Expected profile or benchmark mode')
        print(json.dumps(result,ensure_ascii=False,sort_keys=True),flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__=='__main__':main()
