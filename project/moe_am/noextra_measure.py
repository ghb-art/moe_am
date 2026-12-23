"""Independent profiling, replay timing and memory inventory for no-extra storage.

This worker must be launched only by the guarded controller. It shares the
original immutable history and one three-key bank and creates one request view
at a time. Profiling is a distinct pass, never mixed into timing samples.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import tracemalloc
import uuid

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
            if isinstance(base.base, torch.Tensor):
                storage=base.base.untyped_storage()
                key=('torch',str(base.base.device),int(storage.data_ptr()),int(storage.nbytes()))
                seen[key]=int(storage.nbytes())
            else:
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


class HeapTracker:
    """Read the independent LD_PRELOAD glibc tracker, or fail closed."""
    def __init__(self):
        self.library=ctypes.CDLL(None)
        names=('noextra_heap_live_bytes','noextra_heap_peak_bytes','noextra_heap_entries',
               'noextra_heap_instrumentation_bytes','noextra_heap_unknown_frees',
               'noextra_heap_overflow_events','noextra_heap_realloc_upper_bounds')
        try:
            for name in names:getattr(self.library,name).restype=ctypes.c_size_t
            self.library.noextra_heap_reset_peak.restype=None
        except AttributeError as exc:
            raise RuntimeError('Diagnostic heap tracker was not preloaded; no memory acceptance') from exc

    def reset(self): self.library.noextra_heap_reset_peak()

    def snapshot(self):
        return {'live':self.library.noextra_heap_live_bytes(),'peak':self.library.noextra_heap_peak_bytes(),
                'entries':self.library.noextra_heap_entries(),'unknown_frees':self.library.noextra_heap_unknown_frees(),
                'overflow_events':self.library.noextra_heap_overflow_events(),
                'realloc_upper_bounds':self.library.noextra_heap_realloc_upper_bounds(),
                'instrumentation_bytes':self.library.noextra_heap_instrumentation_bytes()}


class _VersionBank:
    """Adapt a single shared bank to the unchanged replay timing harness."""
    def __init__(self, bank, version, enabled=()):
        self.bank, self.version, self.enabled = bank, version, tuple(enabled)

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
        return candidate_for_request(self.bank, record, version=self.version, enabled=self.enabled,
                                     capacity=capacity, audit=False)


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


def _require_equivalence(root, version, enabled):
    from . import noextra_equivalence, noextra_candidates, local_cross_layer_index
    receipt = read_json(root/'equivalence'/version/'full'/'complete.json')
    if (not receipt.get('passed') or receipt.get('requests') != 50 or receipt.get('events') != 80000
            or receipt.get('version')!=version or receipt.get('enabled')!=enabled):
        raise ValueError('Full 50-request equivalence required for ' + version)
    prior=Path('/opt/moe/data/results/local_cross_layer_optimized_v1')
    expected=digest({'version':version,'enabled':enabled,'binding':receipt['binding'],
                     'prior_complete_sha256':sha_file(prior/'equivalence'/'complete.json'),
                     'A_index_sha256':sha_file(local_cross_layer_index.__file__),
                     'candidate_sha256':sha_file(noextra_candidates.__file__),
                     'audit_sha256':sha_file(noextra_equivalence.__file__)})
    if receipt.get('identity')!=expected:
        raise ValueError('Equivalence identity no longer matches current sources')
    return sha_file(root/'equivalence'/version/'full'/'complete.json')


def memory_folder(root, version, job, *, check_repeat=True):
    """Separate baseline per candidate for an independently paired repeat."""
    trial_set=job.get('trial_set','primary')
    if trial_set not in ('primary','repeat1') or version not in VERSIONS:
        raise ValueError('Invalid memory trial set or version')
    if trial_set=='primary':
        if job.get('repeat_target') is not None:raise ValueError('Primary run has no repeat target')
        return Path(root)/'memory'/version
    target=job.get('repeat_target',version if version!='A' else None)
    if target not in ('B','C','D') or (version!='A' and target!=version):
        raise ValueError('Repeat A requires repeat_target and candidate must match it')
    if check_repeat:
        path=Path(root)/'memory'/target/'comparison.complete.json'
        receipt=read_json(path)
        if not receipt.get('passed') or receipt.get('version')!=target or receipt.get('needs_repeat') is not True:
            raise ValueError('Repeat requires observed primary peak increase for this candidate')
    return Path(root)/'memory'/version/('repeat1_'+target if version=='A' else 'repeat1')


def benchmark(job):
    """Three-round fixed replay. All methods use one raw history and shared bank."""
    import torch
    from .local_opt_benchmark import replay
    from . import noextra_candidates as implementation
    root = Path(job['output_dir']).resolve(); lease = job['lease_path']
    versions = job.get('versions', ['A'])
    if not isinstance(versions, list) or not versions or len(set(versions)) != len(versions) or any(v not in VERSIONS for v in versions):
        raise ValueError('versions must be a nonempty unique subset of A/B/C/D')
    enabled = job.get('enabled_by_version')
    if (not isinstance(enabled,dict) or set(enabled)!=set(versions)
            or any(not isinstance(x,list) or len(x)!=len(set(x)) or any(c not in ('B','C','D') for c in x)
                   for x in enabled.values()) or ('A' in enabled and enabled['A'])):
        raise ValueError('Explicit enabled_by_version map is required; no implicit cumulative changes')
    equi = {v: _require_equivalence(root, v, enabled[v]) for v in versions}
    pre, records, gate, bank, binding, setup = _context(job)
    by_id = {r['id']: r for r in records}; chosen = pre['timing_request_ids']
    rounds = int(job.get('rounds', 3))
    if rounds < 3: raise ValueError('At least three rounds required')
    identity = digest({'source': binding, 'versions': versions, 'enabled_by_version':enabled, 'rounds': rounds,
                       'implementation_sha': sha_file(implementation.__file__),
                       'measurement_sha': sha_file(__file__), 'equi': equi,
                       'precheck_sha': sha_file(job['source_precheck_path'])})
    output = root/'benchmark'/('-'.join(versions)); output.mkdir(parents=True, exist_ok=True)
    inventory = {}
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
                staging=folder/('.trial_data_'+uuid.uuid4().hex);staging.mkdir()
                files=[(staging/name).open('w',encoding='utf-8',newline='')
                       for name in ('events.csv','tokens.csv','requests.csv')]
                writers=[None,None,None]
                try:
                    for v in versions:
                        replay(by_id[rid], gate, 'optimized_local', shared=_VersionBank(bank,v,enabled[v]),
                               kind='warmup', steps=8, lease_path=lease)
                    for round_id in range(rounds):
                        for v in versions[round_id % len(versions):] + versions[:round_id % len(versions)]:
                            e, t, total = replay(by_id[rid], gate, 'optimized_local', shared=_VersionBank(bank,v,enabled[v]),
                                                 round_id=round_id, kind='main', lease_path=lease)
                            for item in e: item['method'] = v
                            for item in t: item['method'] = v
                            data=(e,t,[{'request_id':rid,'method':v,'round':round_id,'request_wall_ms':total}])
                            for j,group in enumerate(data):
                                if not group:raise ValueError('Missing timing samples')
                                if writers[j] is None:
                                    writers[j]=csv.DictWriter(files[j],fieldnames=list(group[0]));writers[j].writeheader()
                                writers[j].writerows(group)
                            # Release each trial before constructing another request view.
                            del e,t,data
                    for file in files:file.flush();os.fsync(file.fileno())
                finally:
                    for file in files:file.close()
                check_lease(lease); v2_budget(16 << 20, limit_bytes=LIMIT)
                for name in ('events.csv','tokens.csv','requests.csv'):(staging/name).replace(folder/name)
                staging.rmdir()
                entry = {'passed':True,'identity':identity,'request_id':rid,'rounds':rounds,
                         'outputs':{n:sha_file(folder/n) for n in ('events.csv','tokens.csv','requests.csv')}}
                atomic_json(receipt_path,entry)
            inventory[folder.name] = sha_file(receipt_path)
            print(json.dumps({'phase':'benchmark','request_id':rid}),flush=True)
    if len(inventory) != 5: raise ValueError('Incomplete benchmark')
    # Consolidation and summaries occur only after every timed trial completes.
    all_events, all_tokens, all_requests = [], [], []
    for folder_name in inventory:
        folder=output/'requests'/folder_name
        for name, target in [('events.csv',all_events),('tokens.csv',all_tokens),('requests.csv',all_requests)]:
            with (folder/name).open(encoding='utf-8',newline='') as stream: target.extend(csv.DictReader(stream))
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
                     'precheck_sha':sha_file(job['source_precheck_path']),'window_steps':8})
    output=root/'profile';output.mkdir(parents=True,exist_ok=True);marker=output/'complete.json'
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
                t=time.perf_counter_ns();runtime.begin_token(step);runtime.reveal('ffn',0,record['ffn'][step,0])
                maintenance_ms=_now_ms(t)
                for layer in LAYERS:
                    context.update(layer=layer,stage='first')
                    t=time.perf_counter_ns();runtime.reveal('a',layer-1,record['a'][step,layer-1]);maintenance_ms+=_now_ms(t)
                    z=record['router_residual'][step,layer-2]
                    t=time.perf_counter_ns()
                    with torch.profiler.record_function('noextra.first'):
                        first=runtime.first(layer,z)
                    first_wall=_now_ms(t)
                    if active:
                        for x in proxy.flush_samples():timing.append({'step':step,'layer':layer,'stage':'first',**x})
                        timing.append({'step':step,'layer':layer,'stage':'first','kind':'event','wall_ms':first_wall,**(first.get('profile') or {})})
                    context['stage']='corrected'
                    t=time.perf_counter_ns();runtime.reveal('ffn',layer-1,record['ffn'][step,layer-1]);maintenance_ms+=_now_ms(t)
                    t=time.perf_counter_ns()
                    with torch.profiler.record_function('noextra.corrected'):
                        corrected=runtime.correct(layer,z,record['ffn'][step,layer-1])
                    corrected_wall=_now_ms(t)
                    if active:
                        for x in proxy.flush_samples():timing.append({'step':step,'layer':layer,'stage':'corrected',**x})
                        timing.append({'step':step,'layer':layer,'stage':'corrected','kind':'event','wall_ms':corrected_wall,**(corrected.get('profile') or {})})
                context.update(layer=None,stage='history_commit')
                t=time.perf_counter_ns();runtime.reveal('a',26,record['a'][step,26]);maintenance_ms+=_now_ms(t)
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
            'profiled_windows':['early','late'],'consumer':'cpu','candidate_row_handoff':'not_applicable_cpu_argmax',
            'semantic_finite_check':'required for nonfinite-composed-state fallback',
            'profiling_synchronization':'independent instrumented pass; event synchronizations are not used in main timing',
            'setup':setup,'outputs':{name:sha_file(output/name) for name in names},'completed_at':now()}
    check_lease(lease);atomic_json(marker,result);return result


def memory_capture(job):
    """Dedicated diagnostic process; never use these timings as benchmarks."""
    import torch
    from .noextra_candidates import candidate_for_request
    root=Path(job['output_dir']).resolve();lease=job['lease_path'];version=job.get('version');enabled=job.get('enabled')
    req_index=job.get('request_index')
    if type(req_index) is not int or not 0<=req_index<5:raise ValueError('request_index must be 0..4')
    if version not in VERSIONS or not isinstance(enabled,list) or len(enabled)!=len(set(enabled)):
        raise ValueError('Explicit version and enabled features required')
    if version=='A' and enabled:raise ValueError('A cannot enable candidate features')
    if any(v not in ('B','C','D') for v in enabled):raise ValueError('Invalid enabled features')
    equi=_require_equivalence(root,version,enabled)
    tracker=HeapTracker()
    preload=os.environ.get('LD_PRELOAD','')
    if 'noextra_heaptrack.so' not in preload:raise ValueError('Diagnostic tracker must be preloaded at process startup')
    if os.environ.get('NOEXTRA_SYSCALL_TRACE')!='1':raise ValueError('strace syscall capture must be explicitly enabled')
    pre,records,gate,bank,binding,setup=_context(job);byid={r['id']:r for r in records}
    from . import noextra_candidates
    identity=digest({'version':version,'enabled':enabled,'source':binding,'equivalence_sha':equi,
                     'measurement_sha':sha_file(__file__),'candidate_sha':sha_file(noextra_candidates.__file__),
                     'heap_source_sha':sha_file(Path(__file__).with_name('noextra_heaptrack.c')),
                     'precheck_sha':sha_file(job['source_precheck_path']),'rounds':3,'request_index':req_index,
                     'trial_set':job.get('trial_set','primary'),'repeat_target':job.get('repeat_target')})
    output=memory_folder(root,version,job)/'requests'/str(req_index);output.mkdir(parents=True,exist_ok=True);receipt_path=output/'capture.complete.json'
    if receipt_path.is_file():
        entry=read_json(receipt_path)
        if entry.get('identity')!=identity or not entry.get('passed') or sha_file(output/'events.csv')!=entry.get('events_sha256'):
            raise ValueError('Existing memory capture differs')
        return entry
    check_lease(lease);v2_budget(128<<20,limit_bytes=LIMIT)
    target=output/'events.csv';partial=output/'.events.csv.partial';marker_fd=os.open('/dev/null',os.O_WRONLY)
    sampler=[];inventory=[];count=0;native_allocator_maps=set();attempt_id=uuid.uuid4().hex
    tracemalloc.start(1)
    fields=['request_id','round','decode_step','layer','stage','event_id','attempt_id','heap_before_bytes',
            'heap_peak_increment_bytes','heap_live_after_bytes','heap_unknown_free_delta',
            'heap_overflow_delta','heap_realloc_upper_bound_delta','python_numpy_peak_increment_bytes',
            'cuda_allocated_before_bytes','cuda_reserved_before_bytes','cuda_allocated_peak_increment_bytes',
            'cuda_reserved_peak_increment_bytes']
    try:
        with partial.open('w',encoding='utf-8',newline='') as stream,torch.inference_mode():
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for req_index,rid in enumerate(pre['timing_request_ids']):
                if req_index!=job['request_index']:continue
                rec=byid[rid]
                for round_id in range(3):
                    check_lease(lease);before_view=memory_snapshot()
                    rows=[]
                    def measure(step,layer,stage,fn):
                        nonlocal count
                        event_id=f'{req_index}:{round_id}:{step}:{layer}:{stage}'
                        before_marker=('NOEXTRA_MEM|'+version+'|'+attempt_id+'|'+event_id+'|BEGIN\n').encode()
                        after_marker=('NOEXTRA_MEM|'+version+'|'+attempt_id+'|'+event_id+'|END\n').encode()
                        os.write(marker_fd,before_marker)
                        before=tracker.snapshot();tracker.reset()
                        py_before=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak()
                        gpu_before=int(torch.cuda.memory_allocated());reserved_before=int(torch.cuda.memory_reserved())
                        torch.cuda.reset_peak_memory_stats()
                        result=fn()
                        gpu_peak=int(torch.cuda.max_memory_allocated());reserved_peak=int(torch.cuda.max_memory_reserved())
                        py_peak=tracemalloc.get_traced_memory()[1];after=tracker.snapshot()
                        os.write(marker_fd,after_marker)
                        rows.append({'request_id':rid,'round':round_id,'decode_step':step,'layer':layer,'stage':stage,
                           'event_id':event_id,'attempt_id':attempt_id,'heap_before_bytes':before['live'],
                           'heap_peak_increment_bytes':max(0,after['peak']-before['live']),
                           'heap_live_after_bytes':after['live'],'heap_unknown_free_delta':after['unknown_frees']-before['unknown_frees'],
                           'heap_overflow_delta':after['overflow_events']-before['overflow_events'],
                           'heap_realloc_upper_bound_delta':after['realloc_upper_bounds']-before['realloc_upper_bounds'],
                           'python_numpy_peak_increment_bytes':max(0,py_peak-py_before),
                           'cuda_allocated_before_bytes':gpu_before,'cuda_reserved_before_bytes':reserved_before,
                           'cuda_allocated_peak_increment_bytes':max(0,gpu_peak-gpu_before),
                           'cuda_reserved_peak_increment_bytes':max(0,reserved_peak-reserved_before)})
                        count+=1
                        return result
                    runtime=measure(-1,0,'view_create',lambda:candidate_for_request(
                        bank,rec,version=version,enabled=enabled,capacity=64,audit=False))
                    view=storage_inventory(shared_keys=bank.keys,offline=runtime.offline,online=runtime.online)
                    after_view=memory_snapshot()
                    inventory.append({'request_id':rid,'round':round_id,'before_view':before_view,
                                      'after_view':after_view,'storage':view})
                    for step in range(int(rec['a'].shape[0])):
                        # The external strace log grows while the child runs.
                        # Keep a 128 MiB allowance for the next token's
                        # instrumentation and fail closed before new output.
                        check_lease(lease);v2_budget(128<<20,limit_bytes=LIMIT);runtime.begin_token(step)
                        # The live decoder delivers each current branch on the
                        # model device; reveal in that order, outside the
                        # event's incremental allocation window. History stays
                        # in its original CPU storage.
                        m0=rec['ffn'][step,0].to(gate.device);runtime.reveal('ffn',0,m0);del m0
                        for layer in LAYERS:
                            a=rec['a'][step,layer-1].to(gate.device);runtime.reveal('a',layer-1,a);del a
                            z=rec['router_residual'][step,layer-2].to(gate.device)
                            first=measure(step,layer,'first',lambda:runtime.first(layer,z))
                            if step==0 and layer==2:
                                inventory[-1]['first_event_storage']=storage_inventory(attention_cache=runtime.events)
                            # SerialObserver does not retain a prediction
                            # result between the two trigger points.
                            del first
                            true_m=rec['ffn'][step,layer-1].to(gate.device);runtime.reveal('ffn',layer-1,true_m)
                            corrected=measure(step,layer,'corrected',lambda:runtime.correct(layer,z,true_m))
                            del corrected,true_m,z
                        a=rec['a'][step,26].to(gate.device);runtime.reveal('a',26,a);del a
                        measure(step,0,'commit',runtime.finish_token)
                        writer.writerows(rows);rows.clear()
                    after_run=memory_snapshot()
                    # Keep precisely one request view live; the holder makes
                    # destruction itself part of the measured release window.
                    holder=[runtime];del runtime
                    def release_view():
                        holder.clear()
                        import gc;gc.collect()
                    measure(-1,0,'view_release',release_view)
                    after_release=memory_snapshot()
                    writer.writerows(rows);rows.clear()
                    sampler.append({'request_id':rid,'round':round_id,'before':before_view,'after_view':after_view,
                                    'after_run':after_run,'after_release':after_release})
                    print(json.dumps({'stage':'memory_capture','version':version,'request_id':rid,'round':round_id}),flush=True)
            stream.flush();os.fsync(stream.fileno())
    finally:
        tracemalloc.stop();os.close(marker_fd)
    for line in Path('/proc/self/maps').read_text().splitlines():
        if any(x in line.lower() for x in ('jemalloc','tcmalloc','mimalloc')):native_allocator_maps.add(line)
    check_lease(lease);v2_budget(partial.stat().st_size+(8<<20),limit_bytes=LIMIT);partial.replace(target)
    atomic_json(output/'storage_inventory.json',inventory);atomic_json(output/'rss_pss_samples.json',sampler)
    receipt={'passed':True,'capture_only':True,'comparison_passed':False,'version':version,'enabled':enabled,
             'identity':identity,'requests':1,'request_index':job['request_index'],'attempt_id':attempt_id,
             'trial_set':job.get('trial_set','primary'),'repeat_target':job.get('repeat_target'),
             'rounds':3,'events':count,'events_sha256':sha_file(target),
             'binding':binding,'equivalence_sha256':equi,'candidate_sha256':sha_file(noextra_candidates.__file__),
             'measurement_sha256':sha_file(__file__),'heap_source_sha256':sha_file(Path(__file__).with_name('noextra_heaptrack.c')),
             'precheck_sha256':sha_file(job['source_precheck_path']),
             'storage_sha256':sha_file(output/'storage_inventory.json'),'rss_pss_sha256':sha_file(output/'rss_pss_samples.json'),
             'tracer_instrumentation_bytes':tracker.snapshot()['instrumentation_bytes'],
             'detected_other_allocators':sorted(native_allocator_maps),
             'coverage_note':'Heap tracker covers interposed glibc allocation symbols; strace must separately audit direct mmap/brk; unknown custom/static allocators remain a limitation.',
             'setup':setup,'completed_at':now()}
    check_lease(lease);atomic_json(receipt_path,receipt);return receipt


_MARKER=re.compile(r'NOEXTRA_MEM\|([ABCD])\|([a-f0-9]{32})\|(\d+:\d+:-?\d+:\d+:(?:first|corrected|commit|view_create|view_release))\|(BEGIN|END)')
_MMAP=re.compile(r'\bmmap2?\([^,]*,\s*(\d+),.*\)\s+=\s+(0x[0-9a-fA-F]+)')
_MREMAP=re.compile(r'\bmremap\([^,]*,\s*(\d+),\s*(\d+),.*\)\s+=\s+(0x[0-9a-fA-F]+)')
_BRK=re.compile(r'\bbrk\([^)]*\)\s+=\s+(0x[0-9a-fA-F]+)')


def parse_syscalls(path,version,attempt_id=None):
    """Conservative positive mmap/brk growth bracketed by each event marker.

    Summing positive mappings without subtracting frees is an upper bound, not
    a measured resident-memory peak. Ambiguous unfinished calls fail coverage.
    """
    events={};active=None;last_brk=None;errors=[];lines=0
    with Path(path).open(encoding='utf-8',errors='replace') as stream:
        for line in stream:
            lines+=1;mark=_MARKER.search(line)
            if mark:
                marker_version,marker_attempt,event_id,kind=mark.groups()
                if marker_version!=version:errors.append('mixed_version_marker');continue
                if attempt_id is not None and marker_attempt!=attempt_id:
                    active=None;continue
                if kind=='BEGIN':
                    if active is not None:errors.append('overlapping_event_markers')
                    if event_id in events:errors.append('duplicate_event_marker')
                    active=event_id;events[event_id]={'mapping_positive_bytes_upper_bound':0,'syscall_count':0,'ambiguous':0}
                else:
                    if active!=event_id:errors.append('unpaired_event_marker')
                    active=None
                continue
            is_memory=(any(x in line for x in ('mmap(', 'mmap2(', 'munmap(', 'mremap(', 'brk('))
                       or re.search(r'<\.\.\. (?:mmap|mmap2|munmap|mremap|brk) resumed>',line) is not None)
            if not is_memory:continue
            if active is not None:
                events[active]['syscall_count']+=1
                if '<unfinished ...>' in line or '<... ' in line:
                    events[active]['ambiguous']+=1
            match=_BRK.search(line)
            if match:
                new=int(match.group(1),16)
                if active is not None and last_brk is not None and new>last_brk:
                    events[active]['mapping_positive_bytes_upper_bound']+=new-last_brk
                last_brk=new;continue
            if active is None:continue
            match=_MMAP.search(line)
            if match:
                events[active]['mapping_positive_bytes_upper_bound']+=int(match.group(1));continue
            match=_MREMAP.search(line)
            if match:
                # Without following kernel page/mapping lifetimes, the moved
                # mapping can overlap the original; the whole new size is a
                # conservative upper bound even when the old size is larger.
                events[active]['mapping_positive_bytes_upper_bound']+=int(match.group(2))
    if active is not None:errors.append('incomplete_last_event')
    if any(e['ambiguous'] for e in events.values()):errors.append('unfinished_or_resumed_memory_syscall')
    return {'events':events,'event_count':len(events),'lines':lines,'errors':sorted(set(errors)),
            'interpretation':'sum of positive mmap/mremap/brk sizes per event; no frees subtracted'}


def memory_merge(job):
    """Publish exactly the five individually committed request captures."""
    root=Path(job['output_dir']).resolve();version=job.get('version');enabled=job.get('enabled');lease=job['lease_path']
    if root!=ROOT.resolve() or version not in VERSIONS or job.get('result_limit_bytes')!=LIMIT:
        raise ValueError('Invalid memory merge identity')
    _require_equivalence(root,version,enabled)
    pre=read_json(job['source_precheck_path']);output=memory_folder(root,version,job)
    req_receipts={}; rows=[];inventory=[];sampler=[];allocators=set();events=0
    for i,rid in enumerate(pre['timing_request_ids']):
        check_lease(lease);folder=output/'requests'/str(i);path=folder/'capture.complete.json';r=read_json(path)
        if (not r.get('passed') or r.get('version')!=version or r.get('enabled')!=enabled
                or r.get('requests')!=1 or r.get('request_index')!=i or r.get('rounds')!=3
                or r.get('trial_set','primary')!=job.get('trial_set','primary')
                or r.get('repeat_target')!=job.get('repeat_target')
                or r.get('measurement_sha256')!=sha_file(__file__)
                or r.get('heap_source_sha256')!=sha_file(Path(__file__).with_name('noextra_heaptrack.c'))
                or r.get('precheck_sha256')!=sha_file(job['source_precheck_path'])):
            raise ValueError('Invalid request capture identity')
        for name,field in [('events.csv','events_sha256'),('storage_inventory.json','storage_sha256'),('rss_pss_samples.json','rss_pss_sha256')]:
            if sha_file(folder/name)!=r[field]:raise ValueError('Changed request memory capture '+name)
        with (folder/'events.csv').open(encoding='utf-8',newline='') as stream:
            values=list(csv.DictReader(stream))
        if len(values)!=r['events'] or any(x['request_id']!=rid or x['attempt_id']!=r['attempt_id'] for x in values):
            raise ValueError('Request memory sample coordinates differ')
        rows.extend(values);events+=len(values);inventory.extend(read_json(folder/'storage_inventory.json'))
        sampler.extend(read_json(folder/'rss_pss_samples.json'));allocators.update(r['detected_other_allocators'])
        req_receipts[str(i)]=sha_file(path)
    v2_budget(64<<20,limit_bytes=LIMIT)
    _csv(output/'events.csv',rows);atomic_json(output/'storage_inventory.json',inventory);atomic_json(output/'rss_pss_samples.json',sampler)
    merged_identity=digest({'version':version,'enabled':enabled,'request_receipts':req_receipts,
                            'trial_set':job.get('trial_set','primary'),'repeat_target':job.get('repeat_target'),
                            'precheck_sha256':sha_file(job['source_precheck_path'])})
    entry={'passed':True,'capture_only':True,'comparison_passed':False,'version':version,'enabled':enabled,
           'trial_set':job.get('trial_set','primary'),'repeat_target':job.get('repeat_target'),
           'identity':merged_identity,
           'requests':5,'rounds':3,'events':events,'events_sha256':sha_file(output/'events.csv'),
           'request_receipts':req_receipts,'storage_sha256':sha_file(output/'storage_inventory.json'),
           'rss_pss_sha256':sha_file(output/'rss_pss_samples.json'),'detected_other_allocators':sorted(allocators),
           'completed_at':now()}
    check_lease(lease);atomic_json(output/'capture.complete.json',entry);return entry


def memory_analyze(job):
    """Combine completed heap capture and syscall trace; do not claim full coverage."""
    root=Path(job['output_dir']).resolve();version=job.get('version');lease=job['lease_path']
    if root!=ROOT.resolve() or version not in VERSIONS or job.get('result_limit_bytes')!=LIMIT:
        raise ValueError('Invalid memory analysis identity')
    output=memory_folder(root,version,job);capture=read_json(output/'capture.complete.json');check_lease(lease)
    if not capture.get('passed') or capture.get('version')!=version or sha_file(output/'events.csv')!=capture['events_sha256']:
        raise ValueError('Invalid captured memory samples')
    parsed={'event_count':0,'lines':0,'errors':[],'interpretation':'sum of positive mmap/mremap/brk sizes per event; no frees subtracted'}
    markers={};traces={}
    for i in range(5):
        folder=output/'requests'/str(i);r=read_json(folder/'capture.complete.json');trace_path=folder/'syscalls.log'
        if not trace_path.is_file():raise ValueError('Completed strace log required: '+str(i))
        part=parse_syscalls(trace_path,version,r['attempt_id']);part_events=part.pop('events')
        if set(markers)&set(part_events):raise ValueError('Duplicate event ids across committed request traces')
        markers.update(part_events);parsed['event_count']+=part['event_count'];parsed['lines']+=part['lines']
        parsed['errors'].extend(part['errors']);traces[str(i)]=sha_file(trace_path)
    with (output/'events.csv').open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
    if len(rows)!=capture['events']:raise ValueError('Memory event count differs')
    if len(markers)!=len(rows) or any(r['event_id'] not in markers for r in rows):
        parsed['errors'].append('event_marker_count_or_identity_mismatch')
    for row in rows:
        m=markers.get(row['event_id'],{})
        row['mapping_positive_bytes_upper_bound']=m.get('mapping_positive_bytes_upper_bound','')
        row['memory_syscall_count']=m.get('syscall_count','')
        row['ambiguous_syscall_count']=m.get('ambiguous','')
    _csv(output/'events_with_syscalls.csv',rows)
    unknown=sum(int(r['heap_unknown_free_delta']) for r in rows)
    overflow=sum(int(r['heap_overflow_delta']) for r in rows)
    if unknown:parsed['errors'].append('untracked_glibc_frees')
    if overflow:parsed['errors'].append('heap_tracker_table_overflow')
    if capture.get('detected_other_allocators'):parsed['errors'].append('other_allocator_library_detected')
    parsed['errors']=sorted(set(parsed['errors']))
    # Without an audited complete inventory of allocator implementations,
    # custom pools can suballocate preexisting arenas without malloc/mmap.
    # Measurements remain useful; the strict gate must not silently pass.
    coverage={'glibc_malloc':not unknown and not overflow,'direct_syscall':not parsed['errors'],
              'custom_static_allocator':'not_verified',
              'note':'strace observes syscalls and the tracker interposes glibc APIs; a custom suballocator can reuse an existing arena without either event.'}
    atomic_json(output/'syscall_audit.json',parsed)
    entry={'passed':True,'comparison_passed':False,'version':version,'enabled':capture['enabled'],
           'trial_set':job.get('trial_set','primary'),'repeat_target':job.get('repeat_target'),
           'identity':capture['identity'],'requests':capture['requests'],'rounds':capture['rounds'],
           'events':capture['events'],'coverage':coverage,'rejection_reason':'custom_static_allocator_coverage_unverified',
           'capture_sha256':sha_file(output/'capture.complete.json'),'strace_sha256':traces,
           'outputs':{name:sha_file(output/name) for name in ('events_with_syscalls.csv','syscall_audit.json','storage_inventory.json','rss_pss_samples.json')},
           'completed_at':now()}
    check_lease(lease);v2_budget(limit_bytes=LIMIT);atomic_json(output/'complete.json',entry);return entry


def memory_compare(job):
    """Compare matched independent diagnostic events with A; fail closed on coverage."""
    root=Path(job['output_dir']).resolve();version=job.get('version');lease=job['lease_path']
    if root!=ROOT.resolve() or version not in ('B','C','D') or job.get('result_limit_bytes')!=LIMIT:
        raise ValueError('Candidate comparison requires the dedicated output and B/C/D')
    check_lease(lease);trial_set=job.get('trial_set','primary')
    candidate=memory_folder(root,version,job)
    a_job={'trial_set':trial_set}
    if trial_set=='repeat1':a_job['repeat_target']=version
    base=memory_folder(root,'A',a_job)
    a=read_json(base/'complete.json');b=read_json(candidate/'complete.json')
    if not a.get('passed') or not b.get('passed') or a.get('version')!='A' or b.get('version')!=version:
        raise ValueError('Both analyzed captures must complete')
    for folder,receipt in ((base,a),(candidate,b)):
        for name,expected in receipt['outputs'].items():
            if sha_file(folder/name)!=expected:raise ValueError('Changed memory analysis output')
    def event_map(folder):
        with (folder/'events_with_syscalls.csv').open(encoding='utf-8',newline='') as stream:
            values=list(csv.DictReader(stream))
        result={r['event_id']:r for r in values}
        if len(result)!=len(values):raise ValueError('Duplicate memory event coordinate')
        return result
    first,second=event_map(base),event_map(candidate)
    if set(first)!=set(second) or len(first)!=a['events'] or len(second)!=b['events']:
        raise ValueError('Memory event samples are not paired')
    metrics=('heap_peak_increment_bytes','python_numpy_peak_increment_bytes',
             'cuda_allocated_peak_increment_bytes','cuda_reserved_peak_increment_bytes')
    differences={name:{'increased_events':0,'max_increase_bytes':0} for name in metrics}
    conservative={'increased_events':0,'max_increase_bytes':0}
    missing=0
    for key,ref in first.items():
        cand=second[key]
        for name in metrics:
            if not ref.get(name) or not cand.get(name):missing+=1;continue
            delta=int(cand[name])-int(ref[name])
            if delta>0:
                differences[name]['increased_events']+=1
                differences[name]['max_increase_bytes']=max(differences[name]['max_increase_bytes'],delta)
        mapped=cand.get('mapping_positive_bytes_upper_bound')
        if mapped=='':missing+=1
        else:
            # Conservative upper bound: do not double-count as exact, but
            # require candidate upper bound <= A observed heap peak.
            upper=int(cand['heap_peak_increment_bytes'])+int(mapped)
            delta=upper-int(ref['heap_peak_increment_bytes'])
            if delta>0:
                conservative['increased_events']+=1
                conservative['max_increase_bytes']=max(conservative['max_increase_bytes'],delta)
    def inventory(folder):
        data=read_json(folder/'storage_inventory.json')
        values={(r['request_id'],r['round']):r for r in data}
        if len(values)!=15:raise ValueError('15 request/round storage inventories required')
        return values
    av,bv=inventory(base),inventory(candidate)
    if set(av)!=set(bv):raise ValueError('Unpaired storage inventories')
    storage_growth=[]
    for key in sorted(av):
        for location in ('storage','first_event_storage'):
            for field in ('bytes','cpu_bytes','gpu_bytes'):
                before=av[key].get(location,{}).get(field);after=bv[key].get(location,{}).get(field)
                if before is None or after is None:missing+=1
                elif after>before:storage_growth.append({'request_id':key[0],'round':key[1],
                                                         'location':location,'field':field,'growth_bytes':after-before})
    # Tensor storage excludes Python objects such as request feature sets.
    # Compare glibc heap live deltas around view creation and destruction in
    # the same request/round, in addition to the creation peak in event metrics.
    # Instrumentation/runtime noise prevents interpreting these as exact
    # object sizes; any positive observation requires a paired remeasure.
    view_heap={'paired_windows':0,'missing_windows':0,'retained_increases':[],
               'post_release_increases':[]}
    for request_index in range(5):
        for round_id in range(3):
            keys=[f'{request_index}:{round_id}:-1:0:view_create',
                  f'{request_index}:{round_id}:-1:0:view_release']
            try:
                ac,ar=(first[k] for k in keys);bc,br=(second[k] for k in keys)
                def deltas(create,release):
                    return (int(create['heap_live_after_bytes'])-int(create['heap_before_bytes']),
                            int(release['heap_live_after_bytes'])-int(create['heap_before_bytes']))
                ca,ra=deltas(ac,ar);cb,rb=deltas(bc,br)
            except (KeyError,ValueError,TypeError):
                view_heap['missing_windows']+=1;missing+=1;continue
            view_heap['paired_windows']+=1
            for label,delta in (('retained_increases',cb-ca),('post_release_increases',rb-ra)):
                if delta>0:view_heap[label].append({'request_index':request_index,'round':round_id,
                                                    'increase_bytes':delta})
    coverage={'A':a['coverage'],'candidate':b['coverage']}
    blockers=[]
    if missing:blockers.append('missing_event_or_storage_measurement')
    if storage_growth:blockers.append('persistent_or_attention_storage_increased')
    view_growth=bool(view_heap['retained_increases'] or view_heap['post_release_increases'])
    peak_observed=any(x['increased_events'] for x in differences.values()) or bool(conservative['increased_events']) or view_growth
    if any(x['increased_events'] for x in differences.values()):blockers.append('observed_matched_event_peak_increased')
    if conservative['increased_events']:blockers.append('candidate_conservative_cpu_upper_bound_exceeds_A')
    if view_growth:blockers.append('observed_request_view_heap_live_increased')
    if not a['coverage'].get('glibc_malloc') or not b['coverage'].get('glibc_malloc'):blockers.append('glibc_tracker_incomplete')
    if not a['coverage'].get('direct_syscall') or not b['coverage'].get('direct_syscall'):blockers.append('syscall_coverage_incomplete')
    if a['coverage'].get('custom_static_allocator')!='verified_complete' or b['coverage'].get('custom_static_allocator')!='verified_complete':
        blockers.append('custom_static_allocator_coverage_unverified')
    needs_repeat=bool(trial_set=='primary' and peak_observed)
    status=('awaiting_repeat' if needs_repeat else 'inconclusive_after_repeat' if trial_set=='repeat1' and peak_observed
            else 'incomplete_evidence' if blockers else 'passed')
    result={'passed':True,'comparison_passed':not blockers,'version':version,'enabled':b['enabled'],
            'trial_set':trial_set,'needs_repeat':needs_repeat,'status':status,
            'interpretation':'A positive observed difference is a measurement requiring paired repeat, not by itself proof of an actual memory increase.',
            'paired_events':len(first),'matched_peak_differences':differences,
            'conservative_cpu_upper_bound_difference':conservative,'storage_growth':storage_growth,'view_heap':view_heap,
            'missing_values':missing,'coverage':coverage,'blockers':blockers,
            'A_complete_sha256':sha_file(base/'complete.json'),'candidate_complete_sha256':sha_file(candidate/'complete.json'),
            'completed_at':now()}
    if trial_set=='repeat1':
        primary=root/'memory'/version/'comparison.complete.json'
        p=read_json(primary)
        if not p.get('passed') or p.get('needs_repeat') is not True:raise ValueError('Repeat is not required by primary comparison')
        result['primary_comparison_sha256']=sha_file(primary)
        result['primary_observed_peak_difference']=True
        result['repeat_observed_peak_difference']=peak_observed
        # With only one repeat, a vanished first positive observation remains
        # unresolved unless independent evidence actually rules out growth.
        # Do not silently substitute the repeat for the primary result.
        if not peak_observed:
            result['comparison_passed']=False
            result['status']='initial_peak_disappeared_evidence_insufficient'
            result['blockers'].append('primary_peak_increase_not_ruled_out_by_one_repeat')
    check_lease(lease);v2_budget(8<<20,limit_bytes=LIMIT);atomic_json(candidate/'comparison.complete.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        if job.get('mode')=='profile': result=profile(job)
        elif job.get('mode')=='benchmark': result=benchmark(job)
        elif job.get('mode')=='memory': result=memory_capture(job)
        elif job.get('mode')=='memory_merge': result=memory_merge(job)
        elif job.get('mode')=='memory_analyze': result=memory_analyze(job)
        elif job.get('mode')=='memory_compare': result=memory_compare(job)
        else: raise ValueError('Expected profile, benchmark, memory, memory_merge, memory_analyze or memory_compare mode')
        print(json.dumps(result,ensure_ascii=False,sort_keys=True),flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__=='__main__':main()
