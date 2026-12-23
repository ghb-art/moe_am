"""Read-only prediction instrumentation and bounded GC intervention on real decode.

This diagnostic does not change prediction arithmetic, candidates, native model
computations, CPU quotas, or GPU residency. GC maintenance is explicitly timed
outside the old trial boundary and included in the inclusive service boundary.
"""
from __future__ import annotations

import argparse
from array import array
from contextlib import contextmanager
import gc
import gzip
import json
import os
from pathlib import Path
import threading
import time
import uuid

from .common import atomic_json, check_lease, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/gamma_tail_diagnosis_v1')
EXECUTION = Path('/opt/moe/data/execution/gamma_tail_diagnosis_v1')
REQUESTS = ('gsm8k:test:642', 'gsm8k:test:426')
MODES = ('A-default', 'B-default', 'B-managed')


def protocol():
    return {'requests': list(REQUESTS), 'modes': list(MODES), 'rounds': 3,
            'max_new_tokens': 65, 'warmup_new_tokens': 9, 'seed': 17,
            'gc_managed': 'collect(2) before/after old trial; automatic GC disabled only inside; all maintenance included separately',
            'resource_sample_seconds': .02, 'long_event_threshold_ns': 10_000_000,
            'scope': 'diagnostic causal intervention, not production optimization or full five-request benchmark'}


def overlap_ns(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


class Telemetry:
    def __init__(self):
        self.phase = None
        self.local = threading.local()
        self.spans = SpanBuffer()
        self.collections = []
        self.open_gc = {}
        self.max_entries = self.spans.capacity

    def gc_callback(self, phase, info):
        tid = threading.get_native_id()
        key = (tid, info['generation'])
        if phase == 'start':
            self.open_gc[key] = (time.perf_counter_ns(), time.thread_time_ns(), self.phase,
                                 getattr(self.local, 'event', None))
        elif phase == 'stop':
            start = self.open_gc.pop(key)
            self.collections.append({'start_ns': start[0], 'end_ns': time.perf_counter_ns(),
                'thread_cpu_ns': time.thread_time_ns()-start[1], 'phase': start[2],
                'event': start[3], 'tid': tid, 'generation': info['generation'],
                'collected': info['collected'], 'uncollectable': info['uncollectable']})

    @contextmanager
    def span(self, name, *, always=False):
        key = getattr(self.local, 'event', None)
        if key is None and not always:
            yield
            return
        start, cpu = time.perf_counter_ns(), time.thread_time_ns()
        try:
            yield
        finally:
            end, used = time.perf_counter_ns(), time.thread_time_ns()-cpu
            if len(self.spans) >= self.max_entries:
                raise RuntimeError('Diagnostic span capacity reached; do not drop records')
            self.spans.write(name, key, self.phase, threading.get_native_id(), start, end, used)


class SpanBuffer:
    """A fixed 6.1 MB numeric audit arena, reused after each committed request.

    Avoid retaining one GC-tracked Python dictionary per profiling span, which
    would itself strongly alter the mechanism under investigation.
    """
    def __init__(self, capacity=96_000):
        self.capacity=capacity
        self.data=array('q',[0])*(capacity*8)
        self.count=0
        self.names=[]
        self.name_ids={}
        self.phases=[]
        self.phase_ids={}
        self.lock=threading.Lock()

    def __len__(self):
        return self.count

    def clear(self):
        with self.lock:
            self.count=0

    def write(self,name,event,phase,tid,start,end,cpu):
        with self.lock:
            self._write(name,event,phase,tid,start,end,cpu)

    def _write(self,name,event,phase,tid,start,end,cpu):
        if self.count>=self.capacity:
            raise RuntimeError('Span arena capacity reached')
        if name not in self.name_ids:
            self.name_ids[name]=len(self.names);self.names.append(name)
        if phase not in self.phase_ids:
            self.phase_ids[phase]=len(self.phases);self.phases.append(phase)
        i=self.count*8
        self.data[i]=self.name_ids[name];self.data[i+1]=self.phase_ids[phase]
        self.data[i+2]=-1 if event is None else event[0]
        self.data[i+3]=-1 if event is None else event[1]
        self.data[i+4]=tid;self.data[i+5]=start;self.data[i+6]=end;self.data[i+7]=cpu
        self.count+=1

    def __iter__(self):
        for i in range(self.count):
            k=i*8
            yield {'name':self.names[self.data[k]],'phase':self.phases[self.data[k+1]],
                'event':None if self.data[k+2]<0 else (self.data[k+2],self.data[k+3]),
                'tid':self.data[k+4],'start_ns':self.data[k+5],'end_ns':self.data[k+6],
                'wall_ns':self.data[k+6]-self.data[k+5],'thread_cpu_ns':self.data[k+7]}


@contextmanager
def gc_policy(managed, telemetry):
    enabled = gc.isenabled()
    before = time.perf_counter_ns()
    before_collected = 0
    after_ms = None
    if managed:
        with telemetry.span('explicit_gc_before', always=True):
            before_collected = gc.collect(2)
        gc.disable()
    before_ms = (time.perf_counter_ns()-before)/1e6 if managed else 0.0
    result = {'managed': managed, 'enabled_before': enabled,
              'before_collect_ms': before_ms, 'before_collected': before_collected}
    try:
        yield result
    finally:
        if managed:
            t = time.perf_counter_ns()
            try:
                with telemetry.span('explicit_gc_after', always=True):
                    result['after_collected'] = gc.collect(2)
            finally:
                after_ms = (time.perf_counter_ns()-t)/1e6
                if enabled:
                    gc.enable()
                else:
                    gc.disable()
        result['after_collect_ms'] = after_ms if managed else 0.0
        result['enabled_restored'] = gc.isenabled() == enabled


def _read_numbers(path):
    try:
        return {line.split()[0]: int(line.split()[1]) for line in Path(path).read_text().splitlines()}
    except (OSError, ValueError, IndexError):
        return None


class ResourceSamples:
    def __init__(self, main_tid):
        self.tid = main_tid
        self.rows = []
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name='tail-resource-sampler', daemon=True)

    def _sample(self):
        cpu = _read_numbers('/sys/fs/cgroup/cpu.stat')
        sched = Path('/proc/self/task')/str(self.tid)/'schedstat'
        try:
            values = [int(v) for v in sched.read_text().split()]
        except (OSError, ValueError):
            values = None
        if cpu is None or values is None:
            raise RuntimeError('Cannot observe CPU quota/scheduler; diagnosis incomplete')
        if len(self.rows) >= 100_000:
            raise RuntimeError('Resource sample capacity reached')
        self.rows.append({'at_ns': time.perf_counter_ns(), 'cpu_stat': cpu,
            'main_runtime_ns': values[0], 'main_runqueue_wait_ns': values[1],
            'main_timeslices': values[2]})

    def _run(self):
        try:
            while not self.stop.is_set():
                self._sample()
                self.stop.wait(.02)
        except BaseException as exc:
            self.error = exc

    def __enter__(self):
        self._sample()
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError('Resource sampler did not stop')
        self._sample()
        if self.error:
            raise self.error


@contextmanager
def instrument(torch, telemetry):
    """Wrap only local Python entry points; preserve every original operation."""
    from . import gamma_13g_trial_v2 as trial
    from .gamma_async_lifecycle import PinnedAsyncGraph, PinnedGraphDelivery
    from .local_single_graph_live import GraphLiveRequest
    from .local_single_graph_fused_stage import FusedStageGraph
    from . import history_live_clock
    saved = []
    def wrap(obj, name, label, *, always=False):
        old = getattr(obj, name)
        def call(*args, **kwargs):
            with telemetry.span(label, always=always):
                return old(*args, **kwargs)
        saved.append((obj, name, old))
        setattr(obj, name, call)

    old_factory = trial._cpu_serial_observer_class
    def factory(origin, stream):
        parent = old_factory(origin, stream)
        class Observed(parent):
            def _first(self, layer, z, source_norm=None):
                old = getattr(telemetry.local, 'event', None)
                telemetry.local.event = (self.step, layer)
                try:
                    with telemetry.span('e0_to_cpu_ready'):
                        return super()._first(layer, z, source_norm=source_norm)
                finally:
                    telemetry.local.event = old
        return Observed
    saved.append((trial, '_cpu_serial_observer_class', old_factory))
    trial._cpu_serial_observer_class = factory
    try:
        wrap(torch.cuda.Event, 'record', 'cuda_event_record')
        wrap(torch.cuda.Stream, 'wait_event', 'cuda_stream_wait_event')
        wrap(GraphLiveRequest, 'set_packet', 'set_packet')
        wrap(GraphLiveRequest, 'reveal', 'branch_reveal')
        wrap(FusedStageGraph, 'stage', 'online_stage')
        wrap(PinnedAsyncGraph, 'first', 'graph_first_and_delivery')
        wrap(PinnedGraphDelivery, 'deliver', 'id_delivery')
        wrap(history_live_clock, 'take_cuda_anchor', 'clock_probe_anchor', always=True)
        gc.callbacks.append(telemetry.gc_callback)
        yield
    finally:
        gc.callbacks.remove(telemetry.gc_callback)
        for obj, name, old in reversed(saved):
            setattr(obj, name, old)


def _gzip_json(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8') as fp:
        for row in rows:
            fp.write(json.dumps(row, separators=(',', ':'))+'\n')


def analyze(events, telemetry, *, phase):
    cols = [c for c in telemetry.collections if c['phase'] == phase]
    outer = [s for s in telemetry.spans if s['phase'] == phase and s['name'] == 'e0_to_cpu_ready']
    mapped = {tuple(s['event']): s for s in outer}
    rows = []
    for e in events:
        key = (e['decode_step'], e['target_layer'])
        s = mapped[key]
        overlap = [c for c in cols if overlap_ns(s['start_ns'], s['end_ns'], c['start_ns'], c['end_ns'])]
        e0 = e['gpu_e0_offset_ns']
        started = e['gpu_prediction_start_offset_ns']
        done = e['gpu_prediction_done_offset_ns']
        rows.append({'decode_step': key[0], 'target_layer': key[1],
            'cpu_submit_to_ready_ns': e['cpu_id_ready_ns']-e['cpu_e0_submit_ns'],
            'cpu_e0_span_ns': s['wall_ns'], 'main_thread_cpu_ns': s['thread_cpu_ns'],
            'gpu_e0_to_start_ns': started-e0, 'gpu_start_to_done_ns': done-started,
            'gc_overlap_ns': sum(overlap_ns(s['start_ns'], s['end_ns'], c['start_ns'], c['end_ns']) for c in overlap),
            'gc_generations': [c['generation'] for c in overlap],
            'gc_collected': sum(c['collected'] for c in overlap)})
    return rows


def run(job):
    import torch
    from safetensors import safe_open
    from .gamma_13g_experiment_v2 import _build, install_demand_lru, _check_memory
    from .gamma_13g_trial_v2 import run_trial
    from .gamma_async_experiment import _full_reference
    from .gamma_13g_experiment_v2 import PRIOR
    from .local_single_benchmark import _reference
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples, ProcessSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import nvml_snapshot, enforce_device_limit
    from .gamma_tail_controller_v1 import verify_config, run_budget
    config = verify_config(job)
    check_lease(job['lease_path'])
    if config['diagnostic_protocol'] != protocol():
        raise ValueError('Diagnostic protocol differs')
    attempt = ROOT/'diagnose'/'attempts'/uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    ds, ps = DeviceSamples(nvml_snapshot), ProcessSamples()
    memory_guard = SampledMemoryGuard(ds, enforce_device_limit, job['lease_path'],
        process_snapshot=ps, fault_path=attempt/'memory_fatal.json').start()
    telemetry = Telemetry()
    outputs = {}
    def add(path):
        outputs[str(path.relative_to(ROOT))] = sha_file(path)
    try:
        ctx, layout, plan, cap, move, records, prepared, setup = _build(job, memory_guard)
        atomic_json(attempt/'setup.json', setup)
        add(attempt/'setup.json')
        references, labels = {}, {}
        for rid in REQUESTS:
            record, metadata = prepared[rid]
            with safe_open(record['trace_file'], framework='pt', device='cpu') as fp:
                labels[rid] = fp.get_tensor('expert_ids')
            references[rid] = {'A-S': _reference(rid)[0], 'B-S': _full_reference(PRIOR, rid)['gpu']}
        trials = []
        def do(rid, mode, rnd, maximum=65, *, diagnostic=True):
            method = 'A-S' if mode == 'A-default' else 'B-S'
            record, metadata = prepared[rid]
            phase = f'{rid}/{mode}/{rnd}/{maximum}'
            telemetry.phase = phase
            telemetry.spans.clear()
            telemetry.collections.clear()
            # Cold demand-only LRU and dispatch checks are the unchanged v2 implementation.
            memory_guard(); check_lease(job['lease_path']); run_budget(additional=32<<20)
            start = time.perf_counter_ns()
            before_gc = gc.get_stats()
            before_count = gc.get_count()
            with ResourceSamples(threading.get_native_id()) as resource:
                with gc_policy(mode == 'B-managed', telemetry) as maintenance:
                    with install_demand_lru(ctx.model, layout, plan, cap, move, memory_guard) as cache:
                        trial, events = run_trial(ctx, method=method, round_index=rnd,
                            record=record, prompt=record['prompt'], metadata=metadata,
                            native_reference=labels[rid], maximum=maximum,
                            reference_predictions=references[rid][method])
            end = time.perf_counter_ns()
            memory_guard()
            if not maintenance['enabled_restored'] or cache['calls'] != 1 or not cache['cold']:
                raise RuntimeError('GC or request lifecycle did not restore')
            rows = analyze(events, telemetry, phase=phase) if diagnostic else []
            result = {'request_id': rid, 'mode': mode, 'round': rnd,
                'phase': phase, 'trial': trial, 'gc_policy': maintenance,
                'gc_stats_before': before_gc, 'gc_stats_after': gc.get_stats(),
                'gc_counts_before': before_count, 'gc_counts_after': gc.get_count(),
                'inclusive_wrapper_ms': (end-start)/1e6,
                'inclusive_scope': 'cold-LRU wrapper and old full trial including post-timing result audit plus explicit GC; diagnostic, not production request latency',
                'cache': cache}
            if diagnostic:
                sub = attempt/f'trial_{len(trials):02d}'
                sub.mkdir()
                atomic_json(sub/'trial.json', result)
                _gzip_json(sub/'events.jsonl.gz', events)
                _gzip_json(sub/'event_diagnosis.jsonl.gz', rows)
                _gzip_json(sub/'spans.jsonl.gz', telemetry.spans)
                _gzip_json(sub/'gc.jsonl.gz', telemetry.collections)
                _gzip_json(sub/'resources.jsonl.gz', resource.rows)
                for p in sub.iterdir():
                    add(p)
                trials.append(result)
                atomic_json(attempt/'progress.json', {'completed': len(trials), 'planned':18, 'last': phase, 'at': now()})
            return trial
        # One short warmup exercises both numerical paths without changing their event rules.
        do(REQUESTS[0], 'A-default', 0, 9, diagnostic=False)
        do(REQUESTS[0], 'B-default', 0, 9, diagnostic=False)
        with instrument(torch, telemetry):
            for rnd in range(3):
                for i, rid in enumerate(REQUESTS):
                    shift = (rnd+i) % 3
                    for mode in MODES[shift:]+MODES[:shift]:
                        do(rid, mode, rnd)
        if len(trials) != 18 or telemetry.open_gc:
            raise RuntimeError('Incomplete diagnostic coverage')
        memory = memory_guard.stop()
        memory_guard = None
        policy = {'sampled_target_bytes':13_000_000_000, 'allocator_limit_bytes':11_000_000_000,
            'external_context_reserve_bytes':2_000_000_000, 'hard_process_limit':False,
            'sample_count':memory['samples'],
            'max_sampled_device_used_bytes':memory['max_sampled_device_used_bytes'],
            'max_sampled_compute_process_sum_bytes':memory['max_sampled_compute_process_sum_bytes']}
        atomic_json(attempt/'summary.json', {'passed': True, 'identity':job['identity'],
            'protocol':protocol(), 'trials':18, 'memory':memory, 'completed_at':now(),
            'gc_default_before':gc.isenabled(), 'span_arena_bytes':len(telemetry.spans.data)*8,
            'source_sha256':sha_file(__file__), 'limitation':'Instrumentation changes allocation timing; new pauses do not retroactively identify old uninstrumented events.'})
        add(attempt/'summary.json')
        check_lease(job['lease_path']);run_budget(additional=1<<20)
        marker = {'passed':True, 'stage':'diagnose', 'identity':job['identity'],
                  'attempt':str(attempt.relative_to(ROOT)), 'outputs':outputs,
                  'memory_policy':policy, 'completed_at':now()}
        atomic_json(ROOT/'diagnose/complete.json', marker)
        return marker
    finally:
        if memory_guard is not None:
            memory_guard.stop()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--job', required=True)
    args=p.parse_args()
    print(json.dumps(run(read_json(args.job)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
