"""Read-only aggregation of the accepted gamma async run, without GPU work."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .gamma_async_guard import run_budget

ROOT = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
ARMS = ('Pure', 'A-S', 'B-S', 'B-A', 'B-C')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def receipt(stage, identity):
    path = ROOT/stage/'complete.json'
    data = read(path)
    if not data.get('passed') or data.get('identity') != identity:
        raise ValueError('Incomplete stage or identity mismatch: '+stage)
    for name, digest in data.get('outputs', {}).items():
        p = ROOT/name
        if p.is_symlink() or not p.is_file() or sha(p) != digest:
            raise ValueError('Stage artifact SHA mismatch: '+name)
    if stage.startswith('accuracy/'):
        saved = data.get('request_receipts', {})
        if len(saved) != 50 or sha(ROOT/stage/'summary.json') != data['summary_sha256']:
            raise ValueError('Accuracy receipt grid or summary mismatch: '+stage)
        for name, digest in saved.items():
            p = ROOT/stage/name
            if p.is_symlink() or sha(p) != digest:
                raise ValueError('Accuracy request receipt mismatch: '+str(p))
            req = read(p)
            if not req.get('passed') or req.get('events') != 1600:
                raise ValueError('Accuracy request is incomplete: '+str(p))
            if sha(p.parent/'events.jsonl.gz') != req['events_sha256']:
                raise ValueError('Accuracy event SHA mismatch: '+str(p))
    return data


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    x = (len(values)-1)*p
    i = int(x)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(x-i)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    cfg = read(ROOT/'system_config.json')
    identity = cfg['identity']
    stages = {x:receipt(x, identity) for x in
              ('request','report','smoke','profile','accuracy/fixed_gpu','accuracy/full_devices')}
    req = ROOT/stages['request']['attempt']
    report = ROOT/stages['report']['attempt']/'result'
    trials = read(req/'trials.json')
    if len(trials) != 75 or {t['method'] for t in trials} != set(ARMS):
        raise ValueError('Formal 75-trial grid incomplete')
    grid = {(t['request_id'],t['method'],t['round']) for t in trials}
    expected = {(r,m,n) for r in cfg['timing_request_ids'] for m in ARMS for n in range(3)}
    if grid != expected or any(not t['passed'] for t in trials):
        raise ValueError('Formal trial identity differs')
    events = list(csv.DictReader((report/'prediction_delivery.csv').open()))
    if len(events) != 96000:
        raise ValueError('Unexpected prediction-event count')
    groups = defaultdict(list)
    for e in events:
        groups[e['method']].append(e)
    if any(len(groups[m]) != 24000 for m in ARMS[1:]):
        raise ValueError('Unexpected per-arm event count')
    latency = []
    for method in ARMS[1:]:
        es = groups[method]
        # This is the documented event-pooled distribution, not five independent samples.
        vals = [int(e['submit_to_cpu_id_ns'])/1000 for e in es]
        bounds = [(int(e['gpu_e0_to_cpu_id_low_ns'])/1000,
                   int(e['gpu_e0_to_cpu_id_high_ns'])/1000) for e in es
                  if e['gpu_e0_to_cpu_id_low_ns'] and e['gpu_e0_to_cpu_id_high_ns']]
        latency.append({'method':method, 'events':len(es),
            'submit_to_cpu_id_us_mean':mean(vals), 'submit_to_cpu_id_us_p50':percentile(vals,.5),
            'submit_to_cpu_id_us_p95':percentile(vals,.95),
            'gpu_e0_to_cpu_id_bound_events':len(bounds),
            'gpu_e0_to_cpu_id_low_us_mean':mean(v[0] for v in bounds) if bounds else None,
            'gpu_e0_to_cpu_id_high_us_mean':mean(v[1] for v in bounds) if bounds else None,
            'scope':'event-pooled; CPU submit→CPU ready differs from calibrated GPU E0→CPU ready interval; negative bound is valid uncertainty'})
    maintenance = []
    for method in ARMS:
        ts = [t for t in trials if t['method']==method]
        def avg(f):
            v = [f(t) for t in ts]
            return mean(v) if all(x is not None for x in v) else None
        def actor(t, kind):
            if t['actor_maintenance'] is None:return None
            rows = [x for x in t['actor_maintenance'] if x['kind']==kind]
            return sum(x['completed_ns']-x['worker_started_ns'] for x in rows)/1e6
        def d2h(t,key):
            q = t.get('queue') or {};d=q.get('early_d2h') or {}
            return d.get(key)
        maintenance.append({'method':method,'trials':len(ts),
            'request_complete_ms_mean':avg(lambda t:t['request_complete_ms']),
            'tail_drain_ms_mean':avg(lambda t:t['tail_drain_ms']),
            'actor_begin_worker_ms_per_request_mean':avg(lambda t:actor(t,'begin')),
            'actor_finish_worker_ms_per_request_mean':avg(lambda t:actor(t,'finish')),
            'd2h_input_bytes_per_request_mean':avg(lambda t:t.get('cpu_input_d2h_bytes')),
            'd2h_input_copies_per_request_mean':avg(lambda t:t.get('cpu_input_d2h_copies')),
            'd2h_enqueue_host_ms_per_request_mean':avg(lambda t:(d2h(t,'enqueue_wall_ns')/1e6 if d2h(t,'enqueue_wall_ns') is not None else None)),
            'd2h_consumer_wait_host_ms_per_request_mean':avg(lambda t:(d2h(t,'consumer_wait_wall_ns')/1e6 if d2h(t,'consumer_wait_wall_ns') is not None else None)),
            'gpu_d2h_device_duration_ms':None,
            'scope':'mean over 5 requests × 3 rounds; actor wall is not GPU completion; components may overlap; blank=not measured'})
    setup = read(req/'setup.json')
    threads = {'actual_torch_intraop_threads':setup['torch_threads'],
        'container_cpu_quota':cfg['CPU_quota'],
        'guard_configured_environment':{'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'},
        'actual_blas_threadpool_count':None,'actual_torch_interop_threads':None,
        'not_measured_reason':'Runtime threadpool/interop counts were not recorded; guard source defines environment, not an independent runtime observation.',
        'source_setup_sha256':sha(req/'setup.json'),
        'guard_source_sha256':sha(Path(__file__).with_name('gamma_async_guard.py'))}
    semantics = {'identity':identity,'trials':75,'requests':5,'rounds_per_arm_request':3,
        'cpu_ready_measurement':'CPU monotonic submit to CPU received ID; event pooled; includes queueing, not GPU E0 readiness',
        'gpu_e0_to_cpu_ready':'calibrated low/high bounds; conditional on measured clock anchors and drift assumptions, not point estimates',
        'maintenance':'begin/finish actor host wall only for async arms; serial maintenance and device completion are not separately measured; do not add overlapping fields',
        'correctness':'50-request causal replay of saved trajectories; real forward smoke covers 2 requests; formal run covers 5 requests × 3 rounds, not 50 real model forwards',
        'gate_difference':'CPU/GPU predicted-state hashes and selected history rows agree on 80000 events; 12 expert set differences remain of unknown mechanism; no per-event logits/tie evidence',
        'cpu_gpu_overlap':'not measured: worker core markers absent in profiler',
        'performance_scope':'single machine, fixed history and 5 independent requests; no throughput or prefetch claim'}
    output = ROOT/'delivery'
    run_budget(additional=4 << 20)
    output.mkdir(exist_ok=True)
    write_csv(output/'cpu_gpu_prediction_latency.csv',latency)
    write_csv(output/'cpu_gpu_transfer_and_maintenance.csv',maintenance)
    (output/'cpu_thread_config.json').write_text(json.dumps(threads,indent=2,ensure_ascii=False)+'\n')
    (output/'async_semantics_audit.json').write_text(json.dumps(semantics,indent=2,ensure_ascii=False)+'\n')
    paths = ['cpu_gpu_prediction_latency.csv','cpu_gpu_transfer_and_maintenance.csv','cpu_thread_config.json','async_semantics_audit.json']
    receipt_out = {'identity':identity,'source_code_sha256':sha(Path(__file__)),
        'command':'cd /opt/moe/project && python3 -m moe_am.gamma_async_delivery',
        'sources':{str(ROOT/s/'complete.json'):sha(ROOT/s/'complete.json') for s in stages},
        'outputs':{p:sha(output/p) for p in paths},'note':'Read-only aggregation of completed receipts; no new model execution.'}
    (output/'run_receipts.json').write_text(json.dumps(receipt_out,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(receipt_out,ensure_ascii=False))


if __name__=='__main__':
    main()
