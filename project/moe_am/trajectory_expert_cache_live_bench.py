"""Guarded five-request demand-only real-model cache-policy comparison.

No work starts at import. Commands require explicit invocation. This is a new
campaign; old science, model files and platform services remain untouched.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gzip
import json
from pathlib import Path
import random
import shutil
import statistics
import unittest

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import trajectory_expert_cache_live_gpu as gpu

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_trajectory_cache_live_v1')
EX = Path('/opt/moe/data/execution/deepseek_trajectory_cache_live_v1')
MODEL = BASE/'models/DeepSeek-V2-Lite-604d5664'
CAP = 128 << 20
TOTAL_CAP = 36 << 30
DISK_RESERVE = 20 << 30
FILES = ('moe_am/trajectory_expert_cache_live_bench.py',
         'moe_am/trajectory_expert_cache_live_gpu.py',
         'moe_am/trajectory_expert_cache_live.py',
         'moe_am/trajectory_cache_live_inputs.py',
         'moe_am/trajectory_expert_cache_sim.py',
         'moe_am/trajectory_cache_controller.py',
         'moe_am/expert_trace_data.py',
         'moe_am/shared_during_copy.py',
         'moe_am/layer_lru_13g_cache.py',
         'moe_am/cpu_pooled_runner.py',
         'moe_am/local_prefetch_13g_runtime_v2.py',
         'moe_am/cpu_background_model.py', 'moe_am/cpu_background_inputs.py',
         'moe_am/cpu_executor_system.py', 'moe_am/cpu_specialized.py',
         'moe_am/cpu_fast_runtime.py', 'moe_am/cpu_fast_cache.py',
         'moe_am/cpu_background_cache.py', 'moe_am/cpu_ordered_runtime.py',
         'moe_am/cpu_pooled_fences.py', 'moe_am/cpu_shared_completion.py',
         'moe_am/layer_ahead_13g.py', 'moe_am/fifo_capacity_live.py',
         'moe_am/wildchat_system_live.py', 'moe_am/wildchat_oneahead_collect.py',
         'moe_am/gamma_async_trial.py', 'moe_am/history_live_b.py',
         'moe_am/gamma_13g_dispatch_v2.py', 'moe_am/deepseek_13gb_assembly_v2.py',
         'moe_am/collector.py', 'moe_am/adapters.py',
         'moe_am/persistent_expert_slots.py', 'moe_am/common.py',
         'moe_am/cpu_fast_pipeline.py', 'moe_am/cpu_incremental_cpu_guard.py',
         'moe_am/c4_guarded_docker_v1.py', 'moe_am/gamma_gc_budget_guard_v1.py',
         'tests/test_trajectory_expert_cache_live.py',
         'tests/test_trajectory_cache_live_inputs.py',
         'tests/test_trajectory_expert_cache_live_bench.py')
PHASES = ('prepare', 'measure', 'report')


def require(value, message):
    if not value: raise ValueError(message)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Invalid space reservation')
    own = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent)
    free = shutil.disk_usage(ROOT.parent).free
    if own+additional > CAP or total+additional > TOTAL_CAP or free-additional < DISK_RESERVE:
        raise RuntimeError('128 MiB/new, 36 GiB/global or 20 GiB/free protection triggered')
    return dict(new_bytes=own, global_bytes=total, free_bytes=free)


def sources():
    return {name: sha_file(BASE/name) for name in FILES}


def init():
    """Freeze the plan and source copies; no model, container or GPU work."""
    from .trajectory_expert_cache_live import SPLIT_SHA256, ROUTES_SHA256, TABLE_SHA256
    budget(4 << 20)
    root_source = Path('/opt/moe/data/results/deepseek_expert_cache_trace_v1')
    require(sha_file(root_source/'split.json') == SPLIT_SHA256 and
            sha_file(root_source/'native_routes.jsonl.gz') == ROUTES_SHA256,
            'Sealed source split or native route changed')
    lock = read_json(root_source/'policy_lock.json')
    require(lock.get('passed') is True and lock.get('selected') == 'trained_transition'
            and lock.get('confirmation_used') is False and lock.get('split_sha256') == SPLIT_SHA256,
            'Prior trained-transition exploration lock changed')
    value = dict(schema='trajectory-cache-real-demand-v1', sources=sources(),
        model_metadata_sha256={name:sha_file(MODEL/name) for name in
            ('config.json','generation_config.json','model.safetensors.index.json',
             'tokenizer.json','tokenizer_config.json')},
        split_sha256=SPLIT_SHA256, routes_sha256=ROUTES_SHA256, table_sha256=TABLE_SHA256,
        lock_sha256=sha_file(root_source/'policy_lock.json'), selected_policy='trained_transition',
        other_policies='recent and online_transition are descriptive; confirmation is not reused for selection',
        arms=list(gpu.ARMS), seed=17, requests=5, rounds=3, formal_trials=60,
        smoke_trials=8, warmups=4, model_revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        dtype='BF16', max_new_tokens=65, temperature='greedy', layer_slots={str(k):v for k,v in
            __import__('moe_am.trajectory_expert_cache_sim', fromlist=['DEFAULT_CAPACITIES']).DEFAULT_CAPACITIES.items()},
        slots=256, pinned_cpu_experts=True, resident_model='existing 13GB offload assembly',
        prefill='native per-layer LRU with same request-cold logical cache', prefetch=False,
        completion='each actual decode completed by event on actual model stream; both arms wait and count it',
        shared='existing actual demand copies submitted before shared MLP',
        gpu_sample_target=13_000_000_000, allocator_limit=11_000_000_000,
        result_limit=CAP, all_results_limit=TOTAL_CAP, disk_reserve=DISK_RESERVE,
        cpu_gpu_worker='4 CPUs / 64 GiB', cpu_prepare='2 CPUs / 4 GiB',
        automatic_resume=False)
    value['identity'] = digest(value)
    ROOT.mkdir(parents=True, exist_ok=True); EX.mkdir(parents=True, exist_ok=True)
    path = EX/'plan.json'
    if path.exists():
        require(read_json(path) == value, 'Immutable live trial plan changed')
    else:
        for name in FILES:
            dest = EX/'source'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/name, dest)
        atomic_json(path, value)
    return value


def verify_plan():
    value = read_json(EX/'plan.json')
    require(digest({k:v for k,v in value.items() if k!='identity'}) == value['identity']
            and value['sources'] == sources(), 'Live source or plan changed')
    require(all(sha_file(MODEL/name)==expected for name,expected in value['model_metadata_sha256'].items()),
            'Model configuration, index or tokenizer changed')
    root_source = Path('/opt/moe/data/results/deepseek_expert_cache_trace_v1')
    for name, expected in (('split.json',value['split_sha256']),
                           ('native_routes.jsonl.gz',value['routes_sha256']),
                           ('policy_lock.json',value['lock_sha256'])):
        require(sha_file(root_source/name) == expected, 'Sealed source changed: '+name)
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as pipeline
    old = pipeline.ROOT, pipeline.EXECUTION, pipeline.space
    pipeline.ROOT, pipeline.EXECUTION, pipeline.space = ROOT, EX, budget
    try:
        with pipeline.guarded() as guard:
            guard.RUN_LIMIT = CAP
            yield guard
    finally:
        pipeline.ROOT, pipeline.EXECUTION, pipeline.space = old


def _bound_inputs(lease):
    from .trajectory_cache_live_inputs import load
    rows, binding = load(guard=lambda:check_lease(lease))
    require(len(rows)==5 and len({r['document_group'] for r in rows})==5,
            'Expected five individually bound independent requests')
    return rows, binding


def prepare(lease):
    """Real input identity and CPU tests, without loading CUDA/model."""
    import torch
    from .trajectory_expert_cache_live import load_sealed_prior, table_sha256, TABLE_SHA256
    require(not torch.cuda.is_initialized() and torch.get_num_threads()==1,
            'CPU preparation must not initialize CUDA')
    check_lease(lease); plan=verify_plan(); budget(4 << 20)
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in (
        'tests.test_trajectory_expert_cache_live', 'tests.test_trajectory_cache_live_inputs',
        'tests.test_trajectory_expert_cache_live_bench'))
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),
            'CPU contract tests failed or initialized CUDA')
    rows,binding=_bound_inputs(lease); check_lease(lease)
    prior=load_sealed_prior(); check_lease(lease)
    require(prior.requests==288 and table_sha256(prior)==TABLE_SHA256,
            'Rebuilt prior differs from sealed training')
    from .trajectory_expert_cache_live import LivePolicy
    for row in rows:
        LivePolicy(prior,row['id'],row['document_group'])
    value=dict(passed=True,identity=plan['identity'],tests=tests.testsRun,
               input_binding=binding, request_digests={r['id']:digest(r) for r in rows},
               prior_table_sha256=TABLE_SHA256,cuda_initialized=False,at=now())
    atomic_json(ROOT/'prepare.json',value)
    return value


def measure(lease):
    from .trajectory_expert_cache_live import load_sealed_prior
    check_lease(lease); plan=verify_plan(); receipt=read_json(ROOT/'prepare.json')
    require(receipt['passed'] is True and receipt['identity']==plan['identity'], 'Prepare receipt missing')
    rows,binding=_bound_inputs(lease)
    require(binding==receipt['input_binding'] and {r['id']:digest(r) for r in rows}==receipt['request_digests'],
            'Native request binding changed since prepare')
    prior=load_sealed_prior();check_lease(lease)
    return gpu.measure(lease, ROOT, rows, prior, budget, plan['identity'])


def _load_trial(path):
    with gzip.open(path,'rt',encoding='utf-8') as f: return json.load(f)


def demand_layer_rows(record):
    """Actual pre-acquire residency states, not speculative readiness."""
    steps=record['decode_steps']
    demands=[r for r in record['demand_events'] if r.get('phase')=='decode']
    copies=[r for r in record['transfers'] if r.get('phase')=='decode']
    output=[]
    for layer in range(1,27):
        part=[r for r in demands if r.get('layer')==layer]
        require(len(part)==steps*6 and all(r.get('state_before_acquire') in
                ('ready','inflight','missing') for r in part), 'Native layer demand coverage differs')
        counts={name:sum(r['state_before_acquire']==name for r in part)
                for name in ('ready','inflight','missing')}
        output.append(dict(id=record['request_id'],method=record['method'],round=record['round'],
            layer=layer,decode_steps=steps,accesses=len(part),ready_hits=counts['ready'],
            inflight=counts['inflight'],missing=counts['missing'],ready_hit_rate=counts['ready']/len(part),
            acquire_wall_ms=sum(r['acquire_wall_ns'] for r in part)/1e6,
            demand_copies=sum(r.get('layer')==layer and r.get('kind')=='demand' for r in copies)))
    require(sum(r['accesses'] for r in output)==len(demands), 'Unknown demand layer observed')
    return output


def summarize(records):
    require(len(records)==60, 'Expected all60 formal trial records')
    measures=('request_ms','request_setup_ms','decode_ms_per_token','decode_tokens_per_second','prefill_ms','text_ready_ms','tail_ms',
              'decode_copies','decode_copy_gpu_ms','decode_ready_hits','decode_ready_hit_rate','decode_missing',
              'decode_inflight','decode_acquire_wall_ms','completion_sync_ms_per_token',
              'evictions_total_request','history_update_ms_per_token','cpu_rss_bytes','cuda_allocated_bytes',
              'cuda_reserved_bytes','cuda_peak_allocated_bytes')
    pairs=[];layer_trials=[]
    for record in records:
        steps=record['decode_steps']; require(steps>0, 'A full trial has no decode')
        copies=[r for r in record['transfers'] if r.get('phase')=='decode']
        demands=[r for r in record['demand_events'] if r.get('phase')=='decode']
        require(len(demands)==steps*26*6 and
                all(r.get('state_before_acquire') in ('ready','inflight','missing') for r in demands),
                'Real decode demand access coverage differs')
        require(all(r.get('kind')=='demand' and r.get('gpu_stream_ms') is not None for r in copies),
                'Unexpected copy kind or missing GPU-stream duration')
        layer_trials.extend(demand_layer_rows(record))
        pairs.append(dict(id=record['request_id'],method=record['method'],round=record['round'],
            request_ms=record['request_ms'],request_setup_ms=record['request_setup_ms'],
            decode_ms_per_token=record['decode_ms']/steps,
            decode_tokens_per_second=steps*1000/record['decode_ms'],
            prefill_ms=record['prefill_ms'],text_ready_ms=record['text_ready_ms'],tail_ms=record['tail_ms'],
            decode_copies=len(copies),decode_copy_gpu_ms=sum(r['gpu_stream_ms'] for r in copies),
            decode_ready_hits=sum(r['state_before_acquire']=='ready' for r in demands),
            decode_ready_hit_rate=sum(r['state_before_acquire']=='ready' for r in demands)/len(demands),
            decode_missing=sum(r['state_before_acquire']=='missing' for r in demands),
            decode_inflight=sum(r['state_before_acquire']=='inflight' for r in demands),
            decode_acquire_wall_ms=sum(r['acquire_wall_ns'] for r in demands)/1e6,
            evictions_total_request=record['cache_stats']['evictions'],
            completion_sync_ms_per_token=record['completion_sync_ns']/steps/1e6,
            history_update_ms_per_token=record['online_history_update_ns']/steps/1e6,
            cpu_rss_bytes=record['cpu_rss_bytes'],cuda_allocated_bytes=record['cuda_allocated_bytes'],
            cuda_reserved_bytes=record['cuda_reserved_bytes'],cuda_peak_allocated_bytes=record['cuda_peak_allocated_bytes']))
    ids=sorted({r['id'] for r in pairs});require(len(ids)==5,'Five distinct requests are required')
    per=[]
    for arm in gpu.ARMS:
        for rid in ids:
            rows=[r for r in pairs if r['id']==rid and r['method']==arm]
            require(len(rows)==3 and {r['round'] for r in rows}==set(range(3)), 'Incomplete paired rounds')
            per.append(dict(id=rid,method=arm,**{k:statistics.mean(r[k] for r in rows) for k in measures}))
    result=[];intervals=[]
    for arm in gpu.ARMS:
        result.append(dict(method=arm,**{k:statistics.mean(r[k] for r in per if r['method']==arm) for k in measures}))
        if arm!='lru':
            for metric in measures:
                changes=[next(x[metric] for x in per if x['id']==rid and x['method']==arm)-
                         next(x[metric] for x in per if x['id']==rid and x['method']=='lru') for rid in ids]
                rng=random.Random(17); draws=sorted(statistics.mean(rng.choices(changes,k=5)) for _ in range(2000))
                intervals.append(dict(method=arm,baseline='lru',metric=metric,difference=statistics.mean(changes),
                                      low=draws[49],high=draws[1949]))
    layer_metrics=('decode_steps','accesses','ready_hits','inflight','missing',
                   'ready_hit_rate','acquire_wall_ms','demand_copies')
    layer_per=[];layer_summary=[]
    for arm in gpu.ARMS:
        for layer in range(1,27):
            for rid in ids:
                subset=[r for r in layer_trials if r['id']==rid and r['method']==arm and r['layer']==layer]
                require(len(subset)==3 and {r['round'] for r in subset}==set(range(3)),
                        'Incomplete per-layer paired rounds')
                layer_per.append(dict(id=rid,method=arm,layer=layer,
                    **{k:statistics.mean(r[k] for r in subset) for k in layer_metrics}))
            layer_summary.append(dict(method=arm,layer=layer,
                **{k:statistics.mean(r[k] for r in layer_per if r['method']==arm and r['layer']==layer)
                   for k in layer_metrics}))
    return pairs,per,result,intervals,layer_trials,layer_per,layer_summary


def _write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def report(lease):
    plan=verify_plan(); check_lease(lease)
    done=read_json(ROOT/'prepare.json'); require(done['identity']==plan['identity'],'Prepare identity changed')
    rows,binding=_bound_inputs(lease); require(binding==done['input_binding'],'Report request binding changed')
    by_id={r['id']:r for r in rows};records=[]
    for rnd,rid,arm in gpu.schedule(rows):
        path=ROOT/'trials'/f'{rnd}_{rid.split(":")[-1]}_{arm}.json.gz'
        require(gpu._already_done(path,plan['identity'],by_id[rid],arm,rnd=rnd),'Formal request missing')
        records.append(_load_trial(path))
    raw,per,summary,intervals,layer_trials,layer_per,layer_summary=summarize(records)
    folder=ROOT/'report';folder.mkdir(parents=True,exist_ok=True);budget(1 << 20)
    for name,data in (('trials.csv',raw),('by_request.csv',per),('summary.csv',summary),('paired.csv',intervals),
                      ('layer_trials.csv',layer_trials),('by_request_layer.csv',layer_per),('by_layer.csv',layer_summary)):
        _write_csv(folder/name,data)
    lines=['真实模型 demand-only 专家缓存五题对照','',
           'DeepSeek BF16，256 分层槽，13 GB 为采样目标而非瞬时硬上限；prefill 使用原 LRU，decode 按真实 Gate 决定；无预取。',
           '每个 decode 以实际模型流 CUDA event 同步后才提交在线真实路由；所有方法均包含这一成本。',
           '各组还共享原生Gate的CUDA事件、ID拷贝与dispatch核验探针；结果仅对该含探针同步配置成立，并非无探针生产吞吐。',
           '每题三轮取均值后五题等权；95% 区间是对五题做 2000 次请求级配对 bootstrap，仅描述本机小样本。',
           '实机优先选可复用且已完成 fence 的槽，再按同一策略评分；实际 prefill、传输及可用槽会使结果不同于冷 decode 的逻辑回放。',
           'GPU-stream 搬运时长求和可能和模型计算重叠，不能当作主链路等待或整段墙钟。',
           'decode demand acquire 墙钟包含缓存协调、获取与等待，不单独等于专家传输耗时。',
           '逐请求逐层状态为真实专家各次 acquire 前的 ready/inflight/missing，不是推测预取命中。',
           '总淘汰次数包含 prefill，decode 访问状态按真实 acquire 前单独统计。',
           'trained_transition 为探索阶段锁定的策略，recent / online 为描述性对照，不使用这五题再次择优。','',
           '方法 | 完整请求 ms | decode ms/Token | 每请求 decode 复制次数 | 完成同步 ms/Token']
    lines += [f"{r['method']} | {r['request_ms']:.3f} | {r['decode_ms_per_token']:.3f} | {r['decode_copies']:.1f} | {r['completion_sync_ms_per_token']:.3f}" for r in summary]
    (folder/'summary.zh.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return dict(passed=True,identity=plan['identity'],trials=60,summary=summary,at=now())


def worker(phase,lease):
    import torch
    torch.set_num_threads(1); check_lease(lease)
    result={'prepare':prepare,'measure':measure,'report':report}[phase](lease)
    verify_plan(); budget(); atomic_json(ROOT/'phases'/(phase+'.json'),result)


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed as ownership
    from .qwen36_exit_control import exit_race_control
    from .speculating_experts import usable
    plan=verify_plan(); seal=EX/'receipts'/(phase+'.json'); out=ROOT/'phases'/(phase+'.json')
    if seal.exists():
        receipt=read_json(seal)
        require(receipt.get('identity')==plan['identity'] and receipt.get('output_sha256')==sha_file(out),
                'Sealed phase changed'); return
    is_gpu=phase=='measure'
    if phase in ('measure','report'):
        require((EX/'receipts'/'prepare.json').is_file(), 'Preparation phase has not completed')
    if phase=='report': require((EX/'receipts'/'measure.json').is_file(), 'GPU phase has not completed')
    with ownership(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls=guard.GammaBudgetMonitor if is_gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not is_gpu: argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.trajectory_expert_cache_live_bench',phase,'--worker','--lease-path',str(monitor.path)]
            if is_gpu:
                with exit_race_control(): attempt=guard.run_gpu_container(monitor,argv,label='trajectory-live-'+phase)
            else:
                attempt=run_cpu_container(monitor,argv,label='trajectory-live-'+phase)
    require(usable(attempt,is_gpu), 'Worker exit or GPU release is not verified')
    require(read_json(out).get('identity')==plan['identity'], 'Worker output identity changed')
    atomic_json(seal,dict(passed=True,identity=plan['identity'],attempt=str(attempt),output_sha256=sha_file(out)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('init','prepare','measure','report','run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path')
    args=parser.parse_args()
    if args.worker:
        if args.command not in PHASES or not args.lease_path: raise ValueError('Missing admitted worker phase/lease')
        worker(args.command,args.lease_path)
    elif args.command=='init': init()
    elif args.command=='status':
        print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {'phase':'not_started'}))
    elif args.command=='run':
        init()
        for phase in PHASES: launch(phase)
    else: launch(args.command)


if __name__=='__main__': main()
