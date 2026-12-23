"""Compare two locked retrieval weights on the original WildChat 1,600 stream."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

from .common import atomic_json, check_lease, read_json, sha_file
from .paper_wildchat_supervisor import budget as common_budget
from . import paper1600_checkpoint, paper1600_reference, paper1600_stream

NAME = 'deepseek_wildchat1600_weight_pair_v1'
RESULTS = Path('/opt/moe/data/results')
ROOT = RESULTS / NAME
EXECUTION = Path('/opt/moe/data/execution') / NAME
OLD = RESULTS / 'deepseek_paper_wildchat1600_v1'
REFERENCE = OLD / 'accuracy/main'
DEVELOPMENT = RESULTS / 'deepseek_residual_increment_ablation_v1/development.json'
ARMS = ('50:50', '40:60')
CAMP = 'retrieval-weight-pair-1600'
FIELDS = ('request_id', 'category', 'decode_step', 'target_layer', 'predicted_experts',
          'native_selected_experts', 'candidate', 'candidate_source', 'candidate_publish_seq',
          'legal_publish_cutoff', 'fallback_reason', 'score', 'scope')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def budget(extra=0):
    usage = common_budget(extra, root=ROOT, execution=EXECUTION)
    require(usage['new_bytes'] + extra <= 128 << 20, '128 MiB weight study budget reached')
    return usage


def source():
    from .paper1600_system_worker import _read_rows
    from .paper_wildchat_stats import CATEGORIES
    owner_path = OLD / 'owners/reference_main.json'
    owner = read_json(owner_path)
    job_path = Path(owner['job_path'])
    require(job_path.parent == OLD/'jobs' and sha_file(job_path)==owner['job_sha256'],
            'Original reference job bytes differ')
    job = read_json(job_path)
    require(Path(job['config_path'])==OLD/'config.json' and sha_file(job['config_path'])==job['config_sha256'],
            'Original model/job configuration differs')
    config = read_json(job['config_path'])
    require(job['source_sha256']==config['source_sha256'], 'Source inventory changed')
    for name, expected in job['source_sha256'].items():
        require(sha_file(name)==expected, f'Original numerical source differs: {name}')
    for name, expected in config['native_artifact_sha256'].items():
        require(sha_file(name)==expected, f'Original native module differs: {name}')
    complete_path = REFERENCE/'complete.json'
    terminal = read_json(complete_path)
    require(sha_file(complete_path)==owner['artifact']['sha256'] and terminal['passed'] and
            terminal['request_count']==1600 and terminal['stream_id']==job['stream_id'],
            'Original completed reference or its stream changed')
    path = Path(job['rows_path'])
    require(path == OLD/'inputs/main.jsonl' and sha_file(path)==job['rows_sha256'], 'Prompt set changed')
    rows = _read_rows(path)
    ids = [r['id'] for r in rows]
    require(len(rows)==1600 and len(set(ids))==1600 and len({r['document_group'] for r in rows})==1600
            and [r['category'] for r in rows]==[c for c in CATEGORIES for _ in range(200)]
            and paper1600_reference.order_sha256(ids)==job['order_sha256'], 'Original stream order changed')
    require(read_json(DEVELOPMENT)['selected_attention_percent']==40, 'Locked 40% development receipt differs')
    commits = []
    for index in range(20):
        folder = REFERENCE/f'block-{index*80:04d}-{(index+1)*80:04d}'
        path = folder/'commit.json'
        require(sha_file(path)==owner['artifact']['commit_sha256'][index], 'Original block receipt changed')
        record = read_json(path)
        require(record['request_ids']==ids[index*80:(index+1)*80], 'Block order differs')
        commits.append(record['files'])
    binding = {'arms':list(ARMS),'coarse_selection_sha256':config['coarse_selection_sha256'],
               'reference_sha256':sha_file(complete_path),'order_sha256':job['order_sha256'],
               'development_sha256':sha_file(DEVELOPMENT),'rows_sha256':job['rows_sha256'],
               'original_source_identity':config['source_identity'],
               'implementation_sha256':sha_file(__file__)}
    return job, rows, terminal['request_metadata_sha256'], commits, binding


def reference(row, index, metadata_sha, commits):
    from .paper_wildchat_events import unpack
    folder = paper1600_reference.request_folder(REFERENCE,row['id'],index,1600)
    meta = folder/'metadata.json'
    require(sha_file(meta)==metadata_sha[row['id']], 'Original per-request metadata changed')
    record = read_json(meta)
    path = folder/'local.pwc'
    key = f'requests/{folder.name}/local.pwc'
    require(sha_file(path)==record['local_pwc_sha256']==commits[index//80][key], 'Old 50:50 events changed')
    rid,category,events = unpack(path.read_bytes())
    require(rid==row['id'] and category==row['category'], 'Original row identity differs')
    return record,events


def weighted(history):
    import numpy as np
    state = history.state
    original = state._score_layer
    def score(bank,layer,qa,qm):
        result = original(bank,layer,qa,qm)
        part = state._work[bank]
        result[:] = np.float32(.4)*part['a']+np.float32(.6)*part['m']
        return result
    state._score_layer = score


def compare(a,b,original):
    data = [[[0]*10 for _ in range(26)] for _ in range(2)]
    for i, (x,y,old) in enumerate(zip(a,b,original,strict=True)):
        require(all(x[k]==old[k] for k in FIELDS if k!='scope')
                and x['scope']==old['scope'],f'50:50 reference mismatch at event {i} for {x["request_id"]}')
        require((x['decode_step'],x['target_layer'],x['native_selected_experts'])==
                (y['decode_step'],y['target_layer'],y['native_selected_experts']),
                'Both arms must use the same true Gate labels')
        truth = set(x['native_selected_experts'])
        e0,e1 = set(x['predicted_experts']),set(y['predicted_experts'])
        h0,h1 = len(e0&truth),len(e1&truth)
        same = (x['candidate_source'],x['candidate'])==(y['candidate_source'],y['candidate'])
        row = data[int(x['decode_step']==0)][x['target_layer']-1]
        for k,n in enumerate((1,h0,h1,h0==6,h1==6,x['fallback_reason'] is not None,
                              y['fallback_reason'] is not None,same,e0==e1,h1>h0)):
            row[k] += n
    return data


def evaluate(directory, rows, history, candidate, engine, capture, *,
             metadata_sha, commits, binding, guard, progress):
    from .coarse1000_layer1_eval import replay_request
    streams = {'equal':(history,engine),'weighted':(candidate,None)}
    def run_one(row,index):
        guard()
        old, expected = reference(row,index,metadata_sha,commits)
        out = capture(row)
        n = out['decode_steps']
        require((out['generated_token_ids'],out['stop_reason'])==
                (old['generated_token_ids'],old['stop_reason']) and len(expected)==n*26 and
                out['route_checks']==n*26 and out['residual_checks']==n*54 and len(out['cache_checks'])==n+1,
                f'Native generation or capture coverage differs for {row["id"]}')
        events = []
        for hist in (history,candidate):
            require(row['id'] not in hist.completed_requests and row['id'] not in hist.coarse_ids,
                    'Request already published in this stream')
            item = replay_request(hist.state,hist.predictor,row,out['trace'],out['supplement'],guard=guard)
            events.append(item['events'])
            hist.completed_requests[row['id']] = n
        counts = compare(*events,expected)
        return dict(request_id=row['id'],category=row['category'],decode_steps=n,counts=counts,
                    original_trace_reproduced=True,original_events_checked=len(expected))
    def write_result(folder,index,row,value):
        name = f'requests/{index:04d}.json'
        atomic_json(folder/name,value)
        return [name]
    def save_checkpoint(folder,end):
        results = {}
        for key,(hist,cache) in streams.items():
            paper1600_checkpoint.save(folder/key,hist,cache,stream_position=end,
                                      stream_total=len(rows),random_state=None,budget=budget)
            results[key] = sha_file(folder/key/'checkpoint.json')
        out = dict(position=end,streams=results)
        atomic_json(folder/'checkpoint.json',out)
        return out
    def restore_checkpoint(folder,end):
        manifest = read_json(folder/'checkpoint.json')
        require(manifest['position']==end and set(manifest['streams'])==set(streams), 'Paired state changed')
        for key,(hist,cache) in streams.items():
            require(sha_file(folder/key/'checkpoint.json')==manifest['streams'][key], 'One LRU64 state changed')
            restored = paper1600_checkpoint.restore(folder/key,hist,cache,observe=guard)
            require(restored['stream_position']==end and set(hist.completed_requests)==
                    {r['id'] for r in rows[:end]}, 'Restored stream position differs')
    return paper1600_stream.run(directory,rows,arm='local',binding=binding,run_one=run_one,
        write_result=write_result,save_checkpoint=save_checkpoint,restore_checkpoint=restore_checkpoint,
        guard=guard,budget=budget,progress=progress)



def checkpoint_contract(arrays, coordinates, bindings, guard):
    """Round-trip a completed, populated CPU history for each weight."""
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from coarse1000_lru64_v1.policy import make_state
    from .fine_sim_lru_state import payload_sha

    original = {name:arrays[key][0] for name,key in (('a','values_a'),('m','values_m'))}
    original.update({key:arrays[key][:,0] for key in ('keys_a','keys_m','flags')})
    with TemporaryDirectory(dir=EXECUTION, prefix='checkpoint-contract-') as path:
        for i in range(2):
            state = make_state(arrays,coordinates,'lru64',bindings=bindings)
            ids = {f'fixture-{k}':2 for k in range(80)}
            coord = dict(request_id='fixture-0',document_group='fixture-group',
                         category='knowledge',decode_step=1)
            proof = state.commit(original,coord)
            require(proof['action']=='insert','Checkpoint fixture needs one occupied slot')
            before = payload_sha(state._slot_record(proof['slot']))
            current = SimpleNamespace(state=state,completed_requests=ids,_request=None)
            folder = Path(path)/str(i)
            paper1600_checkpoint.save(folder,current,None,stream_position=80,
                                      stream_total=1600,random_state=None,budget=budget)
            fresh = SimpleNamespace(state=make_state(arrays,coordinates,'lru64',bindings=bindings),
                                    completed_requests={},_request=None)
            restored = paper1600_checkpoint.restore(folder,fresh,None,observe=guard)
            slot, = fresh.state.lru_slots
            require(restored['stream_position']==80 and fresh.completed_requests==ids
                    and fresh.state.coordinates[slot]==coord
                    and payload_sha(fresh.state._slot_record(slot))==before,
                    'CPU LRU checkpoint round-trip differs')
    print('Both populated CPU LRU64 checkpoint round-trips passed',flush=True)


def worker(lease):
    import torch
    from . import cache_transfer_probe as probe, paper1600_cache, paper1600_capture_live, paper1600_model
    from . import prefetch_p75_cache as capacity
    from .cache_ablation_gpu import _apply_precision
    from .coarse_replay import context
    from .cpu_shared_completion import installed as shared
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_cleanup import close_resources
    from .paper1600_local import StreamHistory26
    from .paper1600_prefill import installed as prefill
    from .paper1600_sealed_bank import load_banks
    from .prefetch_cache_fast import installed as cache_fast
    from .prefetch_hotpath import installed as hotpath
    from .prefetch_native_h2d import installed as native_h2d, load as h2d_load
    from .prefetch_runtime_capture import installed as native_export
    from .prefetch_transfer_finish import installed as transfer_finish
    from .shared_during_copy import cache_binding, SharedDuringCopies
    from .wildchat_ready_cpu import load as scored_load
    import sys

    guard = lambda:check_lease(lease)
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1,'Fixed runtime needed')
    guard(); job,rows,metadata_sha,commits,binding = source()
    job = dict(job,lease_path=lease)
    records = {r['id']:{k:r[k] for k in ('id','category','document_group','prompt')} for r in rows}
    metadata = {r['id']:{'input_ids':r['input_ids']} for r in rows}
    _apply_precision(torch)
    ctx = memory = None
    with ExitStack() as stack:
        banks,*_ = stack.enter_context(load_banks(guard=guard,budget=budget))
        arrays,coords,audit = banks['candidate']
        require(audit['selection_sha256']==binding['coarse_selection_sha256'],'Current coarse bank differs')
        gate = context(job['model_path'])
        scored = scored_load()
        args = dict(lease=lease,scored_module=scored,bindings={
            'model_revision':job['model_revision'],
            'source_revision':read_json(OLD/'config.json')['dataset_revision'],
            'coarse_sha256':audit['selection_sha256']})
        equal = StreamHistory26(arrays,coords,gate,**args)
        candidate = StreamHistory26(arrays,coords,gate,**args)
        weighted(candidate)
        checkpoint_contract(arrays,coords,args['bindings'],guard)

        h2d = h2d_load()
        stack.enter_context(capacity.memory_target())
        stack.enter_context(paper1600_cache.installed())
        stack.enter_context(cache_binding())
        memory = SampledMemoryGuard(probe.nvml_snapshot,probe.enforce_device_limit,lease,
            interval=.5,stale_after=3.,fault_path=ROOT/'memory_fault.json').start()
        try:
            with execution('l1',torch),shared():
                ctx,layout,plan,cap,move,*_ = paper1600_model.build(
                    job,memory,arm='demand',records=records,metadata=metadata)
            compute = SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)
            def capture(row):
                guard()
                with execution('demand',torch), shared(), ExitStack() as scopes:
                    for scope in (prefill(),native_h2d(ctx,module=h2d),transfer_finish(True),cache_fast(True),
                                  hotpath(True),native_export(),compute.installed(audit=False)):
                        scopes.enter_context(scope)
                    out = paper1600_capture_live.capture(ctx,layout,plan,cap,move,memory,row)
                    compute.validate(out['decode_steps'])
                    return out
            def progress(value):
                atomic_json(ROOT/'progress.json',value)
                if value['completed']%10==0:
                    print(value,flush=True)
            result = evaluate(ROOT/'stream',rows,equal,candidate,ctx.expert_slot_engine,capture,
                metadata_sha=metadata_sha,commits=commits,binding=binding,guard=guard,progress=progress)
        finally:
            close_resources(ctx,memory,sys.exception(),close_slots=close_persistent_slots)
    require(result['completed']==1600 and result['blocks']==20,'Stream incomplete')
    atomic_json(ROOT/'worker_complete.json',{'stream':result,'binding':binding,'budget':budget()})


def report():
    import csv
    import hashlib
    from statistics import fmean
    from . import paper_wildchat_stats as stats

    _,rows,_,_,binding = source()
    directory = ROOT/'stream'
    identity = paper1600_stream._identity('local',rows,binding)
    completed = read_json(ROOT/'worker_complete.json')
    require(completed['binding']==binding and completed['stream']['identity']==identity
            and completed['stream']['completed']==1600,'The exact paired stream must finish first')
    table = [[],[]]
    rows_out = []
    for start in range(0,1600,80):
        folder = directory/f'block-{start:04d}-{start+80:04d}'
        paper1600_stream._read_completed(folder,identity,start,rows[start:start+80])
        for i in range(start,start+80):
            obj = read_json(folder/'requests'/f'{i:04d}.json')
            row = rows[i]
            n = obj['decode_steps']
            require(obj['request_id']==row['id'] and obj['category']==row['category']
                    and obj['original_trace_reproduced'] and obj['original_events_checked']==n*26,
                    'Request verification or order changed')
            arms = [dict(request_id=row['id'],category=row['category'],layers={}) for _ in ARMS]
            for step,scope in enumerate(('main','first_decode')):
                for layer,group in enumerate(obj['counts'][step],1):
                    count,h0,h1,e0,e1,f0,f1,same_row,same_set,better = group
                    require(count==(max(0,n-1) if step==0 else int(n>0)), 'Wrong event denominator')
                    for j,(hit,exact,fallback) in enumerate(zip((h0,h1),(e0,e1),(f0,f1),strict=True)):
                        values = dict(n=count,recall=hit/(6*count) if count else None,
                                      exact=exact/count if count else None,
                                      fallback=fallback/count if count else None)
                        arms[j]['layers'].setdefault(str(layer),{})[scope] = values
                        rows_out.append(dict(request_id=row['id'],category=row['category'],method=ARMS[j],
                                      scope=scope,layer=layer,**values,
                                      equal_history_rows=same_row,equal_prediction_sets=same_set,
                                      weighted_higher_recall_events=better))
            for record,arm in zip(arms,table,strict=True):
                arm.append(record)
    for t in table:
        stats.require_full_cohort(t)
    def save(name,records):
        with (ROOT/name).open('w',newline='') as handle:
            w = csv.DictWriter(handle,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    all_summary,per_category,per_layer,delta = [],[],[],[]
    for scope in ('main','first_decode'):
        for span,layers in (('layers2_26',tuple(range(2,27))),('layers1_26',stats.LAYERS),('layer1',(1,))):
            with patch.object(stats,'LAYERS',layers):
                parts = [stats.summarize(t,scope=scope) for t in table]
                comparison = stats.paired_block_bootstrap(*table,scope=scope,draws=2000,seed=17,block_size=40)
                delta.append(dict(scope=scope,span=span,**comparison))
                for label,s,t in zip(ARMS,parts,table,strict=True):
                    total = sum(r['layers'][str(l)][scope]['n'] for r in t for l in layers)
                    valid = sum(any(r['layers'][str(l)][scope]['n'] for l in layers) for r in t)
                    all_summary.append(dict(method=label,span=span,events=total,valid_requests=valid,**s['overall']))
                    if span=='layers1_26':
                        per_layer.extend(dict(method=label,scope=scope,**row) for row in s['global_layers'])
                    per_category.extend(dict(method=label,scope=scope,span=span,**row) for row in s['by_category'])
    old = OLD/'accuracy/main_summary/quality_overall.csv'
    with old.open() as handle:
        refs = {(r['scope'],r['method']):r for r in csv.DictReader(handle)}
    for entry in all_summary:
        if entry['method']=='50:50' and entry['span']=='layers1_26':
            reference = refs[entry['scope'],'local']
            require(all(abs(entry[k]-float(reference[k]))<1e-12 for k in ('recall','exact','fallback')),
                    'Reproduced old aggregate differs')
    save('quality.csv',all_summary)
    save('by_category.csv',per_category)
    save('by_layer.csv',per_layer)
    save('by_request_layer.csv',rows_out)
    atomic_json(ROOT/'paired.json',delta)
    d = next(x for x in delta if x['scope']=='main' and x['span']=='layers2_26')
    lines = ['# WildChat 1600 题检索权重复核','',
             '原八类各 200 题，原请求顺序。每题共享一次原生 BF16 生成，两档分别维护 LRU64。逐事件核对生成、真实路由和原 50:50 记录。主结果覆盖物理第 2–26 层，排除首个 decode。','',
             '| 权重 | 有效请求 | 事件 | Recall@6 | 完整 Top-6 |',
             '|---|---:|---:|---:|---:|']
    for row in all_summary:
        if row['span']=='layers2_26' and row['scope']=='main':
            lines.append(f"| {row['method']} | {row['valid_requests']} | {row['events']} | {100*row['recall']:.4f}% | {100*row['exact']:.4f}% |")
    lines.extend(['','配对差值采用 40:60 减 50:50。按类内连续 40 题分块，配对 bootstrap 2,000 次。','',
                  '```json', __import__('json').dumps(d,ensure_ascii=False,indent=2),'```',''])
    (ROOT/'summary.md').write_text('\n'.join(lines))
    files = ('quality.csv','by_category.csv','by_layer.csv','by_request_layer.csv','paired.json','summary.md')
    atomic_json(ROOT/'report.json',{'binding':binding,'files':{n:sha_file(ROOT/n) for n in files}})


def run():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(parents=True,exist_ok=True)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        budget(32<<20)
        source()
        done = ROOT/'gpu_owner.json'
        with patch.object(runtime,'ROOT',ROOT), patch.object(runtime,'EXECUTION',EXECUTION), \
                patch.object(runtime,'budget',budget):
            if not done.exists():
                attempt = runtime.run_gpu(lambda lease:['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                    'OPENBLAS_NUM_THREADS=1','python3','-B','-m','moe_am.wildchat_weight_1600',
                    'worker','--lease',lease],label=CAMP)
                result = ROOT/'worker_complete.json'
                atomic_json(done,{'attempt':str(attempt),'worker_sha256':sha_file(result)})
            require(read_json(done)['worker_sha256']==sha_file(ROOT/'worker_complete.json'),
                    'Native run receipt differs')
            report_done = ROOT/'report_owner.json'
            if not report_done.exists():
                attempt = runtime.run_cpu(['env','CUDA_VISIBLE_DEVICES=','python3','-B','-m',
                    'moe_am.wildchat_weight_1600','report'],label=CAMP+'-report')
                atomic_json(report_done,{'attempt':str(attempt),'report_sha256':sha_file(ROOT/'report.json')})
        print(ROOT/'summary.md',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('run','worker','report','status'))
    p.add_argument('--lease')
    args = p.parse_args()
    if args.mode=='run':
        run()
    elif args.mode=='worker':
        require(bool(args.lease),'Admission lease required')
        worker(args.lease)
    elif args.mode=='report':
        report()
    else:
        from collections import Counter
        blocks = sorted((ROOT/'stream').glob('block-*/commit.json'))
        n = read_json(blocks[-1])['end'] if blocks else 0
        print(dict(sealed=n,total=1600,progress=read_json(ROOT/'progress.json')
                   if (ROOT/'progress.json').exists() else None,
                   validated_report=(ROOT/'report_owner.json').exists()))


if __name__=='__main__':
    main()
