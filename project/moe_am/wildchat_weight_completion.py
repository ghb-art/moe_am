"""Complete the five-weight WildChat study with the three missing settings."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path
import sys
import time
from unittest.mock import patch

from . import paper1600_checkpoint as checkpoint, paper1600_stream as stream
from . import wildchat_weight_1600 as pair
from .common import atomic_json, check_lease, now, read_json, sha_file
from .history_bank_capacity import ROOT as CAPACITY
from .history_bank_review import completed_weight_report
from .paper_wildchat_supervisor import budget as project_budget

ROOT = pair.RESULTS / 'deepseek_wildchat1600_weight_five_v1'
EXECUTION = pair.EXECUTION.with_name(ROOT.name)
NEW = (35, 45, 55)
ALL = (35, 40, 45, 50, 55)
TOTAL = 1600
BLOCK = stream.BLOCK_SIZE
LABEL = 'wildchat-weight-completion'


def name(percent):
    return f'{percent}:{100-percent}'


def budget(extra=0):
    usage = project_budget(extra, root=ROOT, execution=EXECUTION)
    pair.require(usage['new_bytes'] + extra <= 128 << 20, '128 MiB output budget reached')
    return usage


def prerequisite():
    path = CAPACITY / 'complete.json'
    if not path.is_file():
        return None
    record = read_json(path)
    pair.require(sha_file(CAPACITY/'summary.md') == record['summary_sha256']
                 and set(record['owner_sha256']) == {'development', '17', '23', 'report'},
                 'Capacity study completion receipt differs')
    for stage,digest in record['owner_sha256'].items():
        pair.require(sha_file(CAPACITY/f'{stage}_owner.json') == digest,
                     f'Capacity owner receipt differs: {stage}')
    return sha_file(path)


def inputs():
    job, rows, metadata_sha, commits, original = pair.source()
    pair_report = completed_weight_report(pair.ROOT)
    capacity = prerequisite()
    pair.require(bool(pair_report and capacity), 'Previous studies must be sealed')
    manifest = read_json(pair.ROOT/'report.json')
    pair.require(manifest['binding'] == original, 'Previous two-weight report identity differs')
    completion = read_json(pair.ROOT/'worker_complete.json')
    pair.require(completion['binding'] == original and completion['stream']['completed'] == TOTAL
                 and completion['stream']['blocks'] == TOTAL//BLOCK,
                 'Previous two-weight measurements are incomplete')
    recovered = pair.ROOT/'report_recovery.json'
    if recovered.exists():
        receipt = read_json(pair.ROOT/'report_owner.json')
        pair.require(receipt['recovery_sha256'] == sha_file(recovered)
                     and read_json(recovered)['worker_sha256'] == sha_file(pair.ROOT/'worker_complete.json'),
                     'Recovered two-weight result identity differs')
    binding = dict(original=original, existing_pair_report_sha256=pair_report,
                   existing_pair_worker_sha256=sha_file(pair.ROOT/'worker_complete.json'),
                   preceding_capacity_sha256=capacity, weights=list(NEW),
                   implementation_sha256=sha_file(__file__),
                   report_source_sha256=sha_file(Path(__file__).with_name('wildchat_weight_completion_report.py')))
    return job, rows, metadata_sha, commits, binding


def set_weight(history, percent):
    import numpy as np

    state = history.state
    original = state._score_layer
    wa, wm = np.float32(percent/100), np.float32((100-percent)/100)

    def score(bank, layer, qa, qm):
        combined = original(bank, layer, qa, qm)
        parts = state._work[bank]
        combined[:] = wa*parts['a'] + wm*parts['m']
        return combined

    state._score_layer = score


def count_scores(events, reference):
    """Check native IDs and event identities before scoring each Top-6."""
    data = [[[0,0,0,0] for _ in range(26)] for _ in range(2)]
    check = ('request_id', 'category', 'decode_step', 'target_layer', 'scope', 'native_selected_experts')
    for event, old in zip(events, reference, strict=True):
        pair.require(all(event[k] == old[k] for k in check),
                     'Replayed event identity or true native Gate differs')
        predicted = set(event['predicted_experts'])
        pair.require(len(predicted) == 6 and all(type(i) is int and 0 <= i < 64 for i in predicted),
                     'Replayed prediction must contain six expert IDs')
        hit = len(predicted.intersection(old['native_selected_experts']))
        out = data[int(old['decode_step']==0)][old['target_layer']-1]
        out[0] += 1
        out[1] += hit
        out[2] += hit==6
        out[3] += event['fallback_reason'] is not None
    return data


@contextmanager
def native_capture(torch, job, rows, lease, guard):
    """Use the same demand cache, model placement and native hooks as the pair."""
    from . import cache_transfer_probe as probe, paper1600_cache, paper1600_capture_live, paper1600_model
    from . import prefetch_p75_cache as capacity
    from .cache_ablation_gpu import _apply_precision
    from .cpu_shared_completion import installed as shared
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_cleanup import close_resources
    from .paper1600_prefill import installed as prefill
    from .prefetch_cache_fast import installed as cache_fast
    from .prefetch_hotpath import installed as hotpath
    from .prefetch_native_h2d import installed as native_h2d, load as h2d_load
    from .prefetch_runtime_capture import installed as native_export
    from .prefetch_transfer_finish import installed as transfer_finish
    from .shared_during_copy import cache_binding, SharedDuringCopies

    job = dict(job, lease_path=lease)
    records = {r['id']:{k:r[k] for k in ('id','category','document_group','prompt')} for r in rows}
    metadata = {r['id']:dict(input_ids=r['input_ids']) for r in rows}
    _apply_precision(torch)
    ctx = None
    h2d = h2d_load()
    with capacity.memory_target(), paper1600_cache.installed(), cache_binding():
        memory = SampledMemoryGuard(probe.nvml_snapshot, probe.enforce_device_limit, lease,
            interval=.5, stale_after=3., fault_path=ROOT/'memory_fault.json').start()
        try:
            with execution('l1',torch), shared():
                ctx,layout,plan,cap,move,*_ = paper1600_model.build(
                    job,memory,arm='demand',records=records,metadata=metadata)
            compute = SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)

            def capture(row):
                guard()
                with execution('demand',torch), shared(), ExitStack() as scopes:
                    for scope in (prefill(), native_h2d(ctx,module=h2d), transfer_finish(True),
                                  cache_fast(True), hotpath(True), native_export(), compute.installed(audit=False)):
                        scopes.enter_context(scope)
                    captured = paper1600_capture_live.capture(ctx,layout,plan,cap,move,memory,row)
                    compute.validate(captured['decode_steps'])
                    return captured

            yield capture, ctx.expert_slot_engine
        finally:
            close_resources(ctx,memory,sys.exception(),close_slots=close_persistent_slots)


def checkpoint_callbacks(histories, engine, rows, guard):
    # Save one GPU expert layout and each arm's separate LRU64 state.
    arms = {str(weight):(histories[weight], engine if weight==NEW[0] else None) for weight in NEW}

    def save(folder, end):
        hashes = {}
        for k,(history,cache) in arms.items():
            checkpoint.save(folder/k, history, cache, stream_position=end, stream_total=TOTAL,
                            random_state=None, budget=budget)
            hashes[k] = sha_file(folder/k/'checkpoint.json')
        receipt = dict(position=end, arms=hashes)
        atomic_json(folder/'checkpoint.json', receipt)
        return receipt

    def restore(folder, end):
        receipt = read_json(folder/'checkpoint.json')
        pair.require(receipt['position']==end and set(receipt['arms'])==set(arms), 'Checkpoint scope differs')
        expected = {r['id'] for r in rows[:end]}
        for k,(history,cache) in arms.items():
            pair.require(sha_file(folder/k/'checkpoint.json') == receipt['arms'][k],
                         'One LRU64 checkpoint changed')
            restored = checkpoint.restore(folder/k, history, cache, observe=guard)
            pair.require(restored['stream_position']==end and set(history.completed_requests)==expected,
                         'Checkpoint request order differs')

    return save, restore


def evaluate(rows, histories, control, capture, engine, metadata_sha, commits, binding, guard):
    from .coarse1000_layer1_eval import replay_request

    def run_one(row, index):
        old, expected = pair.reference(row,index,metadata_sha,commits)
        captured = capture(row)
        n = captured['decode_steps']
        pair.require((captured['generated_token_ids'], captured['stop_reason']) ==
                     (old['generated_token_ids'], old['stop_reason']) and len(expected)==n*26
                     and captured['route_checks']==n*26 and captured['residual_checks']==n*54
                     and len(captured['cache_checks'])==n+1, 'Original native generation differs')

        def replay(history):
            pair.require(row['id'] not in history.completed_requests and row['id'] not in history.coarse_ids,
                         'Current request already belongs to history')
            value = replay_request(history.state, history.predictor, row, captured['trace'],
                                   captured['supplement'], guard=guard)['events']
            history.completed_requests[row['id']] = n
            return value

        if index < 2:
            audit = replay(control)
            for actual,saved in zip(audit,expected,strict=True):
                pair.require(all(actual[k]==saved[k] for k in pair.FIELDS),
                             'Initial 50:50 predictor control does not reproduce the original')
        arm_counts = {str(k):count_scores(replay(histories[k]),expected) for k in NEW}
        return dict(request_id=row['id'], category=row['category'], decode_steps=n,
                    native_labels_verified=len(expected), counts=arm_counts,
                    original_50_reference_checked=index<2)

    def write(folder, index, row, value):
        path = f'requests/{index:04d}.json'
        atomic_json(folder/path,value)
        return [path]

    def progress(value):
        atomic_json(ROOT/'progress.json',value)
        if value['completed'] % 10 == 0:
            print(value, flush=True)

    save,restore = checkpoint_callbacks(histories, engine, rows, guard)
    return stream.run(ROOT/'stream', rows, arm='local', binding=binding,
                      run_one=run_one, write_result=write, save_checkpoint=save,
                      restore_checkpoint=restore, guard=guard, budget=budget, progress=progress)


def worker(lease):
    import torch
    from .coarse_replay import context
    from .paper1600_local import StreamHistory26
    from .paper1600_sealed_bank import load_banks
    from .wildchat_ready_cpu import load as scored_load

    pair.require(lease and torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1,
                 'Fixed runtime and an active lease are required')
    guard = lambda:check_lease(lease)
    guard()
    job, rows, metadata_sha, commits, binding = inputs()
    pair.require(read_json(ROOT/'config.json')==binding, 'Scientific binding changed')
    with load_banks(guard=guard,budget=budget) as (banks,*_):
        arrays, coords, audit = banks['candidate']
        pair.require(audit['selection_sha256']==binding['original']['coarse_selection_sha256'],
                     'The original coarse bank differs')
        params = context(job['model_path'])
        args = dict(lease=lease, scored_module=scored_load(), bindings={
            'model_revision':job['model_revision'],
            'source_revision':read_json(pair.OLD/'config.json')['dataset_revision'],
            'coarse_sha256':audit['selection_sha256']})
        histories = {k:StreamHistory26(arrays,coords,params,**args) for k in NEW}
        control = StreamHistory26(arrays,coords,params,**args)
        for k,hist in histories.items():
            set_weight(hist,k)
        with native_capture(torch, job, rows, lease, guard) as (capture,engine):
            result = evaluate(rows,histories,control,capture,engine,metadata_sha,commits,binding,guard)
    pair.require(result['completed']==TOTAL and result['blocks']==TOTAL//BLOCK,'Stream did not finish')
    atomic_json(ROOT/'worker_complete.json',dict(binding=binding,stream=result,budget=budget()))


def run():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits
    from .qwen36_exit_control import exit_race_control

    require_controller_limits()
    ROOT.mkdir(parents=True,exist_ok=True)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'report_owner.json').exists():
            return

        def status(phase, **detail):
            atomic_json(ROOT/'status.json',dict(phase=phase,updated=now(),**detail))

        try:
            status('waiting_for_capacity_review', prerequisite=str(CAPACITY/'complete.json'))
            while prerequisite() is None:
                time.sleep(45)
            *_, binding = inputs()
            config = ROOT/'config.json'
            pair.require(not config.exists() or read_json(config)==binding,'Cannot resume a different study')
            budget(32<<20)
            atomic_json(config,binding)
            finished = ROOT/'worker_complete.json'
            owner = ROOT/'gpu_owner.json'
            with patch.object(runtime,'ROOT',ROOT), patch.object(runtime,'EXECUTION',EXECUTION), patch.object(runtime,'budget',budget):
                if not owner.exists():
                    pair.require(not finished.exists(),'Worker finished without an owner receipt. Verify its terminal and release state.')
                    status('native_generation')
                    with exit_race_control() as observations:
                        try:
                            attempt = runtime.run_gpu(lambda lease:[
                                'env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                                'python3','-B','-m','moe_am.wildchat_weight_completion',
                                'worker','--lease',lease],label=LABEL)
                        finally:
                            atomic_json(EXECUTION/'exit_observations.json',observations)
                    atomic_json(owner,dict(attempt=str(attempt),worker_sha256=sha_file(finished)))
                pair.require(read_json(owner)['worker_sha256']==sha_file(finished),'Worker proof changed')
                status('report')
                attempt = runtime.run_cpu(['env','CUDA_VISIBLE_DEVICES=','python3','-B','-m',
                    'moe_am.wildchat_weight_completion','report'],label=LABEL+'-report')
                atomic_json(ROOT/'report_owner.json',dict(attempt=str(attempt),
                            report_sha256=sha_file(ROOT/'report.json')))
            status('complete')
        except Exception as error:
            status('interrupted',error=repr(error))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('run','worker','report','status'))
    p.add_argument('--lease')
    args = p.parse_args()
    if args.mode=='run':
        run()
    elif args.mode=='worker':
        worker(args.lease)
    elif args.mode=='report':
        from .wildchat_weight_completion_report import report
        report()
    else:
        for item in ('status.json','progress.json'):
            if (ROOT/item).is_file():
                print(read_json(ROOT/item))


if __name__=='__main__':
    sys.modules[__spec__.name] = sys.modules[__name__]
    main()
