"""Rebuild the historical prefix and instrument only the 70th WildChat request."""
import argparse
from collections import deque
from contextlib import ExitStack
import gc
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .gap80_worker import reference_predictions
from .paper_baselines1600 import require

TARGET_INDEX = 69
REQUEST_ID = 'wildchat:sample-0004'
RUN_ID = 'stall70_retest'


def old_prefix_evidence(root, rows):
    proof = read_json(root/'complete.json')
    path = root/'diagnostic/complete.json'
    require(proof['passed'] and sha_file(path) == proof['diagnostic_sha256'], 'Unverified original')
    receipt = read_json(path)
    base = Path(receipt['stream_path'])
    require(receipt['completed'] == len(rows) == 80 and rows[TARGET_INDEX]['id'] == REQUEST_ID
            and base.resolve().is_relative_to(root.resolve()), 'Original stream, target or geometry differs')
    commits, checks = {}, []
    for end in range(5,71,5):
        block = f'block-{end-5:04}-{end:04}'
        path = base/block/'commit.json'
        require(sha_file(path) == receipt['ledger'][block+'/commit.json'], 'Original block was changed')
        value = commits[end] = read_json(path)
        require(value['request_ids'] == [r['id'] for r in rows[end-5:end]], 'Original prefix order differs')
        for i in range(end-5,end):
            name = f'requests/{i:04}/diagnostic.json'
            require(sha_file(path.parent/name) == value['files'][name], 'Original request receipt changed')
            row = read_json(path.parent/name)
            checks.append({k: row[k] for k in ('request_id','prediction_sha256','generation_sha256',
                                                'native_sha256','decode_steps','stop_reason')})
    return checks, commits


def verify_rebuilt_checkpoint(folder, old_commit):
    """Compare even metadata, normalizing only the absolute path of the identical fine payload."""
    rebuilt = read_json(folder/'checkpoint.json')
    old = old_commit['checkpoint']
    require(rebuilt['payload_sha256'] == old['payload_sha256'] and rebuilt['payload_bytes'] == old['payload_bytes']
            and rebuilt['stream_position'] == old['stream_position'] and len(rebuilt['fine']['slots'])==old['slots'],
            'Rebuilt fine-history payload differs at '+str(old['stream_position']))
    here = str(folder/rebuilt['payload_name'])
    was = str(Path(old['path']).parent/rebuilt['payload_name'])
    for slot in rebuilt['fine']['slots']:
        ref = slot['source_ref']
        require(ref['trace_path'] == here and ref['trace_sha256'] == old['payload_sha256'],
                'Reconstructed slot refers to a different local payload')
        ref['trace_path'] = was
    raw = (json.dumps(rebuilt, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    matched = hashlib.sha256(raw).hexdigest()
    require(matched == old_commit['checkpoint_manifest_sha256'],
            'Restored state metadata differs from original block '+str(old['stream_position']))
    return matched


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    import torch
    from paper80_optimization import core
    from paper80_v2 import batch, matcher, resident
    from . import (cache_followup_history as history, cache_followup_live as followup, gap80_analysis, gap80_probe,
                   gap80_stall_control as control, gap80_stall_probe as stall_probe, gap80_stall_report as report,
                   paper1600_checkpoint as checkpoint, paper1600_live as live, paper1600_model as model,
                   paper1600_stream as stream, paper1600_system_worker as system,
                   paper_baselines1600 as baseline, paper_baselines_cache as cache,
                   paper_baselines_single as single, paper_baselines_worker as old_worker,
                   paper_wildchat_supervisor as supervisor)
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(control.EXECUTION.resolve()),
            'Job outside experiment execution tree')
    job = read_json(path)
    require((job['stage'],job['policy'],job['arm'],job['round']) == ('stall70','none','local',0), 'Unknown job')
    cfg = read_json(control.ROOT/'config.json')
    require(sha_file(control.ROOT/'config.json')==job['config_sha256'] and digest(cfg)==job['binding'] and
            sha_file(baseline.ROOT/'config.json') == cfg['baseline_config_sha256'] and
            all(sha_file(control.PROJECT/k)==v for k,v in cfg['sources'].items()), 'Config or source changed')
    orig = Path(cfg['original_root'])
    require(sha_file(orig/'config.json')==cfg['original_config_sha256'] and
            (cfg['request_index'],cfg['step'],cfg['layer'],cfg['repetitions']) == (69,31,3,3), 'Target changed')
    baseline_cfg = read_json(baseline.ROOT/'config.json')
    h = baseline_cfg['history']
    require(baseline_cfg['sources']==baseline.manifest() and
            (h['coarse'],h['fine'],h['attention_percent'],baseline_cfg['common_slots'],
             baseline_cfg['prefetch_inflight']) == (384,64,40,895,1), 'Baseline changed')
    out = control.ROOT/'diagnostic'
    require(not (out/'complete.json').exists(), 'Worker already committed')
    guard = lambda: check_lease(job['lease_path'])
    guard()
    torch.set_num_threads(1)
    source, inputs = followup.original_inputs('local', RUN_ID, job['lease_path'])
    rows, meta, _, order = inputs
    checks, original_commits = old_prefix_evidence(orig, rows)
    old_predictions = reference_predictions(rows, order)
    for check in checks:
        require(check['prediction_sha256']==old_predictions[check['request_id']]['prediction_sha256'],
                'Old predictor references disagree')
    observed = deque()
    handles = {}
    phase = 'warmup'
    original_build, original_stream = model.build, stream.run

    def build(*args, **kw):
        values = original_build(*args, **kw)
        handles['ctx'] = values[0]
        values[-1].update(method='local', common_cache='none', diagnostic=True, resident_layers=[],
                          max_prefetch_inflight=1, history_capacity=[384,64], attention_percent=40)
        return values

    def dispatch(ctx, layout, plan, cap, move, monitor, record, metadata, *, arm, maximum, **kw):
        require(arm=='local', 'Only the local CPU predictor is authorized')
        rid = record['id']
        maximum = 9 if phase=='warmup' else maximum
        with cache.decode_boundaries(ctx, expire=True) as boundaries, ExitStack() as probes:
            if phase=='retest':
                require(rid==REQUEST_ID, 'Retest on wrong prompt')
                stall = probes.enter_context(stall_probe.capture(ctx,rid))
            if phase!='warmup':
                regular = probes.enter_context(gap80_probe.capture(ctx,rid))
            result = followup.local_request(ctx,layout,plan,cap,move,monitor,record,metadata,maximum,handles['runner'])
            probes.close()
            result['reuse_lifetime_checks'] = boundaries(result['decode_steps'])
            if phase!='warmup':
                trace = regular.resolve(result, record['expert_ids'])
                if phase=='retest':
                    trace['stall'] = stall.resolve(trace)
                result['_stall_trace'] = trace
        return result

    def stream_run(directory, sequence, *, arm, run_one, guard, **kw):
        nonlocal phase
        ctx = handles['ctx']

        def checked(row,index):
            gen2_before = gc.get_stats()[2]['collections']
            r = run_one(row,index)
            r['_gen2_collections'] = gc.get_stats()[2]['collections']-gen2_before
            require(len(observed)==1 and observed.popleft() in (0,1), 'Single-copy limit exceeded')
            require(r['generated_token_ids']==meta[row['id']]['generated_token_ids'][:9 if phase=='warmup' else 65],
                    'Generated token IDs differ')
            if phase!='warmup':
                signature = dict(request_id=row['id'], prediction_sha256=followup._checked_predictions(r,True),
                                 native_sha256=r['native_expert_sha256'], generation_sha256=digest(r['generated_token_ids']),
                                 decode_steps=r['decode_steps'], stop_reason=r['stop_reason'])
                require(signature == checks[index], 'Native or predictor reference differs at '+str(index))
                r['_signature'] = signature
            return r

        warm = checked(sequence[0],0)
        require(warm['decode_steps']==min(8,len(meta[sequence[0]['id']]['generated_token_ids'])-1),'Warmup differs')
        del warm
        ctx.cpu_history.reset_stream()
        phase = 'prefix'

        def save(folder,end):
            v = checkpoint.save(folder,ctx.cpu_history,None,stream_position=end,stream_total=80,
                                random_state=None,budget=control.budget)
            if end in original_commits:
                v['original_manifest_sha256'] = verify_rebuilt_checkpoint(folder,original_commits[end])
            return v

        def restore(folder,end):
            v = checkpoint.restore(folder,ctx.cpu_history,None,observe=guard)
            require(v['stream_position']==end and ctx.cpu_history.completed_requests=={
                   r['id']:checks[i]['decode_steps'] for i,r in enumerate(sequence[:end])}, 'Wrong restored prefix')

        def write_prefix(folder,index,row,result):
            name = f'requests/{index:04d}.json'
            trace = result.pop('_stall_trace')
            gap = gap80_analysis.summarize_request(trace)
            # Preserve the original CPU materialization and compression passes.
            # Keep only evidence of their size and coverage from these recovery requests.
            blob = gzip.compress(json.dumps(trace,separators=(',',':'),allow_nan=False).encode(),
                                 compresslevel=1,mtime=0)
            atomic_json(folder/name,dict(**result['_signature'],gen2_during_model=result['_gen2_collections'],
                        accessed_copy_count=len(trace['copies']),compressed_trace_bytes=len(blob),
                        screened_openings=gap['counts'].get('outcome_screened_opening',0)))
            return [name]

        kw['binding'].update(diagnostic_sha256=job['config_sha256'], role='history_prefix', original_scope='repeat80')
        kw.update(save_checkpoint=save, restore_checkpoint=restore, write_result=write_prefix)
        allow_boundary=lambda pos,total: total==80 and type(pos) is int and 0<pos<=70 and (pos%5==0 or pos==69)
        with patch.object(checkpoint,'_boundary',allow_boundary), patch.object(stream,'BLOCK_SIZE',5):
            prefix_dir = directory/'history_prefix'
            prefix = original_stream(prefix_dir,sequence[:TARGET_INDEX],arm=arm,run_one=checked,guard=guard,**kw)
            require(prefix['completed']==TARGET_INDEX and prefix['blocks']==14,'Incomplete recovery prefix')
            folder = prefix_dir/'block-0065-0069/checkpoint'
            sealed = read_json(folder.parent/'commit.json')
            pre_sha = sha_file(folder/'checkpoint.json')
            require(pre_sha==sealed['checkpoint_manifest_sha256'],'Pre-target manifest differs')
            for repeat in range(1,4):
                guard()
                p = out/f'repeat-{repeat}'
                if (p/'complete.json').exists():
                    receipt = read_json(p/'complete.json')
                    require(receipt['binding']==job['binding'] and receipt['repeat']==repeat and
                            receipt['pre_target_manifest_sha256']==pre_sha and
                            all(sha_file(p/k)==v for k,v in receipt['files'].items()), 'Changed committed retest')
                    continue
                phase = 'retest'
                restore(folder,TARGET_INDEX)
                result = checked(sequence[TARGET_INDEX],TARGET_INDEX)
                payload = result.pop('_stall_trace')
                parts = report.summarize_request(payload)
                trace = gzip.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),
                                      compresslevel=1,mtime=0)
                control.budget(len(trace)+(256<<10))
                system._atomic_bytes(p/'timeline.json.gz',trace)
                post = save(out/'checkpoint_after_target',70)
                entry = dict(**result['_signature'], repeat=repeat, history_sha256=sealed['checkpoint']['payload_sha256'],
                             pre_target_manifest_sha256=pre_sha, post_target_original_sha256=post['original_manifest_sha256'],
                             peak_gpu_bytes=result['_paper_gpu_sample']['cumulative_device_peak_bytes'], analysis=parts)
                atomic_json(p/'summary.json',entry)
                atomic_json(p/'complete.json',dict(binding=job['binding'],repeat=repeat,
                            pre_target_manifest_sha256=pre_sha,
                            files={k:sha_file(p/k) for k in ('summary.json','timeline.json.gz')}))
                del result,payload,trace
        return dict(completed=3, history_requests=69, pre_target_manifest_sha256=pre_sha, prefix=prefix)

    with ExitStack() as stack:
        stack.enter_context(patch.object(supervisor,'budget',control.budget))
        stack.enter_context(patch.multiple(system, ROOT=control.ROOT, preflight=lambda _:inputs))
        stack.enter_context(patch.object(model,'build',build))
        stack.enter_context(patch.object(stream,'run',stream_run))
        stack.enter_context(cache.installed('none')); stack.enter_context(single.installed(observed))
        for component in (core,matcher):
            stack.enter_context(component.installed())
        stack.enter_context(old_worker._local_scheduler('none'))
        for component in (batch,resident):
            stack.enter_context(component.installed())
        stack.enter_context(history.installed(Path(h['bank_root']),384,64,40,guard))
        handles['runner'] = resident._runner()
        stack.enter_context(patch.object(live,'run',dispatch))
        artifact = system.run(source,guard)
    guard()
    setup = read_json(artifact['attempt_setup_path'])
    require(artifact['completed']==3 and sha_file(artifact['attempt_setup_path'])==artifact['attempt_setup_sha256']
            and setup['allocation']['gpu_slot_count']==895 and setup['allocation']['resident_layers']==[]
            and setup['allocator_limit_bytes']==22_000_000_000 and setup['cuda_sample_target_bytes']==24_000_000_000,
            'Retest model placement or limits differ')
    atomic_json(out/'stream_response.json',artifact)
    files = dict({'stream_response.json':sha_file(out/'stream_response.json')})
    for n in range(1,4):
        for name in ('summary.json','timeline.json.gz','complete.json'):
            rel=f'repeat-{n}/{name}'
            files[rel]=sha_file(out/rel)
    atomic_json(out/'complete.json',dict(passed=True,stage='stall70',policy='none',arm='local',round=0,
                binding=job['binding'],completed=3,files=files,original_stream_order=order))
    atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],stage=job['hint_stage'],
                resources_closed=True,completed=3,at=now()))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['worker'])
    cli.add_argument('--job',type=Path,required=True)
    worker(cli.parse_args().job)
