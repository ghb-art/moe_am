"""Capture the 40 newly reviewed WildChat requests with native greedy decode.

The parent controller owns platform/GPU admission and container resource caps.
This worker reuses the frozen DeepSeek native forward/observer and creates no
prediction or prefetch work.  Persistent outputs are limited to this study's
own result directory.  Explicit ``--volatile`` permits a private tmpfs output;
such artifacts are not durable and must be consumed before tmpfs is removed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import shutil
import time

from .common import check_lease, digest, now, read_json, sha_file
from .wildchat_oneahead_data import CATEGORIES, isolation, read_rows, require, validate_row
from . import wildchat_oneahead_metadata as setup_metadata
from .wildchat_oneahead_collect import (AXES, RECEIPT_LIMIT, SCHEMA, TEMP_LIMIT,
    _completed_manifest, _forward, _json_once, _source_hashes, checked_request, commit_request,
    compact_native, trace_stem)

ROOT = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1')
EX = Path('/opt/moe/data/execution/deepseek_coarse2500_fifo500_v1')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
MASTER_INPUTS = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/inputs/build.jsonl')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
DEFAULT_OUTPUT = ROOT/'collection'/'new40'
VOLATILE_PARENT = Path('/dev/shm/moe-am-coarse2500-fifo500')
DISK_RESERVE = 20 << 30
GLOBAL_LIMIT = 36 << 30


def capture_setup_info(setup, *, serializer=None):
    """Serialize setup after losslessly canonicalizing integral mapping keys.

    Only dictionary keys change: e.g. physical layer 1 is represented as the
    JSON key "1". Values and original input containers are not modified. The
    existing adapter rejects collisions such as ``1`` and ``"1"``, and the
    original serializer still rejects unsupported values and tensor payloads.
    """
    if serializer is None:
        from .collector import json_native_info as serializer
    return serializer(setup_metadata.canonicalize_setup_keys(setup))


def _sha_bound_file(path, expected):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Required input file is missing or symlinked')
    require(sha_file(path) == expected, 'Published input identity changed: '+str(path))


def reviewed_rows(root=ROOT):
    """Require a reviewed and source-bound 40-request publication, never sample."""
    root = Path(root).resolve()
    inputs = root/'inputs'
    preparation_path = inputs/'preparation.json'
    review_path = inputs/'new40_review.json'
    rows_path = inputs/'new40_reviewed.jsonl'
    for path in (preparation_path, review_path, rows_path):
        require(path.is_file() and not path.is_symlink(), 'Reviewed input publication is incomplete')
    prep, review = read_json(preparation_path), read_json(review_path)
    require(prep.get('semantic_review_complete') is False
            and review.get('finalized') is True and review.get('all_current_inputs_accepted') is True,
            'All 40 additional inputs must pass explicit input-only review')
    require(review.get('preparation_sha256') == sha_file(preparation_path),
            'Review is not bound to this preparation receipt')
    publication = review.get('evaluation', {})
    require(Path(publication.get('path', '')).resolve() == rows_path.resolve()
            and publication.get('sha256') == sha_file(rows_path), 'Reviewed 40 input SHA differs')
    outputs = prep.get('outputs', {})
    for key in ('existing360', 'new40_pending_review', 'new_reserves_pending_review'):
        entry = outputs.get(key, {})
        require(Path(entry.get('path', '')).resolve() == (inputs/Path(entry.get('path', '')).name).resolve(),
                'Preparation input escaped this experiment')
        _sha_bound_file(entry['path'], entry['sha256'])
    allowed = read_rows(outputs['new40_pending_review']['path']) + read_rows(outputs['new_reserves_pending_review']['path'])
    by_id = {row['id']:row for row in allowed}
    require(len(by_id) == len(allowed), 'Prepared candidates have duplicate IDs')
    rows = read_rows(rows_path)
    require(len(rows) == 40 and Counter(row.get('category') for row in rows) == Counter({c:5 for c in CATEGORIES}),
            'Exactly five reviewed fresh requests per category are required')
    require([row['id'] for row in rows] == review.get('selected_ids'), 'Reviewed request order differs')
    reasons = review.get('accepted', {})
    require(isinstance(reasons, dict) and set(reasons) == {row['id'] for row in rows}
            and all(isinstance(text, str) and text.strip() for text in reasons.values()),
            'Every selected request needs an explicit nonempty input-only review reason')
    for row in rows:
        validate_row(row)
        require(row.get('semantic_review_status') == 'accepted_input_only_review', 'Unreviewed input')
        saved = by_id.get(row['id'])
        require(saved is not None, 'Reviewed request is not from the fixed candidates or reserves')
        ignored = {'semantic_review_status', 'split', 'evaluation_rank', 'reserve_rank'}
        require({k:v for k,v in row.items() if k not in ignored} ==
                {k:v for k,v in saved.items() if k not in ignored}, 'Reviewed input content/source changed')
    existing_entries = read_rows(outputs['existing360']['path'])
    require(len(existing_entries) == 360, 'Previously captured input scope changed')
    isolation(rows, [entry['row'] for entry in existing_entries])
    require(prep.get('planned400_vs_build800_isolation', {}).get('passed') is True,
            'Original preparation did not verify coarse-build isolation')
    original_sha = prep.get('source_sha256', {}).get(str(MASTER_INPUTS))
    _sha_bound_file(MASTER_INPUTS, original_sha)
    master = read_rows(MASTER_INPUTS)
    require(len(master) == 1000, 'Original master source scope changed')
    build = [row for row in master if type(row.get('stage_rank')) is int and row['stage_rank'] <= 100]
    require(Counter(row['category'] for row in build) == Counter({c:100 for c in CATEGORIES}),
            'Original 800 coarse-building inputs changed')
    isolation(rows, build)
    return rows, {'path':str(rows_path), 'sha256':sha_file(rows_path),
                  'review_path':str(review_path), 'review_sha256':sha_file(review_path),
                  'preparation_sha256':sha_file(preparation_path)}


def _is_tmpfs(path):
    """Check the mount containing a path via /proc, without external commands."""
    wanted = str(Path(path).resolve())
    best = ('', None)
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left, right = line.split(' - ', 1)
        mount = left.split()[4].replace('\\040', ' ').replace('\\134', '\\')
        fs = right.split()[0]
        if (wanted == mount or wanted.startswith(mount.rstrip('/')+'/')) and len(mount) > len(best[0]):
            best = (mount, fs)
    return best[1] == 'tmpfs'


def output_path(path, *, volatile=False):
    """Keep writes within the dedicated results directory or named private tmpfs."""
    target = Path(path).resolve()
    if volatile:
        parent = VOLATILE_PARENT.resolve()
        require(target == parent or target.is_relative_to(parent), 'Volatile path must use the private tmpfs prefix')
        require(_is_tmpfs(target), 'Volatile output must actually reside on tmpfs')
    else:
        require(target.is_relative_to((ROOT/'collection').resolve()), 'Persistent capture must be in this study only')
    return target


def capture_budget(output, *, volatile, global_limit=GLOBAL_LIMIT, disk_reserve=DISK_RESERVE):
    """Return a per-write capacity callback; temporary bytes count before commit."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(global_limit) is int and 0 < global_limit <= GLOBAL_LIMIT,
            'Global limit cannot exceed the currently authorized 36 GiB')
    require(type(disk_reserve) is int and disk_reserve >= DISK_RESERVE,
            'Disk reserve cannot be below the currently required 20 GiB')
    output = Path(output)
    def budget(additional=0):
        require(type(additional) is int and additional >= 0, 'Nonnegative reservation required')
        if volatile:
            require(_is_tmpfs(output), 'Volatile capture no longer resides on tmpfs')
            require(shutil.disk_usage(output).free >= additional, 'Private tmpfs capacity exhausted')
        else:
            total = tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
            free = shutil.disk_usage('/opt/moe/data').free
            require(total+additional <= global_limit and free-additional >= disk_reserve,
                    'Persistent capture would exceed global or 20 GiB disk reserve')
        return {'volatile':volatile, 'additional_reserved_bytes':additional}
    return budget


def capture(lease, *, output=DEFAULT_OUTPUT, volatile=False,
            global_limit=GLOBAL_LIMIT, disk_reserve=DISK_RESERVE):
    """Actual CUDA worker; call only from the existing guarded GPU controller."""
    require(lease is not None, 'GPU capture requires an admitted business lease')
    check_lease(lease)
    rows, inputs = reviewed_rows()
    output = output_path(output, volatile=volatile)
    output.mkdir(parents=True, exist_ok=True)
    budget = capture_budget(output, volatile=volatile, global_limit=global_limit, disk_reserve=disk_reserve)
    budget(TEMP_LIMIT)
    import torch
    from . import prefetch_p75_cache as capacity
    from . import cache_transfer_probe as probe
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .cpu_background_model import build
    from . import local_prefetch_13g_runtime_v2 as runtime
    from .collector import json_native_info
    require(torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1,
            'Fixed native runtime and one Torch thread required')
    require(torch.cuda.is_available(), 'Real model capture requires CUDA')
    binding = {'schema':SCHEMA, 'scope':'new40-native-decode-v1', 'inputs':inputs,
               'source_sha256':_source_hashes(), 'worker_sha256':sha_file(__file__),
               'setup_key_adapter_sha256':sha_file(setup_metadata.__file__),
               'axes':AXES, 'seed':17, 'max_new_tokens':65, 'max_decode':64,
               'model_path':str(MODEL.resolve()), 'model_repo':'deepseek-ai/DeepSeek-V2-Lite',
               'model_revision':REVISION, 'dtype':'bfloat16', 'capture_mode':'demand',
               'native_top_k':6, 'prediction_or_prefetch':False,
               'gpu_sample_target':24_000_000_000, 'allocator_limit':22_000_000_000,
               'output_kind':'volatile_tmpfs' if volatile else 'persistent',
               'durability':'volatile; consume before tmpfs/container cleanup' if volatile else 'per-request SHA-bound commits'}
    identity = digest(binding)
    complete_path = output/'complete.json'
    if complete_path.exists():
        return _completed_manifest(output,rows,identity,binding)
    ctx = guard = None
    primary_error = None
    started = time.monotonic()
    with capacity.memory_target(), capacity.installed(3) as layout_binding, execution('demand', torch):
        try:
            guard = SampledMemoryGuard(probe.nvml_snapshot, probe.enforce_device_limit, lease,
                interval=.5, stale_after=3., fault_path=EX/'fresh40_capture_memory_fault.json').start()
            job = {'mode':'demand', 'model_path':str(MODEL), 'lease_path':str(lease)}
            ctx, layout, plan, cap, move, legacy_records, legacy_prepared, setup = build(job, guard)
            require(ctx.cpu_history is None and ctx.gpu_history is None and ctx.arena is None
                    and ctx.expert_slot_engine.slot_count == 560,
                    'Native capture unexpectedly allocated prediction state')
            setup.update(legacy50_raw_inputs_loaded_but_unused_for_prediction=True,
                         legacy50_prediction_history_used=False, axes=AXES,
                         layout_binding=layout_binding, capture_identity=identity)
            del legacy_records, legacy_prepared
            setup_path=output/'setup.json'
            if not setup_path.exists():
                budget(1<<20); _json_once(setup_path,capture_setup_info(setup,serializer=json_native_info))
            else:
                require(read_json(setup_path).get('capture_identity') == identity, 'Capture setup differs')
            for kind, selected, maximum in (('smoke', rows[:2], 9), ('evaluation', rows, 65)):
                for row in selected:
                    check_lease(lease); guard(); budget(TEMP_LIMIT)
                    if checked_request(output,row,identity,kind=kind) is not None:
                        continue
                    baseline = None
                    if kind == 'smoke':
                        baseline, _, _ = _forward(ctx,layout,plan,cap,move,guard,row,maximum,
                                                  capture=False,smoke=False,lease=lease)
                    generated,native,details = _forward(ctx,layout,plan,cap,move,guard,row,maximum,
                                                         capture=True,smoke=kind=='smoke',lease=lease)
                    if baseline is not None:
                        require(generated == baseline, 'Capture hooks changed native greedy generated tokens')
                    compact,proof = compact_native(native,lease=lease)
                    eos = ctx.model.generation_config.eos_token_id
                    eos_set = set(eos if isinstance(eos,list) else [eos]) if eos is not None else set()
                    require(not any(token in eos_set for token in generated[:-1]), 'EOS was forwarded')
                    details.update(hook_generation_equal=(generated == baseline) if baseline is not None else None,
                        cpu_BF16_reconstruction=proof, actual_cuda=True,
                        stop_reason='eos' if generated[-1] in eos_set else 'max_new_tokens',
                        source=row.get('source'), max_new_tokens=maximum,
                        artifact_durability=binding['durability'])
                    commit_request(output,row,identity,kind,compact,details,budget=budget,
                                   lease=lease,full_native=native if kind=='smoke' else None)
                    del compact,native
                    print(json.dumps({'phase':'fresh40_request_committed','kind':kind,
                                      'id':row['id'],'n_decode':len(generated)-1}),flush=True)
                if kind == 'smoke':
                    require(all(checked_request(output,row,identity,kind=kind)['n_decode'] > 0 for row in selected),
                            'Both smoke requests must contain a real decode')
            for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream):
                stream.synchronize()
            runtime.close_persistent_slots(ctx);ctx=None
            gc.collect();torch.cuda.empty_cache()
            memory=guard.stop();guard=None
        except BaseException as error:
            primary_error=error
            raise
        finally:
            cleanup_errors=[]
            if ctx is not None:
                try:
                    for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream):
                        stream.synchronize()
                    if ctx.active:ctx.release()
                    runtime.close_persistent_slots(ctx)
                except BaseException as error:
                    cleanup_errors.append(error)
                ctx=None;gc.collect();torch.cuda.empty_cache()
            if guard is not None:
                try:guard.stop()
                except BaseException as error:cleanup_errors.append(error)
            if cleanup_errors:
                if primary_error is not None:
                    for error in cleanup_errors:primary_error.add_note('Capture cleanup failed: '+repr(error))
                else:
                    raise cleanup_errors[0]
    check_lease(lease)
    require(_source_hashes()==binding['source_sha256'] and sha_file(__file__)==binding['worker_sha256']
            and sha_file(setup_metadata.__file__)==binding['setup_key_adapter_sha256']
            and sha_file(inputs['path'])==inputs['sha256'] and sha_file(inputs['review_path'])==inputs['review_sha256'],
            'Frozen source or reviewed inputs changed during capture')
    requests=[]
    for row in rows:
        value=checked_request(output,row,identity,kind='evaluation')
        require(value is not None,'Capture lost a committed request')
        path=output/'evaluation'/'requests'/trace_stem(row)/'complete.json'
        requests.append({'id':row['id'],'category':row['category'],'n_decode':value['n_decode'],
                         'metadata_path':str(path),'metadata_sha256':sha_file(path)})
    result={'passed':True,'schema':SCHEMA,'identity':identity,'binding':binding,'requests':requests,
            'request_count':len(requests),'n_decode_total':sum(x['n_decode'] for x in requests),
            'smoke_request_count':2,'memory':memory,'actual_cuda':True,
            'prediction_or_performance_results':False,'elapsed_seconds':time.monotonic()-started,
            'written_at':now()}
    check_lease(lease);budget(RECEIPT_LIMIT);_json_once(complete_path,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lease',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--volatile',action='store_true')
    parser.add_argument('--global-limit-bytes',type=int,default=GLOBAL_LIMIT)
    parser.add_argument('--disk-reserve-bytes',type=int,default=DISK_RESERVE)
    args=parser.parse_args()
    result=capture(args.lease,output=args.output,volatile=args.volatile,
                   global_limit=args.global_limit_bytes,disk_reserve=args.disk_reserve_bytes)
    print(json.dumps({'passed':result['passed'],'request_count':result['request_count'],
                      'n_decode_total':result['n_decode_total'],
                      'volatile':args.volatile}),flush=True)


if __name__ == '__main__':main()
