"""Independent, CPU-only recovery audit for one completed live experiment.

The original guard failure is never overwritten or represented as a pass.
An explicit invocation may independently verify already-produced scientific
outputs and add a compatible measure receipt. No model, CUDA context, GPU
experiment, container start, platform modification, or science rerun occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from .common import check_lease, digest, read_json, sha_file
from . import trajectory_expert_cache_live_bench as bench
from . import trajectory_expert_cache_live_gpu as gpu

ATTEMPT_NAME = 'LOCAL_RECOVERY_DISABLED'
CONTAINER_ID = 'LOCAL_RECOVERY_DISABLED'
ATTEMPT_TAG = 'LOCAL_RECOVERY_DISABLED'
GUARD_ERROR='Container root PID is not in its cgroup'


def require(value, message):
    if not value: raise ValueError(message)


def validate_attempt(launch, complete, terminal, release, ownership, live_inspect):
    """Validate original failed guard and independent current Docker terminal."""
    name=launch.get('name'); state=live_inspect.get('State',{})
    labels=live_inspect.get('Config',{}).get('Labels',{}) or {}
    require(launch.get('gpu') is True and launch.get('attempt_tag')==ATTEMPT_TAG and
            complete.get('container_id')==release.get('container_id')==live_inspect.get('Id')==CONTAINER_ID
            and name==complete.get('container')==release.get('name')
            and release.get('attempt_tag')==ATTEMPT_TAG
            and labels.get('moe-am-c4-aux-attempt')==ATTEMPT_TAG
            and labels.get('moe-am-experiment')=='true', 'Original attempt/container identity differs')
    require(complete.get('passed') is False and complete.get('failure')=='RuntimeError'
            and complete.get('business_revoked') is False and complete.get('exit_code')==0,
            'Original guard failure is not the narrowly recoverable case')
    first=ownership.get('first_exception',{})
    require(ownership.get('scope_failed') is True and ownership.get('restored') is True
            and first.get('type')=='RuntimeError' and first.get('message')==GUARD_ERROR and first.get('where')=='track_owned'
            and ownership.get('exceptions') and all(x.get('type')=='RuntimeError' and x.get('message')==GUARD_ERROR
                for x in ownership['exceptions']), 'Original ownership failure differs')
    for item in (terminal,state):
        require(item.get('Status')=='exited' and item.get('Running') is False
                and item.get('Pid')==0 and item.get('ExitCode')==0
                and item.get('OOMKilled') is False and item.get('Dead') is False
                and not item.get('Error'), 'Worker terminal state was not a normal exit')
    require(state.get('StartedAt')==terminal.get('StartedAt') and
            state.get('FinishedAt')==terminal.get('FinishedAt'), 'Fresh terminal refers to another run')
    proof=release.get('gpu_release',{})
    require(release.get('released') is True and not release.get('errors')
            and proof.get('verified') is True and proof.get('remaining_owned_gpu')==[],
            'Original experiment resource/GPU release was not verified')


def _native_sha(routes, steps):
    h=hashlib.sha256()
    for row in routes[:steps]:
        require(len(row)==26,'Native route lacks physical layers')
        for ids in row:
            require(len(ids)==6 and len(set(ids))==6 and all(type(x) is int and 0<=x<64 for x in ids),
                    'Invalid original native expert IDs')
            h.update(struct.pack('<6q',*ids))
    return h.hexdigest()


def validate_science_record(record, row, *, method, round_index, steps, smoke=False):
    """Cross-check saved original generation, every actual route and copy."""
    require(record.get('request_id')==row['id'] and record.get('document_group')==row['document_group']
            and record.get('category')==row['category'] and record.get('method')==method
            and record.get('round')==round_index and record.get('decode_steps')==steps
            and record.get('synchronized_complete_tokens')==steps, 'Request/method/step binding differs')
    require(record.get('generated_token_ids')==row['generated_token_ids'][:steps+1]
            and (steps!=row['n_decode'] or record.get('stop_reason')==row['stop_reason'])
            and record.get('native_generation_equal') is True and record.get('native_gate_equal') is True
            and record.get('native_expert_sha256')==_native_sha(row['native_expert_ids'],steps),
            'Generation or native Top-6 digest differs from sealed trace')
    if smoke:
        require(record.get('native_shared_bitwise_checked') is True and
                record.get('native_branch_checks')=={'a':steps*26,'ffn':steps*25,'dense0':steps,'z':steps*26},
                'Smoke native BF16 branch/shared audit differs')
    overlap=record.get('shared_overlap',{})
    require(overlap.get('prepared_batches')==steps*26 and overlap.get('prepared_leases')==steps*156
            and overlap.get('shared_computed_once') is True and overlap.get('original_expert_order') is True
            and overlap.get('original_final_addition') is True
            and overlap.get('shared_results_consumed')==overlap.get('shared_moved_before_wait'),
            'Shared/expert runtime coverage differs')
    demand=[x for x in record.get('demand_events',[]) if x.get('phase')=='decode']
    require(len(demand)==steps*26*6, 'Decode native demand event coverage differs')
    by_key={}
    for d in demand:
        key=(d.get('step'),d.get('layer'))
        require(type(key[0]) is int and 0<=key[0]<steps and type(key[1]) is int and 1<=key[1]<=26
                and d.get('state_before_acquire') in ('ready','inflight','missing')
                and d.get('prefetch_origin') is None and type(d.get('acquire_wall_ns')) is int
                and d['acquire_wall_ns']>=0, 'Invalid native demand state')
        by_key.setdefault(key,[]).append(d.get('expert'))
    for t in range(steps):
        for layer in range(1,27):
            require(by_key.get((t,layer))==sorted(row['native_expert_ids'][t][layer-1]),
                    'Actual expert demand order/IDs differ from native Gate')
    transfers=record.get('transfers',[])
    require(all(x.get('kind')=='demand' and x.get('completion_event_count')==2
                and isinstance(x.get('gpu_stream_ms'),(float,int)) and x['gpu_stream_ms']>=0
                for x in transfers) and record.get('cache_stats',{}).get('prefetch_started')==0,
            'Unexpected prefetch or incomplete physical copy evidence')
    decode_transfers=[x for x in transfers if x.get('phase')=='decode']
    def coordinates(item):
        key=(item.get('step'),item.get('layer'),item.get('expert'))
        require(all(type(x) is int for x in key) and 0<=key[0]<steps and 1<=key[1]<=26
                and 0<=key[2]<64, 'Invalid physical-copy coordinates')
        return key
    physical=Counter(coordinates(x) for x in decode_transfers)
    missed=Counter(coordinates(x) for x in demand if x['state_before_acquire']=='missing')
    require(physical==missed and all(count==1 for count in physical.values()),
            'Physical decode copies and pre-acquire misses differ by Token/layer/expert')
    decode_copies=len(decode_transfers)
    return {'native_demands':len(demand),'physical_decode_copies':decode_copies,
            'generation_and_native_gate_reconciled':True}


def validate_trial(path, identity, row, method, round_index, steps, *, smoke=False):
    receipt=path.with_suffix(path.suffix+'.complete.json')
    require(path.is_file() and receipt.is_file() and not path.is_symlink() and not receipt.is_symlink(),
            'Missing or unsafe trial/receipt')
    r=read_json(receipt)
    require(r.get('passed') is True and r.get('identity')==identity and r.get('sha256')==sha_file(path)
            and r.get('request_id')==row['id'] and r.get('method')==method
            and r.get('round')==round_index and r.get('decode_steps')==steps, 'Trial receipt mismatch')
    with gzip.open(path,'rt',encoding='utf-8') as f: value=json.load(f)
    return validate_science_record(value,row,method=method,round_index=round_index,steps=steps,smoke=smoke)


def validate_resources(memory, setup, applied, kernel):
    samples=memory.get('samples')
    require(isinstance(samples,list) and samples and all(type(x.get('used_bytes')) is int
            and 0<=x['used_bytes']<=13_000_000_000 for x in samples)
            and memory.get('sampled_peak')==max(x['used_bytes'] for x in samples),
            'Sampled GPU usage or maximum exceeds admitted target')
    require(setup.get('sampled_target_not_hard_limit') is True and setup.get('torch_threads')==1
            and setup.get('allocation',{}).get('gpu_slot_count')==256
            and setup.get('allocation',{}).get('gpu_slot_payload_bytes')==4_429_185_024
            and setup.get('pinned_expert_bytes')==28_789_702_656
            and setup.get('model_proof',{}).get('revision')=='604d5664dddd88a0433dbae533b7fe9472482de0'
            and setup.get('precision',{}).get('precision',{}).get('torch')=='2.11.0+cu130'
            and setup.get('common_completion_sync_per_decode') is True,
            'Actual model/cache allocation differs')
    require(applied.get('NanoCpus')==4_000_000_000 and applied.get('Memory')==64<<30
            and applied.get('MemorySwap')==64<<30 and applied.get('NetworkMode')=='none'
            and kernel.get('cpu.max')=='400000 100000' and kernel.get('memory.max')==str(64<<30),
            'Observed CPU/memory limits differ')
    require('rbps=134217728 wbps=33554432' in kernel.get('io.max',''), 'Observed I/O limits differ')


def _inspect_exact(container_id):
    result=subprocess.run(['docker','inspect',container_id],check=True,text=True,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    value=json.loads(result.stdout)
    require(isinstance(value,list) and len(value)==1,'Docker did not inspect the exact container')
    return value[0]


def _no_owned_gpu(release):
    """Read-only NVML query; no CUDA context or model operation is created."""
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                          check=True,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    pids=set()
    for line in result.stdout.splitlines():
        token=line.strip()
        if token:
            require(token.isdecimal(), 'Unparseable GPU process identity')
            pids.add(int(token))
    # PID reuse is treated conservatively as unresolved, never claimed released.
    old={x['pid'] for x in release.get('known_container_processes',[]) if type(x.get('pid')) is int}
    require(old and not old.intersection(pids),'A previously owned PID is visible on GPU')
    return {'query':'read-only nvidia-smi compute PIDs; no CUDA context',
            'owned_original_pids':sorted(old),'owned_pid_matches':[]}


def _publish_once(path,value):
    """Create immutable JSON evidence; existing different evidence is an error."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(read_json(path)==value,'Existing recovery artifact differs')
        return
    body=(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    fd,tmp=tempfile.mkstemp(prefix='.recovery-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(body);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:
        os.unlink(tmp)


def recover(lease_path):
    """Perform read-only evidence checks, then create only recovery receipts."""
    from .trajectory_cache_live_inputs import load
    require(isinstance(lease_path,str) and lease_path,'A live CPU resource lease is required')
    check_lease(lease_path); plan=bench.verify_plan();bench.budget(2<<20)
    root,ex=bench.ROOT,bench.EX;attempt=ex/'guard/attempts'/ATTEMPT_NAME
    require(attempt.is_dir() and not attempt.is_symlink(),'Missing original attempt')
    names=('launch.json','complete.json','terminal.json','release.json','applied_limits.json','kernel_limits.json','kernel_approved.json')
    docs={name:read_json(attempt/name) for name in names}
    ownership=read_json(ex/'measure_ownership.json')
    require(docs['kernel_approved.json'].get('token')=='20261116T081518_803f5eb9'
            and docs['launch.json'].get('name')=='moe-am-20261116T081518_803f5eb9',
            'Original kernel approval or attempt token differs')
    fresh=_inspect_exact(CONTAINER_ID)
    validate_attempt(docs['launch.json'],docs['complete.json'],docs['terminal.json'],
                     docs['release.json'],ownership,fresh)
    gpu_release=_no_owned_gpu(docs['release.json'])
    validate_resources(read_json(root/'memory.json'),read_json(root/'setup.json'),
                       docs['applied_limits.json'],docs['kernel_limits.json'])
    phase=read_json(root/'phases/measure.json')
    require(phase=={'passed':True,'trials':60,'methods':list(gpu.ARMS)}, 'Unexpected scientific worker output')
    prep=read_json(root/'prepare.json');prep_receipt=read_json(ex/'receipts/prepare.json')
    require(prep.get('identity')==prep_receipt.get('identity')==plan['identity']
            and prep.get('passed') is True and prep_receipt.get('passed') is True
            and prep_receipt.get('output_sha256')==sha_file(root/'phases/prepare.json'),
            'Prepare phase identity or receipt changed')
    rows,binding=load(guard=lambda:check_lease(lease_path));require(binding==prep['input_binding'] and
        {r['id']:digest(r) for r in rows}==prep['request_digests'], 'Sealed request binding changed')
    byid={r['id']:r for r in rows}; checked=[]
    expected_paths=set()
    def check(folder,row,arm,rnd,steps,smoke=False):
        check_lease(lease_path)
        name=(f'{rnd}_{row["id"].split(":")[-1]}_{arm}.json.gz' if rnd is not None
              else (f'{row["id"].split(":")[-1]}_{arm}.json.gz' if smoke else f'{arm}.json.gz'))
        path=root/folder/name;expected_paths.add(path)
        summary=validate_trial(path,plan['identity'],row,arm,rnd,steps,smoke=smoke)
        checked.append({'path':str(path.relative_to(root)),'sha256':sha_file(path),**summary})
    for row in rows[:2]:
        for arm in gpu.ARMS:check('smoke',row,arm,None,8,smoke=True)
    for arm in gpu.ARMS:check('warmup',rows[0],arm,None,8)
    for rnd,rid,arm in gpu.schedule(rows):check('trials',byid[rid],arm,rnd,byid[rid]['n_decode'])
    actual={p for folder in ('smoke','warmup','trials') for p in (root/folder).glob('*.json.gz')}
    require(actual==expected_paths and len(checked)==72,'Missing or extra scientific trial files')
    receipts={p for folder in ('smoke','warmup','trials') for p in
              (root/folder).glob('*.json.gz.complete.json')}
    require(receipts=={p.with_suffix(p.suffix+'.complete.json') for p in expected_paths}
            and not any(p for folder in ('smoke','warmup','trials') for p in (root/folder).glob('*.partial')),
            'Missing, duplicate or extra scientific trial receipts')
    require(read_json(root/'progress.json').get('completed')==60, 'Formal progress did not reach60')
    evidence=dict(schema='trajectory-live-independent-recovery-v1',identity=plan['identity'],
        original_attempt=str(attempt),original_guard_passed=False,original_guard_error=GUARD_ERROR,
        original_business_revoked=False,original_attempt_files={name:sha_file(attempt/name) for name in names},
        original_ownership_sha256=sha_file(ex/'measure_ownership.json'),
        original_worker_log_sha256=sha_file(attempt/'worker.log'),
        original_measure_output_sha256=sha_file(root/'phases/measure.json'),
        scientific_worker_exit0=True, scientific_worker_output_passed=True,
        original_release_verified=True,fresh_docker_terminal=fresh['State'],fresh_gpu_check=gpu_release,
        limitations=['Original guard failed; the precise cgroup failure cause is not established.',
                     'GPU memory limit is sampled, not an instantaneous hard cap.',
                     'This audit does not re-run a model, create a CUDA context, or modify platform services.'],
        smoke_count=8,warmup_count=4,formal_count=60,checked=checked)
    check_lease(lease_path); bench.budget(2<<20)
    evidence_path=ex/'recovery/measure_cpu_audit.json';_publish_once(evidence_path,evidence)
    receipt=dict(passed=True,identity=plan['identity'],attempt=str(attempt),
        output_sha256=sha_file(root/'phases/measure.json'),recovered=True,
        original_guard_passed=False,original_guard_error=GUARD_ERROR,
        independent_evidence_sha256=sha_file(evidence_path))
    check_lease(lease_path); _publish_once(ex/'receipts/measure.json',receipt)
    return {'scientific_output_verified':True,'original_guard_passed':False,
            'guard_error':GUARD_ERROR,'recovery_evidence':str(evidence_path),
            'compatible_receipt':str(ex/'receipts/measure.json')}


def main():
    raise RuntimeError("Recovery of an unpublished container is disabled.")
    p=argparse.ArgumentParser();p.add_argument('command',choices=('recover',))
    p.add_argument('--lease-path',required=True);args=p.parse_args()
    print(json.dumps(recover(args.lease_path),ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
