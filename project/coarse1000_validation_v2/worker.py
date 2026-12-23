"""CPU consumer / GPU producer entry for the guarded mixed-bank validation.

Neither worker publishes a final validation result.  Their compact peer proofs
must be checked only after the host independently verifies both owners' exits
and resource release.  No raw validation a0 tensors are persisted here.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import socket

from moe_am.common import check_lease, read_json, sha_file
from . import identity as ident


def require(value, message):
    if not value: raise RuntimeError(message)


def verify_runtime(role):
    """Independently read this container's cgroup; host checks remain mandatory."""
    from moe_am import guard
    from moe_am.coarse1000_layer1_authorization import _kernel
    require(role in ('cpu','gpu') and os.nice(0)>=15, 'Invalid role or CPU priority')
    if role=='cpu':require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU role must hide CUDA')
    text=Path('/proc/self/cgroup').read_text().strip()
    require('::' in text, 'Cgroup v2 unavailable')
    relative=text.split('::',1)[1].lstrip('/')
    base=Path('/sys/fs/cgroup')/relative
    values={name:(base/name).read_text().strip() for name in ('cpu.max','memory.max','io.max')}
    _kernel(values,guard.DEVICES,gpu=role=='gpu')


def ready_publisher(directory,identity,nonce_sha,guard):
    from moe_am.coarse1000_layer1_eval_worker import _canonical
    def publish(endpoint):
        guard()
        require(endpoint==directory/'channel.sock' and not endpoint.is_symlink(), 'Ready socket differs')
        path=directory/'cpu_ready.json'
        data={'ready':True,'identity_bound':True,'private_socket_verified':True,
              'identity':identity,'nonce_sha256':nonce_sha,'socket':str(endpoint),'pid':os.getpid()}
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as out:
            out.write(_canonical(data));out.flush()
        guard()
    return publish


def verify_acknowledgments(rows,completed,*,identity,request_dir,guard):
    """Verify each CPU-sealed request matches the GPU frame before peer proof."""
    require(len(rows) in (2,80) and len(rows)==len(completed), 'Unexpected request/ACK count')
    output=[]
    for index,(row,ack) in enumerate(zip(rows,completed,strict=True)):
        guard();rid=row['id']
        require(ack.get('request_id')==rid and ack.get('source_trace_sha256')==row['trace_sha256']
                and ack.get('n_decode')==row['n_decode'] and
                all(isinstance(ack.get(k),str) and re.fullmatch('[0-9a-f]{64}',ack[k])
                    for k in ('source_trace_sha256','transient_a0_sha256','input_token_sha256')),
                'GPU ACK source or digest differs')
        path=Path(request_dir)/(hashlib.sha256(rid.encode()).hexdigest()[:24]+'.json.gz')
        require(not path.is_symlink() and path.is_file(), 'CPU sealed request absent')
        with gzip.open(path,'rb') as stream:raw=stream.read((2<<20)+1)
        require(len(raw)<=2<<20, 'Oversized CPU request proof')
        data=json.loads(raw);summary=data.get('summary',{})
        require(data.get('schema')=='coarse1000-validation-request-v1' and
                data.get('identity')==identity and data.get('stream_index')==index and
                summary.get('request_id')==rid and summary.get('source_trace_sha256')==row['trace_sha256'] and
                summary.get('transient_a0_sha256')==ack['transient_a0_sha256'],
                'CPU sealed request differs from GPU frame')
        output.append({**ack,'cpu_request_receipt_sha256':sha_file(path)})
    require(len({x['request_id'] for x in output})==len(rows), 'Duplicate request ACK')
    return output


def verify_smoke_a0(rows,acks,guard):
    """Bitwise-check transient a0 against the two already sealed real smokes."""
    import torch
    from safetensors.torch import load_file
    from moe_am import coarse_1000_layer1 as study
    marker=read_json(study.ROOT/'phases/smoke/complete.json')
    for row,ack in zip(rows,acks,strict=True):
        guard();name=hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.safetensors'
        path=study.ROOT/'supplement/smoke_a0_audit'/name
        relative=str(path.relative_to(study.ROOT))
        require(not path.is_symlink() and path.is_file() and marker['outputs'].get(relative)==sha_file(path),
                'Original smoke a0 audit changed')
        tensor=load_file(str(path),device='cpu')['attention_a0']
        require(tensor.dtype==torch.bfloat16 and tuple(tensor.shape)==(row['n_decode'],2048),
                'Original smoke a0 geometry differs')
        actual=hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        require(actual==ack['transient_a0_sha256'], 'Replayed smoke a0 differs bitwise')


def run_cpu(job,config,ipc):
    from moe_am import coarse_1000_layer1 as study
    from moe_am.coarse1000_layer1_eval_worker import _nonce,_canonical,_publish_once
    from . import cpu_peer
    guard=lambda:check_lease(job['lease_path'])
    guard();study.budget(2<<20)
    secret,nonce_sha=_nonce(ipc)
    phase=Path(job['phase_directory']);out=phase/'cpu_complete.json'
    require(not out.exists() and not out.is_symlink(), 'Existing peer proof requires recovery')
    proof=cpu_peer.serve(identity=config['identity'],secret=secret,ipc_directory=ipc,
        phase_directory=phase,mode=config['mode'],smoke_ids=config['smoke_ids'],
        guard=guard,budget=study.budget,
        announce_ready=ready_publisher(ipc,config['identity'],nonce_sha,guard))
    ids=proof['ordered_ids'];expected=2 if config['mode']=='smoke' else 80
    require(proof['passed'] is True and len(ids)==proof['request_count']==proof['ack_count']==expected
            and len(set(ids))==expected and proof['pending']==0, 'CPU peer is incomplete')
    proof.update(stage='validation_evaluate_cpu',requests=expected,unique_acked=len(set(ids)),
                 nonce_sha256=nonce_sha,validation_manifest_sha256=config['validation_manifest_sha256'])
    guard();ident.verify_config(config)
    _publish_once(out,_canonical(proof),guard=guard,budget=study.budget)
    return proof


def run_gpu(job,config,ipc):
    import torch
    from moe_am import coarse_1000_layer1 as study,coarse1000_layer1_worker as old
    from moe_am.coarse1000_layer1_eval_worker import _nonce,_canonical,_publish_once
    from moe_am.coarse1000_layer1_producer import _checked_ready
    from moe_am.history_capture_v2 import decoder_spec,load_native,runtime_precision,validate_architecture
    from moe_am.local_single_cpu_core import CpuGateBank
    from moe_am.gamma_async_cpu_index import CpuGammaGate
    from moe_am.wildchat_collect import _memory_guard,_parameter_device_bytes
    from .producer import ordered_rows,run_rows
    guard=lambda:check_lease(job['lease_path'])
    guard();study.budget(2<<20)
    secret,nonce_sha=_nonce(ipc);endpoint=_checked_ready(ipc,identity=config['identity'],nonce_sha=nonce_sha)
    phase=Path(job['phase_directory']);out=phase/'gpu_complete.json'
    require(not out.exists() and not out.is_symlink(), 'Existing peer proof requires recovery')
    _,validation=old.manifests();rows=ordered_rows(validation,mode=config['mode'],smoke_ids=config['smoke_ids'])
    require(len(rows)==(2 if config['mode']=='smoke' else 80), 'Unexpected validation source count')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True;torch.set_float32_matmul_precision('highest')
    expected=read_json(old.SOURCE/'collection/build/identity.json')
    require(runtime_precision()==expected['binding']['precision'], 'Original precision differs')
    native={'model_key':'deepseek','model_path':str(study.MODEL),'revision':old.REVISION,
            'lease_path':job['lease_path'],'gpu_memory_gib':34,'cpu_memory_gib':48}
    memory=_memory_guard(job['lease_path'],study.ROOT);model=tokenizer=modules=gate=None
    try:
        torch.cuda.reset_peak_memory_stats();model,tokenizer,loading,official=load_native(native)
        memory();spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
        require(spec['source_sha256']==expected['binding']['model_source_sha256'], 'Native model code differs')
        gate=CpuGammaGate(CpuGateBank.from_checkpoint(study.MODEL,layers=(1,2)))
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as peer:
            peer.settimeout(1.0);guard();peer.connect(str(endpoint))
            completed=run_rows(rows,model=model,gate=gate,sock=peer,secret=secret,
                identity=config['identity'],lease=job['lease_path'],guard=guard,memory=memory)
        torch.cuda.synchronize();memory();guard()
        acknowledged=verify_acknowledgments(rows,completed,identity=config['identity'],
            request_dir=phase/'requests',guard=guard)
        if config['mode']=='smoke':verify_smoke_a0(rows,acknowledged,guard)
        ident.verify_config(config)
        proof={'passed':True,'stage':'validation_evaluate_gpu','identity':config['identity'],
               'mode':config['mode'],'requests':len(rows),'ordered_ids':[r['id'] for r in rows],
               'request_count':len(rows),'completed':acknowledged,
               'ack_count':len(acknowledged),'unique_acked':len({r['request_id'] for r in acknowledged}),
               'pending':0,'ack_after_seal':True,'acknowledged':acknowledged,
               'validation_manifest_sha256':config['validation_manifest_sha256'],'nonce_sha256':nonce_sha,
               'raw_validation_a0_persisted':False,'raw_a0_persisted':False,
               'gpu_context_release_verified':False,'owner_release_verified':False,
               'smoke_a0_bitwise_verified':config['mode']=='smoke',
               'smoke_prediction_oracle_verified':False,
               'native_source_sha256':spec['source_sha256'],'precision':runtime_precision(),
               'official_proof':official,'parameter_device_bytes':_parameter_device_bytes(model),
               'caveat':'Peer proof only; the host must verify owner exit and release'}
        guard();_publish_once(out,_canonical(proof),guard=guard,budget=study.budget)
        return proof
    finally:
        if torch.cuda.is_initialized():torch.cuda.synchronize()
        modules=gate=tokenizer=model=None;gc.collect();memory.stop()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',required=True);parser.add_argument('--config',required=True)
    parser.add_argument('--role',choices=('cpu','gpu'),required=True)
    parser.add_argument('--ipc-dir',default='/run/moe-am-ipc')
    parser.add_argument('--host-approval');parser.add_argument('--approval-token');parser.add_argument('--attempt-tag')
    args=parser.parse_args();job=read_json(args.job);config=read_json(args.config)
    ident.validate_job(job,config);verify_runtime(args.role)
    from moe_am.coarse1000_layer1_eval_worker import _private_ipc_directory
    ipc=_private_ipc_directory(args.ipc_dir)
    if args.role=='gpu':
        from moe_am import coarse_1000_layer1 as study
        from moe_am.coarse1000_layer1_producer import verify_host_approval
        require(all((args.host_approval,args.approval_token,args.attempt_tag)), 'GPU host approval missing')
        verify_host_approval(job,args.job,args.host_approval,args.approval_token,args.attempt_tag,
                             execution_root=study.EX)
        run_gpu(job,config,ipc)
    else:run_cpu(job,config,ipc)


if __name__=='__main__':main()
