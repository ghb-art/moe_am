import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from .ipc_adapter import ValidationIPC, source_token_hash


def sha(data): return hashlib.sha256(data).hexdigest()


def trace(path, tokens):
    data=b''.join(struct.pack('<q',x) for x in tokens)
    header=json.dumps({'input_token_ids':{'dtype':'I64','shape':[len(tokens)],
                                          'data_offsets':[0,len(data)]}}).encode()
    raw=struct.pack('<Q',len(header))+header+data
    path.write_bytes(raw)
    return sha(raw)


class IpcArtifactTest(unittest.TestCase):
    def test_smoke_binds_sealed_rows_source_and_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();phase=root/'validation_v2'/'smoke';(phase/'requests').mkdir(parents=True)
            identity='a'*64;manifest='b'*64;nonce='c'*64
            rows=[];outputs={};completed=[]
            for i,tokens in enumerate(([],[185])):
                rid=f'request-{i}';source=root/f'trace{i}.safetensors';digest=trace(source,tokens)
                row={'id':rid,'category':'cat','trace_path':str(source),'trace_sha256':digest,'n_decode':len(tokens)}
                rows.append(row);a0=sha(str(i).encode())
                compact={'schema':'coarse1000-validation-request-v1','identity':identity,'stream_index':i,
                         'summary':{'request_id':rid,'category':'cat','source_trace_sha256':digest,
                                    'transient_a0_sha256':a0}}
                path=phase/'requests'/(sha(rid.encode())[:24]+'.json.gz')
                raw=gzip.compress(json.dumps(compact).encode(),mtime=0);path.write_bytes(raw)
                outputs[path.relative_to(root).as_posix()]=sha(raw)
                completed.append({'request_id':rid,'source_trace_sha256':digest,'n_decode':len(tokens),
                                  'transient_a0_sha256':a0,'input_token_sha256':source_token_hash(row,lambda:None),
                                  'cpu_request_receipt_sha256':sha(raw)})
            arms=('baseline_coarse_only','candidate_coarse_only','baseline_fifo64','candidate_fifo64')
            events=[{'arm':arm,'request_id':row['id'],'decode_step':step,'target_layer':target,'passed':True,
                     'checks':{k:True for k in ('candidate','source','fallback','state_bits','top6_set')}}
                    for arm in arms for row in rows for step in (0,1) if step<row['n_decode']
                    for target in (1,12,26)]
            oracle={'schema':'coarse1000-validation-scalar-oracle-v1','passed':True,'scope_complete':True,
                    'failed_events':0,'checked_events':len(events),'expected_events':len(events),'events':events}
            raw=json.dumps(oracle).encode();path=phase/'scalar_oracle.json';path.write_bytes(raw)
            outputs[path.relative_to(root).as_posix()]=sha(raw)
            ipc=ValidationIPC.__new__(ValidationIPC);ipc.root=root;ipc.phase=phase;ipc.rows=rows
            ipc.mode='smoke';ipc.identity=identity;ipc.manifest_sha256=manifest;ipc.nonce_sha256=nonce
            ipc.guard=lambda:None
            cpu={'outputs':outputs};gpu={'completed':completed,'validation_manifest_sha256':manifest,
                                         'nonce_sha256':nonce}
            self.assertTrue(ipc.verify_outputs(cpu,gpu,identity,[r['id'] for r in rows]))
            gpu['completed'][1]['input_token_sha256']='0'*64
            with self.assertRaises(RuntimeError):ipc.verify_outputs(cpu,gpu,identity,[r['id'] for r in rows])
            gpu['completed'][1]['input_token_sha256']=source_token_hash(rows[1],lambda:None)
            next((phase/'requests').iterdir()).write_bytes(b'tampered')
            with self.assertRaises(RuntimeError):ipc.verify_outputs(cpu,gpu,identity,[r['id'] for r in rows])

    def test_invalid_header_or_wrong_digest_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'trace.safetensors';digest=trace(path,[1,2])
            row={'trace_path':str(path),'trace_sha256':digest,'n_decode':1}
            with self.assertRaises(RuntimeError):source_token_hash(row,lambda:None)
            row['n_decode']=2;row['trace_sha256']='0'*64
            with self.assertRaises(RuntimeError):source_token_hash(row,lambda:None)


if __name__ == '__main__':unittest.main()
