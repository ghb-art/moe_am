"""Read-only single-request join regression, not a scientific-stage receipt.

Run only with CPU and bytecode disabled. This verifies one sealed legacy
sidecar's source/receipt identity and compares the 26-layer joined FP32 bits
against the frozen join. It does not validate model execution, all 711
requests, continuation inputs, or later selection.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from moe_am.common import digest
from moe_am.coarse1000_layer1_select_worker import prepare_join
from coarse1000_resume_v2.mixed_join import prepare_join_mixed

BUILD=Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/collection/build/trace_manifest_0800.json')
ROOT=Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
RID='wildchat:sample-0001'
REV='604d5664dddd88a0433dbae533b7fe9472482de0'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024), b''): h.update(part)
    return h.hexdigest()


def tensors(path, names):
    with safe_open(str(path), framework='np') as f:
        return {k:np.array(f.get_tensor(k),copy=True) for k in names}


def main():
    config=json.loads((ROOT/'run_config.json').read_text())
    if config['input_manifest_sha256'].get(str(BUILD)) != sha(BUILD):
        raise ValueError('Frozen manifest SHA mismatch')
    manifest=json.loads(BUILD.read_text())
    row=next(r for r in manifest['traces'] if r['id']==RID)
    source=Path(row['trace_path'])
    if sha(source)!=row['trace_sha256']:
        raise ValueError('Source trace SHA mismatch')
    stem=hashlib.sha256(RID.encode()).hexdigest()[:24]
    directory=ROOT/'supplement'/'build_keys'
    receipt=json.loads((directory/(stem+'.json')).read_text())
    sidecar_path=directory/(stem+'.safetensors')
    expected=digest({'model_revision':REV,'run_identity':config['identity'],'phase':'build_keys'})
    if (receipt.get('passed') is not True or receipt.get('request_id')!=RID
            or receipt.get('identity')!=expected or receipt.get('sha256')!=sha(sidecar_path)
            or receipt.get('path')!=str(sidecar_path)):
        raise ValueError('Legacy sidecar receipt differs')
    side=tensors(sidecar_path,['decode_steps','input_token_ids','keys_a1','flags_1',
                               'embedding_new_ids','embedding_new_keys','embedding_sha256'])
    trace=tensors(source,['decode_steps','input_token_ids','keys_a','keys_m'])
    if not np.array_equal(side['decode_steps'],trace['decode_steps']) or not np.array_equal(side['input_token_ids'],trace['input_token_ids']):
        raise ValueError('Real token coordinates differ')
    order=np.argsort(side['embedding_new_ids'])
    dictionary={'token_ids':side['embedding_new_ids'][order],
                'keys_e1':side['embedding_new_keys'][order],
                'embedding_sha256':side['embedding_sha256'][order]}
    # This first source request introduced every token it consumes, which the
    # original commit recorded. Otherwise a full verified catalog is needed.
    positions=np.searchsorted(dictionary['token_ids'],side['input_token_ids'])
    if (positions>=len(dictionary['token_ids'])).any() or not np.array_equal(dictionary['token_ids'][positions],side['input_token_ids']):
        raise ValueError('This request is not self-contained in its first-occurrence fragment')
    steps=np.arange(1,row['n_decode'],dtype=np.int64)
    source_rows=[dict(request_id=RID, decode_step=int(step),
                      **{k:row[k] for k in ('category','document_group','trace_path','trace_sha256')}) for step in steps]
    keys={'a':trace['keys_a'][steps].transpose(1,0,2).copy(),
          'm':trace['keys_m'][steps].transpose(1,0,2).copy()}
    loaded_source={k:trace[k] for k in ('decode_steps','input_token_ids')}
    old,old_valid,_=prepare_join(keys,source_rows,[row],load_sidecar=lambda _:side,
                               load_source_coordinates=lambda _:loaded_source,dictionary=dictionary)
    new,new_valid,info=prepare_join_mixed(keys,source_rows,[row],
        load_legacy=lambda _:side,load_resumed=lambda _:(_ for _ in ()).throw(AssertionError('suffix')),
        load_source_coordinates=lambda _:loaded_source,legacy_dictionary=dictionary,
        prefix_count=1,expected_failure_id=None)
    for key in ('a','m'):
        if not np.array_equal(old[key].view(np.uint32),new[key].view(np.uint32)):
            raise ValueError('Frozen and mixed key bits differ: '+key)
    if not np.array_equal(old_valid,new_valid):
        raise ValueError('Frozen and mixed validity differs')
    print(json.dumps({'passed':True,'request_id':RID,'compared_candidate_positions':len(steps),
                      'layers':26,'old_new_keys_bitwise_equal':True,'masks_equal':True,
                      'source_sha256':row['trace_sha256'],'sidecar_sha256':receipt['sha256'],
                      'not_model_replay':True,'not_continuation_validation':True,
                      'audit':info},sort_keys=True))

if __name__=='__main__':
    main()
