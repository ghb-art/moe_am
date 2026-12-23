"""Unintegrated real-backend adapter for resume.py; no launcher or writes on import.

Only call from a separately audited, platform-guarded GPU owner with a real
loaded model/gate and a fresh job whose stage is supplement. This adapter does
not create that owner, perform release verification, seal the full stage or
alter any original sidecar. A 711-prefix resume and target1 join consumer must
both be validated before it is used for scientific output.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _require(condition, text):
    if not condition:
        raise ValueError(text)


def _file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def adapters(job, model, gate, *, core_path, adapter_path, owner_guard=None, source_binding=None):
    """Build real callbacks after verifying the old frozen run and prerequisites.

    Returns (rows, binding, callbacks). The caller, *not this helper*, is
    responsible for actual Docker/lease/limits admission and release proof.
    Imports are delayed so this draft's host contracts require neither Torch
    nor CUDA. Every original read is SHA checked by the frozen worker.
    """
    import torch
    from safetensors.torch import load_file, save_file
    from moe_am import coarse1000_layer1_worker as old
    from moe_am import coarse1000_layer1_supplement as supplement
    from moe_am import coarse_1000_layer1 as controller
    from moe_am.adapters import input_device
    from moe_am.common import check_lease, digest, read_json, sha_file

    _require(job.get('stage') == 'supplement', 'Only supplement continuation is allowed')
    old.validate_job(job)
    config = controller.verify_config()
    for name in ('contracts', 'smoke'):
        _require(controller.completed(name, config), 'Missing original accepted prerequisite: ' + name)
    _require(not (old.ROOT/'phases/supplement/complete.json').exists(),
             'Old supplement already sealed; continuation cannot replace it')
    build, _ = old.manifests()
    rows = build['traces']
    original_manifest_sha = sha_file(old.BUILD)
    _require(config['input_manifest_sha256'].get(str(old.BUILD)) == original_manifest_sha,
             'Original build manifest differs')
    # The owner must freeze these exact bytes and use this immutable identity
    # in the guarded job before this draft can be approved for real execution.
    core_path, adapter_path = Path(core_path), Path(adapter_path)
    _require(core_path.is_file() and not core_path.is_symlink() and
             adapter_path.is_file() and not adapter_path.is_symlink(), 'Draft source identity missing')
    binding = {'schema':'coarse1000-layer1-continuation-v2', 'legacy_identity':config['identity'],
               'legacy_config_sha256':sha_file(old.ROOT/'run_config.json'),
               'build_manifest_sha256':original_manifest_sha, 'model_revision':old.REVISION,
               'core_sha256':_file_sha(core_path), 'adapter_sha256':_file_sha(adapter_path),
               'prefix_count':711, 'remaining_count':89, 'input_key_storage':'per-decode-fp32'}
    if source_binding is not None:
        _require(isinstance(source_binding, dict) and source_binding, 'Continuation source binding missing')
        binding['source_binding'] = dict(source_binding)
    binding['identity'] = digest(binding)
    directory = old.ROOT/'supplement/build_keys_v2'
    original = old.ROOT/'supplement/build_keys'
    old_binding = old.identity(job, 'build_keys')
    lease = job['lease_path']

    def guard():
        check_lease(lease)
        if owner_guard is not None:
            owner_guard()

    def raw(tensor):
        _require(tensor.device.type == 'cpu', 'Expected CPU tensor')
        return tensor.contiguous().view(torch.uint8).numpy().tobytes()

    def checkpoint_embedding(token):
        guard()
        with torch.inference_mode():
            ids = torch.tensor([token], dtype=torch.long, device=input_device(model))
            value = model.get_input_embeddings()(ids).detach().to('cpu').contiguous()
        _require(value.dtype == torch.bfloat16 and tuple(value.shape) == (1, 2048),
                 'Native checkpoint embedding geometry differs')
        return raw(value)

    def load_legacy(row):
        guard()
        found = old._existing_receipt(original, row, old_binding, guard)
        _require(found is not None, 'Missing original sealed request')
        path, _ = found
        payload = load_file(str(path), device='cpu')
        steps, token_ids = old._source_coordinates(row, guard)
        _require(torch.equal(payload['decode_steps'], steps) and
                 torch.equal(payload['input_token_ids'], token_ids), 'Legacy source coordinates differ')
        new_ids, new_keys, hashes = (payload[k] for k in
                                      ('embedding_new_ids','embedding_new_keys','embedding_sha256'))
        n = int(new_ids.numel())
        _require(new_ids.dtype == torch.int64 and tuple(new_ids.shape) == (n,) and
                 new_keys.dtype == torch.float32 and tuple(new_keys.shape) == (n,64) and
                 hashes.dtype == torch.uint8 and tuple(hashes.shape) == (n,32),
                 'Legacy incremental dictionary geometry differs')
        return {'decode_steps':steps.tolist(), 'input_token_ids':token_ids.tolist(),
                'embedding_first_occurrences':[(int(t),raw(hashes[i]),raw(new_keys[i]))
                                               for i,t in enumerate(new_ids.tolist())]}

    def replay(row):
        guard()
        trace, metadata = old.source_request(row, 'build', guard)
        out = supplement.replay_request(model, trace, metadata, gate,
                                        source_schema='wildchat_build', lease=lease)
        count = row['n_decode']
        expected = {'embedding':(torch.bfloat16,(count,2048)),
                    'keys_a1':(torch.float32,(count,64)), 'keys_e1':(torch.float32,(count,64)),
                    'flags_1':(torch.uint8,(count,))}
        for name, (dtype, shape) in expected.items():
            _require(out[name].device.type == 'cpu' and out[name].dtype == dtype and
                     tuple(out[name].shape) == shape, 'Native replay shape or dtype differs: ' + name)
        return {'decode_steps':out['decode_steps'].tolist(), 'input_token_ids':out['input_token_ids'].tolist(),
                'embeddings':[raw(x) for x in out['embedding']], 'keys_a1':[raw(x) for x in out['keys_a1']],
                'keys_e1':[raw(x) for x in out['keys_e1']], 'flags_1':out['flags_1'].tolist()}

    def receipt_binding(row):
        return {**binding, 'request_id':row['id'], 'source_trace_sha256':row['trace_sha256']}

    def load_committed(row, expected_binding):
        _require(expected_binding == binding, 'Continuation binding differs')
        found = old._existing_receipt(directory, row, receipt_binding(row), guard)
        if found is None:
            return None
        path, receipt_path = found
        values = load_file(str(path), device='cpu')
        steps, ids = old._source_coordinates(row, guard)
        n = row['n_decode']
        _require(set(values) == {'decode_steps','input_token_ids','keys_a1','keys_e1','flags_1','diagnostics_json'}
                 and torch.equal(values['decode_steps'],steps) and torch.equal(values['input_token_ids'],ids)
                 and values['keys_a1'].dtype == torch.float32 and tuple(values['keys_a1'].shape) == (n,64)
                 and values['keys_e1'].dtype == torch.float32 and tuple(values['keys_e1'].shape) == (n,64)
                 and values['flags_1'].dtype == torch.uint8 and tuple(values['flags_1'].shape) == (n,)
                 and values['diagnostics_json'].dtype == torch.uint8, 'Committed continuation geometry differs')
        return {'verified':True, 'id':row['id'], 'source_sha256':row['trace_sha256'],
                'binding':binding, 'receipt_sha256':sha_file(receipt_path)}

    def publish(row, expected_binding, payload, diagnostics):
        _require(expected_binding == binding, 'Continuation binding differs')
        n = row['n_decode']
        def keys(raw_items):
            if not raw_items:
                return torch.empty((0,64),dtype=torch.float32)
            return torch.frombuffer(bytearray(b''.join(raw_items)),dtype=torch.float32).clone().reshape(n,64)
        doc = json.dumps(diagnostics, sort_keys=True, separators=(',',':'),allow_nan=False).encode()
        arrays = {'decode_steps':torch.tensor(payload['decode_steps'],dtype=torch.int64),
                  'input_token_ids':torch.tensor(payload['input_token_ids'],dtype=torch.int64),
                  'keys_a1':keys(payload['keys_a1']), 'keys_e1':keys(payload['keys_e1']),
                  'flags_1':torch.tensor(payload['flags_1'],dtype=torch.uint8),
                  'diagnostics_json':torch.tensor(list(doc),dtype=torch.uint8)}
        sealed = supplement.commit_request(directory, row['id'], receipt_binding(row), arrays,
                                           lease=lease, budget=controller.budget, save_tensor=save_file)
        _require(old._verify_tensor_file(Path(sealed['path']), arrays, guard=guard) == sealed['sha256'],
                 'Continuation payload readback bits differ')
        # Independent readback, including original consumed Token coordinates.
        result = load_committed(row, binding)
        _require(result is not None, 'No sealed continuation readback')
        return result

    return rows, binding, {'verify_old_identity':lambda value: value == binding and
                              controller.verify_config() == config and sha_file(old.BUILD) == original_manifest_sha,
                           'load_legacy_verified':load_legacy, 'checkpoint_embedding':checkpoint_embedding,
                           'replay':replay, 'load_committed':load_committed, 'publish_exclusive':publish,
                           'guard':guard, 'budget':controller.budget, 'bind':binding}
