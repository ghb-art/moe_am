"""Atomic compact per-request reference outputs for one frozen stream."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .paper_wildchat_events import pack


def order_sha256(request_ids):
    if (not isinstance(request_ids, list) or any(not isinstance(x, str) or not x for x in request_ids)
            or len(request_ids) != len(set(request_ids))):
        raise ValueError('Ordered requests must have unique nonempty IDs')
    return hashlib.sha256(json.dumps(request_ids, ensure_ascii=False, separators=(',', ':')).encode('utf8')).hexdigest()


def request_stem(request_id):
    if not isinstance(request_id, str) or not request_id: raise ValueError('Missing request ID')
    return hashlib.sha256(request_id.encode('utf8')).hexdigest()[:24]


def request_folder(directory, request_id, index, total):
    """Find a request in a committed block, or in the legacy flat layout.

    A request stored inside a block is visible only once that block has an
    actual commit receipt. The caller still validates each payload hash.
    """
    from .common import read_json
    if type(index) is not int or type(total) is not int or not 0 <= index < total:
        raise ValueError('Invalid position in the reference stream')
    directory = Path(directory)
    stem = request_stem(request_id)
    flat = directory / 'requests' / stem
    start = index // 80 * 80
    block = directory / ('block-%04d-%04d' % (start, min(start + 80, total)))
    nested = block / 'requests' / stem
    if flat.exists() and nested.exists():
        raise ValueError('Reference request is duplicated in flat and block layouts')
    if nested.exists():
        receipt_path = block / 'commit.json'
        if block.is_symlink() or receipt_path.is_symlink() or not receipt_path.is_file():
            raise ValueError('Reference block is not committed')
        receipt = read_json(receipt_path)
        ids = receipt.get('request_ids')
        if (receipt.get('start') != start or receipt.get('end') != min(start + 80, total)
                or not isinstance(ids, list) or len(ids) != min(80, total - start)
                or ids[index - start] != request_id):
            raise ValueError('Committed reference block order differs')
        files = receipt.get('files')
        if not isinstance(files, dict) or any(
                'requests/' + stem + '/' + name not in files
                for name in ('metadata.json', 'local.pwc', 'fate.pwc')):
            raise ValueError('Committed reference block is missing request files')
        from .common import sha_file
        for name in ('metadata.json', 'local.pwc', 'fate.pwc'):
            path = nested / name
            if path.is_symlink() or not path.is_file() or sha_file(path) != files['requests/' + stem + '/' + name]:
                raise ValueError('Committed reference request differs from its block')
        return nested
    return flat


def _sha(value): return hashlib.sha256(value).hexdigest()


def seal_stream(directory, rows, *, scope, audit_ids, reserve, binding=None):
    """Publish a receipt only for a complete, identity-checked reference stream."""
    from .common import atomic_json, sha_file
    from .paper_wildchat_events import unpack
    if scope not in ('main', 'repeat80', 'ablation16'):
        raise ValueError('Unknown reference stream scope')
    if not isinstance(rows, list): raise ValueError('A frozen request list is required')
    expected_count = {'main': 1600, 'repeat80': 80, 'ablation16': 16}[scope]
    if len(rows) != expected_count: raise ValueError('Incomplete reference stream')
    ids = [row['id'] for row in rows]; order_sha = order_sha256(ids)
    audit_ids = set(audit_ids)
    if not audit_ids <= set(ids): raise ValueError('Audit requests are not in this stream')
    directory = Path(directory); metadata_hashes = {}
    for index, row in enumerate(rows):
        rid = row['id']; folder = request_folder(directory, rid, index, len(rows))
        metadata = folder/'metadata.json'
        if metadata.is_symlink() or not metadata.is_file():
            raise ValueError('Missing or unsafe request metadata: ' + rid)
        value = json.loads(metadata.read_text())
        if (value.get('id') != rid or value.get('category') != row['category']
                or value.get('document_group') != row['document_group'] or value.get('input_ids') != row['input_ids']
                or value.get('reference_scope') != scope or value.get('order_sha256') != order_sha
                or value.get('stream_id') != scope + ':' + order_sha):
            raise ValueError('Request metadata differs from the frozen stream: ' + rid)
        n = value.get('decode_steps')
        if type(n) is not int or not 0 <= n <= 64: raise ValueError('Invalid decode length')
        native = None
        for method in ('local', 'fate'):
            path = folder/(method + '.pwc')
            if path.is_symlink() or not path.is_file() or sha_file(path) != value.get(method + '_pwc_sha256'):
                raise ValueError('Reference payload identity differs: ' + rid)
            saved_id, category, events = unpack(path.read_bytes())
            if saved_id != rid or category != row['category'] or len(events) != n * 26:
                raise ValueError('Reference events differ from the request: ' + rid)
            labels = [e['native_selected_experts'] for e in events]
            if native is not None and native != labels:
                raise ValueError('Two methods have different real labels: ' + rid)
            native = labels
        audit = value.get('audit')
        if rid in audit_ids:
            if (not isinstance(audit, dict) or audit.get('steps') != min(n, 8)
                    or sha_file(folder/'audit.safetensors') != audit.get('tensors_sha256')
                    or sha_file(folder/'audit_state_hashes.json') != audit.get('state_hashes_sha256')):
                raise ValueError('Missing or changed preselected audit evidence: ' + rid)
        elif audit is not None:
            raise ValueError('Unexpected audit subset request: ' + rid)
        metadata_hashes[rid] = sha_file(metadata)
    receipt = dict(passed=True, reference_scope=scope, stream_id=scope + ':' + order_sha,
                   order_sha256=order_sha, request_count=len(rows), request_metadata_sha256=metadata_hashes)
    if binding is not None:
        stream = directory/'stream.json'
        if stream.is_symlink() or not stream.is_file():
            raise ValueError('Bound reference stream configuration is missing')
        cfg = json.loads(stream.read_text())
        if (cfg.get('binding') != binding or binding.get('reference_scope') != scope
                or binding.get('order_sha256') != order_sha or cfg.get('request_count') != len(rows)):
            raise ValueError('Reference scientific binding differs from the committed stream')
        receipt.update(scientific_binding=binding, stream_configuration_sha256=sha_file(stream))
    target = directory/'complete.json'
    if target.exists():
        if json.loads(target.read_text()) != receipt: raise ValueError('Existing stream receipt differs')
        return receipt
    reserve(len(json.dumps(receipt)) + (1 << 20))
    atomic_json(target, receipt)
    return receipt


def save_request(directory, row, generated, stop_reason, result, *, scope, order_sha,
                 audit_tensors=None, capture_proof=None, reserve):
    """Commit two compact method references and optional first-eight audit.

    The returned directory is not a full stream receipt. A caller may publish
    ``accuracy/<scope>/complete.json`` only once every expected request and
    stream checkpoint have actually succeeded.
    """
    rid, category, group = row.get('id'), row.get('category'), row.get('document_group')
    if scope not in ('main', 'repeat80', 'ablation16'):
        raise ValueError('Unknown reference stream scope')
    if not isinstance(order_sha, str) or len(order_sha) != 64 or any(c not in '0123456789abcdef' for c in order_sha):
        raise ValueError('Invalid ordered request SHA')
    ids = row.get('input_ids')
    if (not isinstance(category, str) or not category or not isinstance(group, str) or not group
            or not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids)
            or not isinstance(generated, list) or not 1 <= len(generated) <= 65
            or any(type(i) is not int or i < 0 for i in generated)
            or stop_reason not in ('eos', 'max_new_tokens', 'other')):
        raise ValueError('Invalid request tokens or actual generation stop')
    n = result.get('decode_steps')
    if result.get('request_id') != rid or n != len(generated) - 1:
        raise ValueError('Real decode/generation alignment differs')
    local, fate = result['local'], result['fate']
    if len(local) != n * 26 or len(fate) != n * 26:
        raise ValueError('Missing physical-layer prediction events')
    if capture_proof is not None:
        if (not isinstance(capture_proof, dict) or set(capture_proof) !=
                {'decode_steps', 'route_checks', 'residual_checks', 'cache_checks'}
                or capture_proof['decode_steps'] != n or capture_proof['route_checks'] != n * 26
                or type(capture_proof['residual_checks']) is not int
                or not isinstance(capture_proof['cache_checks'], list)
                or len(capture_proof['cache_checks']) != n + 1):
            raise ValueError('Actual capture proof does not cover the request')
    if any(a['native_selected_experts'] != b['native_selected_experts'] for a, b in zip(local, fate)):
        raise ValueError('Methods used different native labels')
    payloads = {'local.pwc': pack(rid, category, local), 'fate.pwc': pack(rid, category, fate)}
    hashes = {name: _sha(value) for name, value in payloads.items()}
    audit_hashes = result.get('audit_state_hashes', {})
    if audit_tensors is None:
        if any(audit_hashes.get(method) for method in ('local', 'fate')):
            raise ValueError('State hashes require the corresponding real audit inputs')
    else:
        if set(audit_hashes) != {'local', 'fate'} or any(len(audit_hashes[m]) != min(n, 8) * 26 for m in audit_hashes):
            raise ValueError('Audit state hash scope differs from real audit tensors')
        for method in ('local', 'fate'):
            for index, item in enumerate(audit_hashes[method]):
                sha = item.get('state_sha256') if isinstance(item, dict) else None
                if (not isinstance(item, dict) or item.get('step') != index // 26
                        or item.get('layer') != index % 26 + 1 or not isinstance(sha, str)
                        or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)):
                    raise ValueError('Audit state hash has invalid coordinates or digest')
    # Metadata and both method records are published together by directory rename.
    estimate = sum(map(len, payloads.values())) + (1 << 20)
    if audit_tensors is not None:
        estimate += sum(v.numel() * v.element_size() for v in audit_tensors.values())
    reserve(estimate)
    parent = Path(directory); parent.mkdir(parents=True, exist_ok=True)
    target = parent / request_stem(rid)
    if target.exists() or target.is_symlink(): raise FileExistsError('Request reference already exists')
    temporary = Path(tempfile.mkdtemp(prefix='.' + target.name + '.', dir=parent))
    try:
        for name, value in payloads.items():
            with (temporary/name).open('xb') as out:
                out.write(value); out.flush(); os.fsync(out.fileno())
        audit = None
        if audit_tensors is not None:
            import torch
            from safetensors.torch import save_file
            count = min(n, 8)
            required = {'a': ((count, 27, 2048), torch.bfloat16),
                        'ffn': ((count, 27, 2048), torch.bfloat16),
                        'router_residual': ((count, 26, 2048), torch.bfloat16),
                        'source_norm': ((count, 26, 2048), torch.bfloat16),
                        'embedding': ((count, 2048), torch.bfloat16),
                        'z0': ((count, 2048), torch.bfloat16),
                        'expert_ids': ((count, 26, 6), torch.int64),
                        'expert_weights': ((count, 26, 6), torch.float32),
                        'router_logits': ((count, 26, 64), torch.float32),
                        'input_token_ids': ((count,), torch.int64)}
            if (not isinstance(audit_tensors, dict) or set(audit_tensors) != set(required) or
                    any(not isinstance(audit_tensors[k], torch.Tensor) or audit_tensors[k].device.type != 'cpu'
                        or tuple(audit_tensors[k].shape) != shape or audit_tensors[k].dtype != dtype
                        for k, (shape, dtype) in required.items())):
                raise ValueError('Audit must contain the exact native first-eight BF16 vectors and labels')
            if audit_tensors['input_token_ids'].tolist() != generated[:count]:
                raise ValueError('Audit input IDs do not match the actual generated continuation')
            labels = audit_tensors['expert_ids'].tolist()
            if any(labels[step][layer - 1] != local[step * 26 + layer - 1]['native_selected_experts']
                   for step in range(count) for layer in range(1, 27)):
                raise ValueError('Audit native labels differ from the prediction records')
            z = audit_tensors['embedding'] + audit_tensors['a'][:, 0]
            if not torch.equal(z.view(torch.uint16), audit_tensors['z0'].view(torch.uint16)):
                raise ValueError('Audit first attention residual differs')
            for layer in range(1, 27):
                z = (z + audit_tensors['ffn'][:, layer - 1]) + audit_tensors['a'][:, layer]
                if not torch.equal(z.view(torch.uint16), audit_tensors['router_residual'][:, layer - 1].view(torch.uint16)):
                    raise ValueError('Audit native residual differs at physical layer ' + str(layer))
            path = temporary/'audit.safetensors'
            save_file({k: v.contiguous() for k, v in audit_tensors.items()}, str(path))
            with path.open('rb') as file: os.fsync(file.fileno())
            states = json.dumps(audit_hashes, ensure_ascii=False, separators=(',', ':')).encode('utf8')
            with (temporary/'audit_state_hashes.json').open('xb') as out:
                out.write(states); out.flush(); os.fsync(out.fileno())
            audit = {'steps': min(n, 8), 'tensors_sha256': _sha(path.read_bytes()),
                     'state_hashes_sha256': _sha(states)}
        meta = dict(id=rid, category=category, document_group=group, input_ids=ids,
            generated_token_ids=generated, stop_reason=stop_reason, decode_steps=n,
            reference_scope=scope, stream_id=scope + ':' + order_sha, order_sha256=order_sha,
            local_pwc_sha256=hashes['local.pwc'], fate_pwc_sha256=hashes['fate.pwc'], audit=audit,
            capture_proof=capture_proof)
        with (temporary/'metadata.json').open('x', encoding='utf8') as out:
            json.dump(meta, out, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
            out.flush(); os.fsync(out.fileno())
        os.rename(temporary, target)
        dfd = os.open(parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try: os.fsync(dfd)
        finally: os.close(dfd)
        return meta
    finally:
        if temporary.exists(): shutil.rmtree(temporary)
