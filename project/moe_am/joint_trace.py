"""Read one committed native a/m/routing state, without a model or forward."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

from .common import digest, read_json, sha_file

SCHEMA = 'native-joint-am-routing-v1'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _relative_file(root, name):
    root = Path(root).resolve()
    relative = Path(name)
    _require(not relative.is_absolute(), 'Index/chunk path must be relative to its declared collection')
    path = root / relative
    _require(path.resolve().is_relative_to(root) and not path.is_symlink() and path.is_file(),
             'Index/chunk path is absent, symbolic, or escapes its declared collection')
    return path.resolve()


def _hash_matches(path, expected):
    _require(isinstance(expected, str) and re.fullmatch('[0-9a-f]{64}', expected) is not None,
             'Committed file SHA256 is missing or malformed')
    _require(sha_file(path) == expected, 'Committed index/chunk SHA256 differs: ' + str(path))


def _request_receipt(collection, request_id):
    suffix = hashlib.sha256(request_id.encode()).hexdigest()[:12]
    matches = []
    for path in sorted((collection / 'requests').glob('*_' + suffix + '/complete.json')):
        _require(path.resolve().is_relative_to(collection) and not path.is_symlink(), 'Request commit escapes collection')
        record = read_json(path)
        if record.get('id') == request_id:
            matches.append((path, record))
    _require(len(matches) == 1, 'Request has no unique completed joint commit')
    return matches[0]


def _manifest_chunk(root, chunks, step, expected_count):
    cursor, chosen = 0, None
    for chunk in chunks:
        count = chunk.get('count')
        _require(type(count) is int and count > 0 and chunk.get('start_step') == cursor,
                 'Committed chunk intervals are missing, duplicated or reordered')
        path = _relative_file(root, chunk['path'])
        if cursor <= step < cursor + count:
            _require(chosen is None, 'A decode step belongs to multiple chunks')
            chosen = path, chunk, step - cursor
        cursor += count
    _require(cursor == expected_count and chosen is not None, 'Committed chunks do not cover the requested decode step')
    return chosen


def _reference(ref, expected_file, chunk, row, key, root):
    _require(isinstance(ref, dict), 'Sample index is missing its native tensor reference')
    filename = Path(ref.get('file', ''))
    _require(filename.is_absolute() and filename.resolve().is_relative_to(root), 'Sample tensor reference escapes its declared source')
    _require(filename.resolve() == expected_file and not filename.is_symlink(), 'Sample tensor reference is not the committed chunk')
    _require(ref.get('sha256') == chunk['sha256'] and ref.get('key') == key
             and type(ref.get('row')) is int and ref['row'] == row,
             'Sample tensor reference key, row or SHA differs from the committed chunk')


def load_sample(collection_dir, request_id, decode_step, layer):
    """Return full native CPU tensors and their audited sample metadata.

    ``a`` and routed ``m`` are [hidden], ``selected_experts`` and
    ``routing_weights`` are [Top-K]. Dense FFN layers return None for the
    latter three fields. Tensors are cloned without changing native dtype or
    amplitude, so caller mutations cannot affect a mapped source file.
    """
    _require(isinstance(request_id, (str, int)) and not isinstance(request_id, bool), 'Request ID must be text or an integer')
    request_id = str(request_id)
    _require(type(decode_step) is int and decode_step >= 0 and type(layer) is int and layer >= 0,
             'Decode step and physical layer must be nonnegative integers')
    collection = Path(collection_dir).resolve()
    metadata_path = collection / 'metadata.json'
    metadata = read_json(metadata_path)
    _require(metadata.get('schema') == SCHEMA and metadata.get('identity'), 'Expected versioned native joint metadata')
    receipt_path, request = _request_receipt(collection, request_id)
    _require(request.get('passed') is True and request.get('schema') == SCHEMA
             and request.get('identity') == metadata['identity']
             and request.get('dataset') == metadata.get('dataset')
             and request.get('model_key') == metadata.get('model_key'), 'Joint request identity differs from collection metadata')
    completion = None
    if (collection / 'complete.json').exists():
        completion = read_json(collection / 'complete.json')
        _require(completion.get('passed') is True and completion.get('identity') == request['identity']
                 and completion.get('metadata_sha256') == sha_file(metadata_path), 'Collection completion or metadata SHA differs')
    count = request.get('n_decode')
    _require(type(count) is int and 0 <= decode_step < count, 'Requested decode position was not committed')
    tokens = request.get('input_token_ids', [])
    generated = request.get('generated_token_ids', [])
    _require(len(tokens) == count and len(generated) == count + 1 and generated[:-1] == tokens,
             'Request token positions are not the recorded native generated continuation')
    prompt_length = request.get('prompt_length')
    _require(type(prompt_length) is int and prompt_length > 0
             and len(request.get('prefill_token_ids', [])) == prompt_length, 'Native prefill length is inconsistent')
    layers = metadata['layers']
    _require(len({r['layer'] for r in layers}) == len(layers), 'Duplicate physical layer in metadata')
    selected_layers = [r for r in layers if r['layer'] == layer]
    _require(len(selected_layers) == 1, 'Requested physical layer does not exist')
    description = selected_layers[0]
    _require(description['ffn_type'] in ('moe', 'dense_ffn'), 'Unknown native branch type')
    routed = description['ffn_type'] == 'moe'

    source = Path(request['vector_source_dir']).resolve()
    _require(Path(metadata['vector_collection_dir']).resolve() == source,
             'Request vector source differs from the declared collection source')
    if source != collection:
        _require(request.get('vector_reuse_verified') is True, 'External vectors were not verified by native replay')
        old_path, old = _request_receipt(source, request_id)
        _hash_matches(old_path, request.get('reused_source_receipt_sha256'))
        _require(old.get('passed') is True and old.get('id') == request_id
                 and old.get('dataset') == request.get('dataset') and old.get('model_key') == request.get('model_key')
                 and old.get('prefill_token_ids') == request['prefill_token_ids']
                 and old.get('chunks') == request['chunks'], 'External vectors do not belong to the declared parent request')
    vector_file, vector_chunk, vector_row = _manifest_chunk(
        source, request['chunks'], decode_step, request.get('vector_source_n_decode', count))
    route_file, route_chunk, route_row = _manifest_chunk(collection, request['routing_chunks'], decode_step, count)

    index_ref = request['samples_index']
    index_path = _relative_file(collection, index_ref['path'])
    _hash_matches(index_path, index_ref.get('sha256'))
    if 'pairs_index' in request:
        pair_index = _relative_file(collection, request['pairs_index']['path'])
        _hash_matches(pair_index, request['pairs_index'].get('sha256'))
    found = []
    with gzip.open(index_path, 'rt') as stream:
        for line in stream:
            value = json.loads(line)
            if value.get('request_id') == request_id and value.get('decode_step') == decode_step and value.get('layer') == layer:
                found.append(value)
    _require(len(found) == 1, 'Sample index has no unique matching request/step/layer')
    sample = found[0]
    _require(all(type(sample.get(k)) is int for k in ('decode_step', 'layer', 'input_token_id', 'prompt_length', 'logical_position')),
             'Indexed Token/layer/position identities must be integers')
    _require(sample.get('schema') == SCHEMA and sample.get('dataset') == metadata['dataset']
             and sample.get('model') == metadata['model_key'] and sample.get('model_revision') == metadata.get('revision')
             and sample.get('input_token_id') == tokens[decode_step]
             and sample.get('prompt_length') == prompt_length
             and sample.get('logical_position') == prompt_length + decode_step
             and sample.get('attention_type') == description['attention_type']
             and sample.get('ffn_type') == description['ffn_type'], 'Indexed sample position/type/domain differs from its native request')
    _require(sample.get('sample_id') == digest([request['identity']['sha256'], request_id, decode_step, layer]),
             'Indexed sample ID differs from its joint identity')
    _reference(sample.get('a'), vector_file, vector_chunk, vector_row, f'a.{layer}', source)
    if routed:
        _reference(sample.get('m'), vector_file, vector_chunk, vector_row, f'm.{layer}', source)
        _reference(sample.get('routing'), route_file, route_chunk, route_row, f'expert_ids.{layer}', collection)
        _require(sample['routing'].get('weights_key') == f'expert_weights.{layer}', 'Native routing weight key differs')
    else:
        _require(sample.get('m') is None and sample.get('routing') is None, 'Dense FFN must not be represented as routed MoE')

    # Heavy dependencies are deliberately imported only after read-only index
    # and path/SHA checks have selected one actual committed sample.
    import torch
    from safetensors.torch import load_file
    _hash_matches(vector_file, vector_chunk['sha256'])
    vectors = load_file(str(vector_file), device='cpu')
    vector_keys = {f'a.{r["layer"]}' for r in layers} | {f'm.{r["layer"]}' for r in layers if r['ffn_type'] == 'moe'}
    _require(set(vectors) == vector_keys | {'decode_steps', 'input_token_ids'}, 'Vector chunk branch registry differs')
    _require(vectors['decode_steps'].dtype == torch.int64 and vectors['input_token_ids'].dtype == torch.int64
             and tuple(vectors['decode_steps'].shape) == (vector_chunk['count'],)
             and tuple(vectors['input_token_ids'].shape) == (vector_chunk['count'],)
             and int(vectors['decode_steps'][vector_row]) == decode_step
             and int(vectors['input_token_ids'][vector_row]) == tokens[decode_step], 'Native vector row has a different Token or decode position')
    hidden = int(metadata['hidden_size'])
    def native_vector(key):
        value = vectors[key]
        _require(value.dtype in (torch.bfloat16, torch.float16, torch.float32)
                 and tuple(value.shape) == (vector_chunk['count'], hidden), 'Native vector shape or dtype differs')
        return value[vector_row].clone()
    a = native_vector(f'a.{layer}')
    m = native_vector(f'm.{layer}') if routed else None
    selected_experts = routing_weights = None
    if routed:
        _require(request.get('native_router_expert_arguments_equal') is True, 'Native Gate/expert correspondence was not verified')
        _hash_matches(route_file, route_chunk['sha256'])
        routes = load_file(str(route_file), device='cpu')
        route_layers = [r for r in layers if r['ffn_type'] == 'moe']
        keys = {'decode_steps', 'input_token_ids', 'logical_positions'}
        keys |= {f'expert_ids.{r["layer"]}' for r in route_layers} | {f'expert_weights.{r["layer"]}' for r in route_layers}
        _require(set(routes) == keys, 'Routing chunk native layer registry differs')
        for name, expected in [('decode_steps', decode_step), ('input_token_ids', tokens[decode_step]), ('logical_positions', prompt_length + decode_step)]:
            _require(routes[name].dtype == torch.int64 and tuple(routes[name].shape) == (route_chunk['count'],)
                     and int(routes[name][route_row]) == expected, 'Native route row has a different Token or position')
        ids, weights = routes[f'expert_ids.{layer}'], routes[f'expert_weights.{layer}']
        k, experts = int(description['top_k']), int(description['num_experts'])
        _require(ids.dtype == torch.int64 and tuple(ids.shape) == (route_chunk['count'], k)
                 and weights.dtype in (torch.bfloat16, torch.float16, torch.float32)
                 and tuple(weights.shape) == tuple(ids.shape), 'Native routing shape or dtype differs')
        selected_experts, routing_weights = ids[route_row].clone(), weights[route_row].clone()
        _require(selected_experts.unique().numel() == k and bool(((selected_experts >= 0) & (selected_experts < experts)).all())
                 and bool(torch.isfinite(routing_weights).all()) and bool((routing_weights >= 0).all()), 'Native routing values are invalid')
    return dict(a=a, m=m, selected_experts=selected_experts, routing_weights=routing_weights,
                metadata=metadata, sample=sample, request=request, collection_complete=completion,
                verified_request_receipt_path=str(receipt_path), verified_vector_chunk=str(vector_file),
                verified_routing_chunk=str(route_file) if routed else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inspect'])
    parser.add_argument('--collection-dir', type=Path, required=True)
    parser.add_argument('--request-id', required=True)
    parser.add_argument('--decode-step', type=int, required=True)
    parser.add_argument('--layer', type=int, required=True)
    args = parser.parse_args()
    value = load_sample(args.collection_dir, args.request_id, args.decode_step, args.layer)
    def describe(tensor):
        return None if tensor is None else dict(shape=list(tensor.shape), dtype=str(tensor.dtype))
    output = dict(sample=value['sample'], tensors={key: describe(value[key]) for key in ('a', 'm', 'selected_experts', 'routing_weights')},
                  selected_experts=value['selected_experts'].tolist() if value['selected_experts'] is not None else None,
                  routing_weights=value['routing_weights'].tolist() if value['routing_weights'] is not None else None,
                  metadata={key: value['metadata'].get(key) for key in ('schema', 'dataset', 'model_key', 'revision', 'dtype', 'hidden_size', 'vector_collection_dir')})
    print(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
