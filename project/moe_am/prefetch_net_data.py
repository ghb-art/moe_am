"""Small, source-separated validation panels over existing native traces.

Importing this module performs no I/O or scientific work.  ``prepare`` is
called explicitly inside the parent campaign's resource-limited CPU worker.
No tokenizer, model, dataset download or original trace is modified here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import struct
import unicodedata

ROOT = Path('/opt/moe/data/results/deepseek_prefetch_net_small_v1')
COARSE = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
GSM_SOURCE = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
CATEGORIES = ('chat', 'code', 'knowledge', 'math', 'planning', 'summary', 'translation', 'writing')
SELECTION_SEED = 1701
ORDER_SEED = 1702


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def length_bin(count):
    _need(type(count) is int and 1 <= count <= 512, 'Native prompt must contain1..512 tokens')
    return 0 if count <= 64 else 1 if count <= 128 else 2 if count <= 256 else 3


def _rng(seed, label):
    return random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{label}'.encode()).digest()[:8], 'big'))


def _record_identity(row):
    normalized = ' '.join(unicodedata.normalize('NFKC',row['prompt']).casefold().split())
    return (str(row['id']), str(row['document_group']), _ids_sha(row['input_ids']),
        hashlib.sha256(row['prompt'].encode()).hexdigest(), hashlib.sha256(normalized.encode()).hexdigest())


def _validate_rows(rows, label):
    _need(bool(rows), 'Empty source panel: ' + label)
    seen = set()
    for row in rows:
        _need(isinstance(row.get('id'), str) and row['id'] not in seen
            and isinstance(row.get('document_group'), str) and row['document_group']
            and isinstance(row.get('prompt'), str) and row['prompt'].strip(), 'Invalid or duplicate source identity')
        ids = row.get('input_ids')
        _need(isinstance(ids, list) and bool(ids) and all(type(x) is int and x >= 0 for x in ids),
              'Invalid native input IDs')
        length_bin(len(ids)); seen.add(row['id'])


def choose(wildchat, gsm8k, build, *, selection_seed=SELECTION_SEED, order_seed=ORDER_SEED):
    """Return16 deterministic requests without inspecting generated outputs.

    WildChat: one per category, with two desired slots in each length bin.
    GSM8K: round-robin available length strata until8; the original50 offer
    only65..128 and129..256, so this intentionally is an external math panel,
    not a broad external task benchmark.  Ordering uses a different RNG seed.
    """
    _need(type(selection_seed) is int and type(order_seed) is int and selection_seed != order_seed,
          'Selection and request ordering must use distinct fixed seeds')
    for rows, label in ((wildchat, 'wildchat'), (gsm8k, 'gsm8k'), (build, 'coarse-build')):
        _validate_rows(rows, label)
    build_keys = tuple({identity[i] for identity in map(_record_identity, build)} for i in range(5))
    selected, allocation = [], []
    rng = _rng(selection_seed, 'wildchat-category-length')
    for index, category in enumerate(CATEGORIES):
        candidates = sorted((r for r in wildchat if r.get('category') == category), key=lambda r: r['id'])
        _need(bool(candidates), 'Missing validation category: ' + category)
        target = index % 4
        available = sorted({length_bin(len(r['input_ids'])) for r in candidates})
        actual = min(available, key=lambda b: (abs(b-target), b))
        bucket = [r for r in candidates if length_bin(len(r['input_ids'])) == actual]
        row = dict(rng.choice(bucket), panel='wildchat', length_bin=actual)
        selected.append(row)
        allocation.append({'panel': 'wildchat', 'category': category, 'desired_length_bin': target,
            'actual_length_bin': actual, 'length_bin_fallback': actual != target})
    buckets = {}
    rng = _rng(selection_seed, 'gsm8k-length')
    for row in sorted(gsm8k, key=lambda r: r['id']):
        buckets.setdefault(length_bin(len(row['input_ids'])), []).append(row)
    for rows in buckets.values(): rng.shuffle(rows)
    chosen = []
    while len(chosen) < 8:
        before = len(chosen)
        for bucket in sorted(buckets):
            if buckets[bucket] and len(chosen) < 8:
                chosen.append(dict(buckets[bucket].pop(), panel='gsm8k', category='math', length_bin=bucket))
        _need(len(chosen) > before, 'Fewer than8 eligible distinct GSM8K requests')
    selected += chosen
    selected_ids, selected_groups = set(), set()
    for row in selected:
        identity = _record_identity(row)
        _need(all(value not in build_keys[i] for i, value in enumerate(identity)),
              'Validation request overlaps coarse build byID/group/inputIDs/text/normalized-text')
        _need(row['id'] not in selected_ids and row['document_group'] not in selected_groups,
              'Selected request/document-group is duplicated')
        selected_ids.add(row['id']); selected_groups.add(row['document_group'])
    order = {}
    for panel in ('wildchat', 'gsm8k'):
        ids = sorted(r['id'] for r in selected if r['panel'] == panel)
        _rng(order_seed, 'stream-'+panel).shuffle(ids); order[panel] = ids
    records = sorted(selected, key=lambda r: (r['panel'], r['id']))
    return {'schema': 'prefetch-net-small-inputs-v1', 'records': records, 'orders': order,
        'selection_seed': selection_seed, 'order_seed': order_seed,
        'allocation': allocation,
        'panel_counts': dict(Counter(r['panel'] for r in records)),
        'length_bins': {panel: dict(sorted(Counter(r['length_bin'] for r in records if r['panel']==panel).items()))
                        for panel in order},
        'selection_uses_generation_or_prediction': False,
        'fine_history_policy': 'StartFIFO64 empty for every request; commit only that request\'s complete real tokens; no cross-request fine history or old test prefixes.',
        'limitations': ['WildChat is an existing reused in-distribution validation panel, not a fresh confirmatory test.',
            'GSM8K is external to the WildChat coarse bank, but these old50 requests were previously studied; it is exploratory math-only transfer.',
            'Lexical/document-group isolation does not prove semantic independence across corpora.']}


def _checked(path, expected, sources):
    path = Path(path).resolve(); actual = _sha(path)
    _need(actual == expected, 'Source SHA changed: ' + str(path))
    sources[str(path)] = actual
    return path


def _header(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(8); _need(len(raw) == 8, 'Truncated native tensor header')
        count = struct.unpack('<Q', raw)[0]; _need(2 <= count <= 1 << 20, 'Invalid tensor header length')
        return json.loads(stream.read(count))


def _canonical(inputs, traces, *, panel, sources, verify_payload, guard):
    by_id = {str(r['id']): r for r in inputs}; result = []
    _need(len(by_id) == len(inputs), 'Duplicate source inputID')
    for item in traces:
        guard(); rid = str(item['id']); _need(rid in by_id, 'Trace has no saved raw prompt')
        row = by_id[rid]; path = _checked(item['metadata_path'], item['metadata_sha256'], sources)
        meta = _read(path)
        _need(meta.get('passed') is True and meta.get('id') == rid
            and meta.get('actual_cuda') is True and meta.get('native_router_expert_arguments_equal') is True,
            'Saved trace is not a completed native capture')
        ids = row['input_ids']; count = int(item['n_decode'])
        _need(meta.get('input_ids') == ids and meta.get('document_group') == row['document_group'] == item['document_group']
            and meta.get('n_decode') == count and 0 <= count <= 64, 'Native input/group/decode identity changed')
        _need(row['input_ids_sha256'] == _ids_sha(ids)
            and row['text_sha256'] == hashlib.sha256(row['prompt'].encode()).hexdigest(), 'Raw prompt/ID digest changed')
        generated = meta.get('generated_token_ids')
        _need(isinstance(generated, list) and len(generated) == count+1
            and all(type(x) is int and x >= 0 for x in generated), 'Native generated/decode correspondence changed')
        trace = Path(item['trace_path']).resolve(); header = _header(trace)
        layers = 26 if panel == 'wildchat' else 27
        for name, dtype, shape in (('a','BF16',[count,layers,2048]),('ffn','BF16',[count,layers,2048]),
                ('router_residual','BF16',[count,26,2048]),('expert_ids','I64',[count,26,6])):
            _need(header.get(name,{}).get('dtype') == dtype and header[name]['shape'] == shape,
                  'Native tensor layout mismatch: '+name)
        if verify_payload: _checked(trace, item['trace_sha256'], sources)
        result.append(dict(row, panel=panel, category=row.get('category','math'), n_decode=count,
            trace_path=str(trace), trace_sha256=item['trace_sha256'], metadata_path=str(path),
            metadata_sha256=item['metadata_sha256'], expected_generation=generated,
            expected_stop_reason=meta['stop_reason'], trace_format='wildchat26' if panel=='wildchat' else 'deepseek27',
            trace_payload_sha_verified=bool(verify_payload)))
    return result


def prepare(root=ROOT, *, coarse=COARSE, gsm_manifest=GSM_SOURCE, guard=lambda:None, verify_payload=True):
    """Verify existing sources and commit only this new16-request input manifest."""
    root, coarse = Path(root), Path(coarse); sources = {}
    coarse_proof_path = coarse/'prepare_complete.json'; sources[str(coarse_proof_path.resolve())] = _sha(coarse_proof_path)
    proof = _read(coarse_proof_path)
    _need(proof.get('passed') is True and proof['model_revision'] == REVISION, 'Wrong coarse input model revision')
    build_path = _checked(proof['outputs']['build']['path'],proof['outputs']['build']['sha256'],sources)
    validation_path = _checked(proof['outputs']['validation']['path'], proof['outputs']['validation']['sha256'], sources)
    build = [r for r in _rows(build_path) if r['stage_rank'] <= 100]
    _need(len(build) == 800, 'Expected the frozen800-request coarse build scope')
    wild_path = coarse/'collection/validation/trace_manifest.json'; sources[str(wild_path.resolve())] = _sha(wild_path)
    wild = _read(wild_path)
    _need(wild.get('passed') is True and wild['model_revision'] == REVISION and len(wild['traces']) == 80,
          'Wrong existing WildChat validation manifest')
    gsm_manifest = Path(gsm_manifest); sources[str(gsm_manifest.resolve())] = _sha(gsm_manifest)
    gsm = _read(gsm_manifest)
    _need(gsm.get('passed') is True and gsm['model_revision'] == REVISION and len(gsm['traces']) == 50,
          'Wrong existing rich GSM8K50 manifest')
    gsm_request_path = _checked(Path(gsm['source_dir'])/'requests.jsonl', gsm['requests_sha256'], sources)
    gsm_prompt_path = _checked(gsm['prompt_path'], gsm['prompts_sha256'], sources)
    prompts = {r['id']:r for r in _rows(gsm_prompt_path)}
    gsm_inputs = [dict(r, prompt=prompts[r['id']]['prompt']) for r in _rows(gsm_request_path) if r['dataset']=='gsm8k']
    # Selection depends only on prompt identity/category/length.  Metadata and
    # tensor payload validation happen afterward and cannot change selection.
    choice = choose(_rows(validation_path), gsm_inputs, build)
    wanted = {r['id'] for r in choice['records']}
    wild_rows = _canonical([r for r in _rows(validation_path) if r['id'] in wanted],
        [r for r in wild['traces'] if r['id'] in wanted], panel='wildchat', sources=sources,
        verify_payload=verify_payload, guard=guard)
    gsm_rows = _canonical([r for r in gsm_inputs if r['id'] in wanted],
        [r for r in gsm['traces'] if r['id'] in wanted], panel='gsm8k', sources=sources,
        verify_payload=verify_payload, guard=guard)
    enriched = {r['id']:r for r in wild_rows+gsm_rows}
    _need(set(enriched) == wanted and len(enriched)==16, 'Selected native trace panel is incomplete')
    records = [dict(enriched[r['id']], panel=r['panel'], category=r['category'], length_bin=r['length_bin'])
               for r in choice['records']]
    body = {k:v for k,v in choice.items() if k!='records'}
    body.update(passed=True, model_revision=REVISION, sources=sources, records=records,
        request_count=16, selection_sha256=_digest(choice), trace_payloads_verified=bool(verify_payload),
        source_rule='Existing80WildChat validation plus original50richGSM8K; no new sampling/download/capture.')
    destination = root/'inputs/selection.json'
    if destination.exists():
        _need(_read(destination) == body, 'Previously frozen input selection changed')
    else:
        guard(); from .common import atomic_json
        atomic_json(destination, body)
    return body


def load_record(row):
    """Explicit CPU-only tensor adapter; called by replay, never on import.

    The returned a/ffn indexes physical layers1..26 in both source formats.
    The old rich GSM source still owns physical layer0; no raw arrays copied.
    """
    from safetensors.torch import load_file
    import torch
    value = load_file(row['trace_path'], device='cpu')
    _need(all(t.device.type=='cpu' for t in value.values()), 'Replay trace unexpectedly placed on GPU')
    if row['trace_format'] == 'deepseek27':
        value['dense_m0'] = value['ffn'][:,0]
        value['a'], value['ffn'] = value['a'][:,1:], value['ffn'][:,1:]
    else:
        _need(row['trace_format']=='wildchat26' and 'dense_m0' in value, 'Unknown native tensor source')
    value.update(id=row['id'], document_group=row['document_group'], category=row['category'], n_decode=row['n_decode'])
    _need(value['a'].dtype==torch.bfloat16 and value['a'].shape[1:]==(26,2048), 'Invalid normalized branch layout')
    return value

