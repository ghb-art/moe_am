"""Deferred GSM8K extension; importing this module never imports Torch.

The original fifty native traces are read-only references.  Preparation hashes
them once and samples fifty new complete questions; collection delegates to the
unchanged history_capture_v2 implementation and resumes at request boundaries.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import random
import struct
import tempfile

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import temporal_spec as spec

DATA_REVISION = '740312add88f781978c0658806c59bc2815b9866'
SOURCE_FILENAME = 'main/test-00000-of-00001.parquet'
SOURCE_BYTES = 419088
SOURCE_SHA256 = 'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'
SOURCE_URL = ('https://huggingface.co/datasets/openai/gsm8k/resolve/'
              + DATA_REVISION + '/' + SOURCE_FILENAME)
COUNT = 50
SCHEMA = 'deepseek-temporal-data-v1'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def _text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _stat(path):
    value = Path(path).stat()
    return {'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns}


def trace_header(path):
    """Read only the safetensors JSON header, never its tensor payload."""
    path = Path(path)
    with path.open('rb') as stream:
        prefix = stream.read(8)
        _require(len(prefix) == 8, 'Truncated safetensors length')
        size = struct.unpack('<Q', prefix)[0]
        _require(2 <= size <= 1 << 20, 'Unexpected safetensors header size')
        payload = stream.read(size)
        _require(len(payload) == size, 'Truncated safetensors header')
    header = json.loads(payload)
    _require(isinstance(header, dict), 'Invalid safetensors header')
    extent = path.stat().st_size - 8 - size
    for key, row in header.items():
        if key == '__metadata__':
            continue
        _require(isinstance(row, dict), 'Invalid tensor descriptor: ' + key)
        offsets = row.get('data_offsets')
        _require(isinstance(offsets, list) and len(offsets) == 2
                 and all(type(x) is int for x in offsets)
                 and 0 <= offsets[0] <= offsets[1] <= extent,
                 'Invalid tensor offsets: ' + key)
    return header


def validate_header(header, count):
    _require(type(count) is int and 0 <= count <= 64, 'Invalid decode count')
    fields = {
        'a': ('BF16', [count, 27, 2048]),
        'ffn': ('BF16', [count, 27, 2048]),
        'router_residual': ('BF16', [count, 26, 2048]),
        'router_logits': ('F32', [count, 26, 64]),
        'expert_ids': ('I64', [count, 26, 6]),
        'expert_weights': ('F32', [count, 26, 6]),
        'decode_steps': ('I64', [count]),
        'absolute_positions': ('I64', [count]),
        'input_token_ids': ('I64', [count]),
        'next_token_ids': ('I64', [count]),
    }
    for key, (dtype, shape) in fields.items():
        row = header.get(key, {})
        _require(isinstance(row, dict) and row.get('dtype') == dtype and row.get('shape') == shape,
                 'Trace field/dtype/shape changed: ' + key)
        size = {'BF16': 2, 'F32': 4, 'I64': 8}[dtype]
        for dimension in shape:
            size *= dimension
        offsets = row.get('data_offsets')
        _require(isinstance(offsets, list) and len(offsets) == 2
                 and all(type(x) is int for x in offsets)
                 and offsets[1] - offsets[0] == size,
                 'Trace tensor payload size differs: ' + key)
    return fields


def _validate_binding(binding):
    expected = {'model_revision': spec.REVISION, 'seed': 17,
                'max_new_tokens': 65, 'max_input_tokens': 256,
                'dtype': 'bfloat16', 'attention_backend': 'eager',
                'experts_backend': 'eager', 'gpu_memory_gib': 34,
                'cpu_memory_gib': 48, 'model_repo': 'deepseek-ai/DeepSeek-V2-Lite'}
    for key, value in expected.items():
        _require(binding.get(key) == value, 'Old capture binding differs: ' + key)
    precision = binding.get('precision', {})
    for key, value in {'torch': '2.11.0+cu130', 'transformers': '5.14.1',
                       'cuda': '13.0', 'cuda_matmul_allow_tf32': False,
                       'cudnn_allow_tf32': True,
                       'float32_matmul_precision': 'highest'}.items():
        _require(precision.get(key) == value, 'Old precision differs: ' + key)


def audit_old(full_hash=False, manifest_path=None, lease=None):
    """Light metadata/header audit, optionally full SHA for formal preparation."""
    path = Path(manifest_path or spec.SOURCE_MANIFEST)
    source = read_json(path)
    _require(source.get('passed') is True and source.get('model_revision') == spec.REVISION,
             'Old source manifest is not the pinned completed DeepSeek set')
    traces = source.get('traces', [])
    _require(len(traces) == COUNT and len({r['id'] for r in traces}) == COUNT,
             'Exactly fifty distinct old requests are required')
    source_dir = Path(source['source_dir'])
    run_path = source_dir / 'run_config.json'
    run = read_json(run_path)
    _require(run.get('revision') == spec.REVISION and run.get('seed') == 17
             and run.get('max_new_tokens') == 65 and run.get('gsm8k_min_exclusive') == 64,
             'Old GSM8K sampling/generation run configuration differs')
    requests_path = source_dir / 'requests.jsonl'
    requests_sha = sha_file(requests_path)
    _require(requests_sha == source.get('requests_sha256'), 'Old request file SHA differs')
    rows = [json.loads(line) for line in requests_path.read_text().splitlines() if line.strip()]
    rows_by_id = {row['id']: row for row in rows if row.get('dataset') == 'gsm8k'}
    _require(len(rows_by_id) == COUNT and set(rows_by_id) == {r['id'] for r in traces},
             'Source manifest and old GSM8K request identities differ')
    binding = None
    normalized = []
    for item in traces:
        check_lease(lease)
        row = rows_by_id[item['id']]
        ids = row.get('input_ids')
        _require(isinstance(ids, list) and 64 < len(ids) <= 256
                 and all(type(x) is int and x >= 0 for x in ids)
                 and _ids_sha(ids) == row.get('input_ids_sha256')
                 and row.get('truncated') is False
                 and row.get('original_token_length') == len(ids)
                 and row.get('truncated_token_length') == len(ids),
                 'Old full-question encoding differs: ' + item['id'])
        trace = Path(item['trace_path']).resolve()
        metadata = Path(item['metadata_path']).resolve()
        meta = read_json(metadata)
        current = meta.get('identity', {}).get('binding', {})
        _validate_binding(current)
        if binding is None:
            binding = current
        _require(current == binding, 'Old per-request capture bindings differ')
        _require(meta.get('passed') is True and meta.get('actual_cuda') is True
                 and meta.get('id') == item['id'] and meta.get('input_ids') == ids
                 and meta.get('document_group') == row.get('document_group') == item.get('document_group')
                 and meta.get('n_decode') == item.get('n_decode')
                 and meta.get('native_router_expert_arguments_equal') is True,
                 'Old trace metadata contract differs: ' + item['id'])
        _require(sha_file(metadata) == item['metadata_sha256'], 'Old metadata SHA differs')
        validate_header(trace_header(trace), item['n_decode'])
        if full_hash:
            _require(sha_file(trace) == item['trace_sha256'], 'Old trace SHA differs: ' + item['id'])
        normalized.append(dict(item, trace_path=str(trace), metadata_path=str(metadata),
                               trace_stat=_stat(trace), metadata_stat=_stat(metadata), origin='old50'))
    return {'passed': True, 'schema': SCHEMA, 'full_trace_sha_verified': bool(full_hash),
            'source_manifest_path': str(path.resolve()), 'source_manifest_sha256': sha_file(path),
            'run_config_path': str(run_path.resolve()), 'run_config_sha256': sha_file(run_path),
            'requests_path': str(requests_path.resolve()), 'requests_sha256': requests_sha,
            'request_count': COUNT, 'n_decode_total': sum(r['n_decode'] for r in traces),
            'trace_bytes': sum(r['trace_stat']['bytes'] for r in normalized),
            'binding': binding, 'requests': [rows_by_id[r['id']] for r in traces],
            'traces': normalized, 'audited_at': now()}


def _source_candidates():
    """Only fixed experiment/source-cache locations; never scan platform data."""
    yield spec.ROOT / 'source' / 'gsm8k_test.parquet'
    yield spec.EXECUTION / 'source' / 'gsm8k_test.parquet'
    for cache in (os.environ.get('HF_HUB_CACHE'),
                  str(Path(os.environ.get('HF_HOME', '/opt/moe/cache/huggingface')) / 'hub'),
                  '/opt/moe/cache/huggingface/hub'):
        if cache:
            yield Path(cache) / 'datasets--openai--gsm8k' / 'snapshots' / DATA_REVISION / SOURCE_FILENAME


def _atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, suffix='.partial', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def source_rows(lease=None):
    """Reuse an exact local shard or download just the pinned 419088-byte file."""
    import pyarrow.parquet as pq
    local = None
    for candidate in _source_candidates():
        check_lease(lease)
        if candidate.is_file() and candidate.stat().st_size == SOURCE_BYTES:
            if sha_file(candidate) == SOURCE_SHA256:
                local = candidate
                break
    if local is not None:
        payload = local.read_bytes()
    else:
        from .prompts import RateLimitedReader, _open_url
        spec.budget(SOURCE_BYTES + (1 << 20))
        with _open_url(SOURCE_URL) as response:
            reader = RateLimitedReader(response, lease, max_bytes=SOURCE_BYTES + 1)
            payload = io.BufferedReader(reader).read()
        _require(len(payload) == SOURCE_BYTES and hashlib.sha256(payload).hexdigest() == SOURCE_SHA256,
                 'Pinned GSM8K parquet size or SHA differs')
        local = spec.ROOT / 'source' / 'gsm8k_test.parquet'
        _atomic_bytes(local, payload)
        spec.budget()
    _require(hashlib.sha256(payload).hexdigest() == SOURCE_SHA256, 'Local source changed while reading')
    rows = pq.read_table(io.BytesIO(payload), columns=['question']).to_pylist()
    receipt = {'repo': 'openai/gsm8k', 'revision': DATA_REVISION, 'config': 'main',
               'split': 'test', 'filename': SOURCE_FILENAME, 'bytes': SOURCE_BYTES,
               'sha256': SOURCE_SHA256, 'url': SOURCE_URL, 'local_path': str(local.resolve()),
               'columns_read': ['question'], 'source_rows': len(rows)}
    return rows, receipt


def select_new(rows, old_requests, tokenizer, number=COUNT, seed=17, lease=None):
    """Pure source-order Algorithm R; no model outputs affect selection."""
    from .history_data import _normal_text, _word_shingles, assign_document_groups
    _require(seed == 17 and type(number) is int and number > 0, 'Invalid fixed sampling parameters')
    old_ids = {r['id'] for r in old_requests}
    old_inputs = {r['input_ids_sha256'] for r in old_requests}
    old_texts = {r['text_sha256'] for r in old_requests}
    old_normal = {_normal_text(r['_text']) for r in old_requests}
    old_grams = [_word_shingles(r['_text']) for r in old_requests]
    seen_ids, seen_inputs, seen_texts = set(), set(), set()
    rng = random.Random(seed)
    counts = Counter()
    sample = []
    lengths = []
    for index, record in enumerate(rows):
        check_lease(lease)
        counts['candidate_rows'] += 1
        text = record.get('question')
        _require(isinstance(text, str), 'GSM8K source question is not text')
        if not text.strip():
            counts['empty_rows'] += 1
            continue
        ids = list(tokenizer.encode(text, add_special_tokens=True, truncation=False))
        _require(ids and all(type(i) is int and i >= 0 for i in ids), 'Tokenizer returned invalid input IDs')
        lengths.append(len(ids))
        if len(ids) <= 64:
            counts['length_at_most64'] += 1
            continue
        if len(ids) > 256:
            counts['length_over256'] += 1
            continue
        counts['length_over64'] += 1
        rid, ids_sha, text_sha = f'gsm8k:test:{index}', _ids_sha(ids), _text_sha(text)
        normal = _normal_text(text)
        if rid in old_ids:
            counts['excluded_old_id'] += 1
            continue
        if ids_sha in old_inputs:
            counts['excluded_old_encoding'] += 1
            continue
        if text_sha in old_texts or normal in old_normal:
            counts['excluded_old_text'] += 1
            continue
        grams = _word_shingles(text)
        if grams and any(other and len(grams & other) * 10 >= 9 * len(grams | other) for other in old_grams):
            counts['excluded_old_near_duplicate'] += 1
            continue
        if rid in seen_ids or ids_sha in seen_inputs or normal in seen_texts:
            counts['duplicate_eligible_input'] += 1
            continue
        seen_ids.add(rid); seen_inputs.add(ids_sha); seen_texts.add(normal)
        counts['eligible_after_exclusions'] += 1
        item = {'id': rid, 'dataset': 'gsm8k', 'prompt': text, '_text': text,
                'input_ids': ids, 'input_ids_sha256': ids_sha, 'text_sha256': text_sha,
                'original_token_length': len(ids), 'truncated_token_length': len(ids), 'truncated': False,
                'source': {'repo': 'openai/gsm8k', 'revision': DATA_REVISION, 'config': 'main',
                           'split': 'test', 'filename': SOURCE_FILENAME, 'row_index': index,
                           'original_id': index, 'input_field': 'question'}}
        if len(sample) < number:
            sample.append(item)
        else:
            slot = rng.randrange(counts['eligible_after_exclusions'])
            if slot < number:
                sample[slot] = item
    _require(len(sample) == number, f'Only {len(sample)} eligible distinct new full questions; require {number}')
    selected = assign_document_groups(sorted(sample, key=lambda r: (r['source']['row_index'], r['id'])))
    return selected, {'counts': dict(counts), 'encoded_lengths': lengths,
                      'length_min': min(lengths) if lengths else None,
                      'length_max': max(lengths) if lengths else None,
                      'seed': seed, 'sampling': 'Algorithm R over fixed source-order eligible unique inputs',
                      'old_near_duplicate_rule': 'NFKC/casefold text or word 5-gram Jaccard >=0.90'}


def _restore_old_texts(old, source, tokenizer):
    result = []
    for row in old['requests']:
        index = row['source']['row_index']
        _require(type(index) is int and 0 <= index < len(source), 'Old GSM8K source index invalid')
        text = source[index]['question']
        _require(_text_sha(text) == row['text_sha256'], 'Old question text SHA differs')
        _require(list(tokenizer.encode(text, add_special_tokens=True, truncation=False)) == row['input_ids'],
                 'Current tokenizer does not reproduce original full-question IDs')
        result.append(dict(row, _text=text))
    return result


def _verify_prepared():
    receipt = read_json(spec.ROOT / 'prepare_complete.json')
    _require(receipt.get('passed') is True and receipt.get('schema') == SCHEMA
             and receipt.get('model_revision') == spec.REVISION
             and receipt.get('request_count') == COUNT,
             'Preparation receipt does not describe the fixed new fifty requests')
    for key in ('requests', 'sampling_audit', 'old_audit'):
        item = receipt[key]
        _require(sha_file(item['path']) == item['sha256'], 'Prepared artifact changed: ' + key)
    old = read_json(receipt['old_audit']['path'])
    _require(old.get('full_trace_sha_verified') is True, 'Original fifty traces were not fully SHA verified')
    _require(sha_file(old['source_manifest_path']) == old['source_manifest_sha256'], 'Old source manifest changed')
    _require(sha_file(old['requests_path']) == old['requests_sha256'], 'Old request manifest changed')
    _require(sha_file(old['run_config_path']) == old['run_config_sha256'], 'Old run configuration changed')
    for item in old['traces']:
        _require(_stat(item['trace_path']) == item['trace_stat']
                 and _stat(item['metadata_path']) == item['metadata_stat'],
                 'Previously verified original trace/metadata stat identity changed')
    return receipt, old


def prepare(lease=None):
    check_lease(lease)
    if (spec.ROOT / 'prepare_complete.json').exists():
        return _verify_prepared()[0]
    spec.budget(8 << 20)
    old = audit_old(full_hash=True, lease=lease)
    versions = {name: importlib.metadata.version(name)
                for name in ('transformers', 'tokenizers', 'pyarrow')}
    _require(versions == {'transformers': '5.14.1', 'tokenizers': '0.22.2', 'pyarrow': '22.0.0'},
             'Input preparation requires the original fixed tokenizer/data runtime')
    from .history_data import _tokenizer
    tokenizer, fingerprint = _tokenizer(spec.MODEL)
    source, source_receipt = source_rows(lease)
    old_requests = _restore_old_texts(old, source, tokenizer)
    selected, selection = select_new(source, old_requests, tokenizer, lease=lease)
    payload = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n'
                      for r in selected).encode('utf-8')
    request_path = spec.ROOT / 'new_requests.jsonl'
    _require(not request_path.exists() or request_path.read_bytes() == payload, 'Existing new request selection differs')
    config = {'schema': SCHEMA, 'seed': spec.SEED, 'model_revision': spec.REVISION,
              'source': source_receipt, 'tokenizer': fingerprint,
              'software': versions,
              'number': COUNT, 'input_rule': 'full original question with special tokens, >64 tokens, no truncation',
              'template': '{text}', 'old_source_manifest_sha256': old['source_manifest_sha256'],
              'source_file_sha256': sha_file(__file__)}
    audit = {'passed': True, 'configuration': config, 'configuration_sha256': digest(config),
             'selection_precedes_capture': True, 'requests_sha256': hashlib.sha256(payload).hexdigest(),
             'selected_ids': [r['id'] for r in selected], **selection}
    check_lease(lease); spec.budget(len(payload) + (4 << 20))
    if not request_path.exists():
        _atomic_bytes(request_path, payload)
    audit_path, old_path = spec.ROOT / 'sampling_audit.json', spec.ROOT / 'old50_audit.json'
    atomic_json(audit_path, audit); atomic_json(old_path, old)
    receipt = {'passed': True, 'schema': SCHEMA, 'model_revision': spec.REVISION,
               'request_count': COUNT, 'configuration_sha256': digest(config),
               'requests': {'path': str(request_path), 'sha256': sha_file(request_path)},
               'sampling_audit': {'path': str(audit_path), 'sha256': sha_file(audit_path)},
               'old_audit': {'path': str(old_path), 'sha256': sha_file(old_path)}, 'completed_at': now()}
    atomic_json(spec.ROOT / 'prepare_complete.json', receipt); spec.budget()
    return receipt


@contextmanager
def _capture_budget():
    """The old source is untouched; only its budget call is scoped to this run.

    temporal_spec.budget retains the original global-budget function, so this
    temporary adapter cannot recursively call itself.  Collection is serial.
    """
    from . import history_v2_budget
    original = history_v2_budget.v2_budget
    def adapted(additional=0, **_kwargs):
        return spec.budget(additional)
    history_v2_budget.v2_budget = adapted
    try:
        yield
    finally:
        history_v2_budget.v2_budget = original


def _validate_capture_sources(old_binding):
    directory = Path(__file__).parent
    for filename, expected in old_binding['implementation_sha256'].items():
        path = directory / filename
        _require(path.is_file() and sha_file(path) == expected,
                 'Original native capture implementation changed: ' + filename)
    for path, expected in old_binding['model_source_sha256'].items():
        _require(sha_file(path) == expected, 'Installed native DeepSeek source differs from old capture')


def _new_trace_entries(rows, root, expected_identity):
    entries = []
    for row in rows:
        stem = 'gsm8k_' + hashlib.sha256(row['id'].encode()).hexdigest()[:24]
        metadata_path = root / 'trace_metadata' / (stem + '.json')
        meta = read_json(metadata_path)
        _require(meta.get('passed') is True and meta.get('id') == row['id']
                 and meta.get('document_group') == row['document_group']
                 and meta.get('input_ids') == row['input_ids']
                 and meta.get('identity') == expected_identity
                 and meta.get('actual_cuda') is True
                 and meta.get('native_router_expert_arguments_equal') is True,
                 'New native trace metadata identity differs')
        trace_path = (root / meta['trace_path']).resolve()
        _require(trace_path.is_relative_to(root.resolve()), 'New trace escaped its dedicated directory')
        validate_header(trace_header(trace_path), meta['n_decode'])
        _require(sha_file(trace_path) == meta['trace_sha256'], 'New committed trace SHA differs')
        entries.append({'id': row['id'], 'document_group': row['document_group'],
                        'n_decode': meta['n_decode'], 'trace_path': str(trace_path),
                        'trace_sha256': meta['trace_sha256'], 'metadata_path': str(metadata_path.resolve()),
                        'metadata_sha256': sha_file(metadata_path), 'origin': 'new50'})
    return entries


def collect(lease=None):
    """GPU-only phase, invoked later by the parent's admitted worker."""
    prepared, old = _verify_prepared()
    complete_path = spec.ROOT / 'collect_complete.json'
    if complete_path.exists():
        result = read_json(complete_path)
        _require(result.get('passed') is True and result.get('request_count') == 100
                 and result.get('prepare_complete_sha256') == sha_file(spec.ROOT / 'prepare_complete.json')
                 and sha_file(result['manifest_path']) == result['manifest_sha256'], 'Completed collection receipt changed')
        return result
    check_lease(lease); spec.budget(64 << 20)
    # Import and execute scientific dependencies only within the GPU stage.
    import torch
    from . import history_capture_v2 as capture
    _validate_capture_sources(old['binding'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('highest')
    _require(capture.runtime_precision() == old['binding']['precision'], 'Current capture precision differs from original set')
    _require(str(spec.MODEL.resolve()) == str(Path(old['binding']['model_path']).resolve()), 'DeepSeek model source path changed')
    root = spec.ROOT / 'new'
    job = {'model_key': 'deepseek', 'model_path': str(spec.MODEL.resolve()), 'revision': spec.REVISION,
           'requests_path': prepared['requests']['path'], 'output_dir': str(root), 'mode': 'collect',
           'seed': 17, 'max_input_tokens': 256, 'max_new_tokens': 65, 'smoke_max_new_tokens': 9,
           'gpu_memory_gib': 34, 'cpu_memory_gib': 48, 'result_limit_bytes': 32 << 30,
           'lease_path': lease}
    _require('engineering_fixture' not in job, 'Native collection cannot bypass capture contracts')
    with _capture_budget():
        capture.run(job)
    native = read_json(root / 'collect' / 'complete.json')
    _require(native.get('passed') is True and native.get('request_count') == COUNT
             and native.get('actual_cuda') is True and native.get('actual_official_checkpoint') is True,
             'Native collection did not complete fifty official-checkpoint requests')
    rows = [json.loads(line) for line in Path(job['requests_path']).read_text().splitlines() if line.strip()]
    traces = [{k: r[k] for k in ('id', 'document_group', 'n_decode', 'trace_path',
                                'trace_sha256', 'metadata_path', 'metadata_sha256', 'origin')}
              for r in old['traces']]
    traces += _new_trace_entries(rows, root, native['identity'])
    _require(len(traces) == 100 and len({r['id'] for r in traces}) == 100, 'Combined cohort is not one hundred unique requests')
    layers = [{'layer': i, 'ffn_type': 'dense_ffn' if i == 0 else 'moe'} for i in range(27)]
    manifest = {'passed': True, 'schema': SCHEMA, 'model_key': 'deepseek', 'model_revision': spec.REVISION,
                'layers': layers, 'request_count': 100, 'traces': traces,
                'old_source_manifest_sha256': old['source_manifest_sha256'],
                'new_requests_sha256': prepared['requests']['sha256'],
                'a_definition': 'native attention branch after output projection, before residual addition',
                'm_definition': 'dense FFN at0; routed plus shared MoE output at1..26, before residual addition',
                'decode_definition': 'prefill excluded; decode_steps0..D-1; input generated[t], next generated[t+1]',
                'completed_at': now()}
    path = spec.ROOT / 'trace_manifest.json'
    check_lease(lease); spec.budget(8 << 20)
    atomic_json(path, manifest)
    result = {'passed': True, 'schema': SCHEMA, 'request_count': 100,
              'new_request_count': COUNT, 'old_request_count': COUNT,
              'n_decode_total': sum(r['n_decode'] for r in traces),
              'manifest_path': str(path), 'manifest_sha256': sha_file(path),
              'prepare_complete_sha256': sha_file(spec.ROOT / 'prepare_complete.json'),
              'native_collect_sha256': sha_file(root / 'collect' / 'complete.json'), 'completed_at': now()}
    atomic_json(complete_path, result); spec.budget()
    return result
