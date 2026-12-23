"""Prepare shared, source-pinned prompts without reading training splits.

Generation inputs contain only the selected text. References, solutions and
tests are never selected from task Parquet files. C4 is streamed through a
bounded reader; no complete C4 shard is written to disk.
"""
from __future__ import annotations

import argparse
import errno
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
import urllib.request

from .common import BusinessBusy, ROOT, atomic_json, check_lease, digest, load_requests, now, read_json, sha_file
from .spec import DATASETS, MODELS

TOKENIZER_FILES = ('config.json', 'tokenizer.json', 'tokenizer.model', 'tokenizer_config.json',
                   'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'merges.txt', 'chat_template.jinja')
BYTES_PER_SECOND = 8 << 20
PROTOCOL = 'shared-prompts-native-special-tokens-v1'
C4_SHARDS = tuple(f'en/c4-validation.{index:05d}-of-00008.json.gz' for index in range(8))


def _text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _dependency_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


class RateLimitedReader(io.RawIOBase):
    """One bounded HTTP connection, including backpressure while sleeping."""
    def __init__(self, response, lease_path=None, rate=BYTES_PER_SECOND, max_bytes=None):
        self.response = response
        self.lease_path = lease_path
        self.rate = rate
        self.max_bytes = max_bytes
        self.bytes_read = 0
        self.started = time.monotonic()
        self.next_read_deadline = self.started
        self.hasher = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, target):
        check_lease(self.lease_path)
        block = self.response.read(min(len(target), 64 << 10))
        if not block:
            return 0
        self.bytes_read += len(block)
        if self.max_bytes is not None and self.bytes_read > self.max_bytes:
            raise ValueError('Source exceeds declared bounded download size')
        self.hasher.update(block)
        target[:len(block)] = block
        # Do not accumulate download credit during slow decompression/tokenization.
        self.next_read_deadline = max(self.next_read_deadline, time.monotonic()) + len(block) / self.rate
        deadline = self.next_read_deadline
        while time.monotonic() < deadline:
            check_lease(self.lease_path)
            time.sleep(max(0., min(.25, deadline - time.monotonic())))
        return len(block)


def _open_url(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'moe-am-output-statistics/0.1'})
    return urllib.request.urlopen(request, timeout=20)


def _source_url(spec, filename):
    return f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{filename}"


def _iter_c4(lease_path=None, file_receipts=None):
    spec = DATASETS['c4']
    receipts = file_receipts if file_receipts is not None else []
    for filename in C4_SHARDS:
        check_lease(lease_path)
        url = _source_url(spec, filename)
        rows = 0
        with _open_url(url) as response:
            raw = RateLimitedReader(response, lease_path)
            with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BufferedReader(raw)), encoding='utf-8') as stream:
                for row_index, line in enumerate(stream):
                    if not line.strip():
                        raise ValueError(f'Unexpected empty C4 source row {filename}:{row_index}')
                    record = json.loads(line)
                    if not isinstance(record.get('text'), str):
                        raise ValueError(f'Invalid C4 text at {filename}:{row_index}')
                    rows += 1
                    yield record['text'], {
                        'filename': filename, 'row_index': row_index,
                        'url': record.get('url'), 'timestamp': record.get('timestamp'),
                    }
            receipts.append({'filename': filename, 'url': url, 'rows': rows,
                             'compressed_bytes': raw.bytes_read,
                             'compressed_sha256': raw.hasher.hexdigest()})


def reservoir_unique(records, number, seed, lease_path=None):
    """Algorithm R over nonempty, full-text-distinct source documents."""
    if number < 1:
        raise ValueError('At least one request is required')
    rng = random.Random(seed)
    selected = []
    seen = set()
    counts = {'rows_seen': 0, 'empty_rows': 0, 'duplicate_fulltext_rows': 0, 'unique_documents': 0}
    last_progress = time.monotonic()
    for text, source in records:
        counts['rows_seen'] += 1
        if counts['rows_seen'] % 128 == 1:
            check_lease(lease_path)
        if not isinstance(text, str):
            raise ValueError('Source text must be a string')
        if not text.strip():
            counts['empty_rows'] += 1
            continue
        full_sha = _text_sha(text)
        if full_sha in seen:
            counts['duplicate_fulltext_rows'] += 1
            continue
        seen.add(full_sha)
        counts['unique_documents'] += 1
        item = {'text': text, 'source': dict(source, full_document_sha256=full_sha)}
        if len(selected) < number:
            selected.append(item)
        else:
            slot = rng.randrange(counts['unique_documents'])
            if slot < number:
                selected[slot] = item
        if time.monotonic() - last_progress > 20:
            print(json.dumps({'phase': 'streaming_c4_reservoir', **counts}), flush=True)
            last_progress = time.monotonic()
    if len(selected) != number:
        raise ValueError(f'Only {len(selected)} distinct documents; need {number}')
    selected.sort(key=lambda item: (item['source'].get('filename', ''), item['source'].get('row_index', 0)))
    return selected, counts


def _load_tokenizers(model_paths=None):
    from transformers import AutoTokenizer
    overrides = model_paths or {}
    unknown = set(overrides) - set(MODELS)
    if unknown:
        raise ValueError(f'Unknown tokenizer aliases: {sorted(unknown)}')
    tokenizers, fingerprints = {}, {}
    for alias, spec in MODELS.items():
        path = Path(overrides.get(alias, spec['path'])).resolve()
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        files = {name: sha_file(path / name) for name in TOKENIZER_FILES if (path / name).is_file()}
        if not ('tokenizer.json' in files or 'tokenizer.model' in files):
            raise ValueError(f'Incomplete tokenizer: {alias} at {path}')
        tokenizers[alias] = tokenizer
        fingerprints[alias] = {'path': str(path), 'repo': spec['repo'], 'revision': spec['revision'],
                               'class': type(tokenizer).__module__ + '.' + type(tokenizer).__name__,
                               'files_sha256': files, 'add_special_tokens': True, 'truncation': False}
    return tokenizers, fingerprints


def encode_all(text, tokenizers, lease_path=None):
    outputs = {}
    for alias, tokenizer in tokenizers.items():
        check_lease(lease_path)
        ids = list(tokenizer.encode(text, add_special_tokens=True, truncation=False))
        if not ids or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            raise ValueError(f'Invalid tokenization for {alias}')
        outputs[alias] = ids
    return outputs


def common_prefix(text, tokenizers, maximum=512, lease_path=None):
    """Shorten codepoint prefixes; never assume token count is monotonic."""
    if maximum < 1 or not text.strip():
        raise ValueError('Nonempty text and positive token limit required')
    length = min(len(text), 8192)
    while length > 0:
        prefix = text[:length]
        ids = encode_all(prefix, tokenizers, lease_path)
        largest = max(map(len, ids.values()))
        if largest <= maximum:
            if not prefix.strip():
                raise ValueError('Only whitespace fits the selected common prefix')
            return prefix, ids
        length = min(length - 1, max(1, math.floor(length * maximum / largest) - 1))
    raise ValueError('No nonempty common prefix fits all tokenizers')


def _task_source_rows(dataset, lease_path=None):
    import pyarrow.parquet as pq
    spec = DATASETS[dataset]
    filename = spec['config'] + '/test-00000-of-00001.parquet'
    url = _source_url(spec, filename)
    with _open_url(url) as response:
        reader = RateLimitedReader(response, lease_path, max_bytes=8 << 20)
        payload = io.BufferedReader(reader).read()
        receipt = {'filename': filename, 'url': url, 'bytes': reader.bytes_read,
                   'sha256': reader.hasher.hexdigest()}
    # Selecting only these columns prevents answer/code/test material from entering builders.
    columns = ['question'] if dataset == 'gsm8k' else ['task_id', 'text']
    rows = pq.read_table(io.BytesIO(payload), columns=columns).to_pylist()
    return rows, receipt


def sample_task_rows(rows, dataset, tokenizers, number, seed, maximum=512, lease_path=None):
    if dataset not in ('gsm8k', 'mbpp') or number < 1:
        raise ValueError('A task dataset and a positive sample size are required')
    field = 'question' if dataset == 'gsm8k' else 'text'
    eligible, seen_tasks, seen_prompts, exclusions = [], set(), set(), []
    counts = {'rows_seen': 0, 'empty_rows': 0, 'duplicate_task_rows': 0,
              'duplicate_prompt_rows': 0, 'overlong_rows': 0, 'eligible_rows': 0}
    for row_index, row in enumerate(rows):
        check_lease(lease_path)
        counts['rows_seen'] += 1
        text = row.get(field)
        if not isinstance(text, str):
            raise ValueError(f'Missing {field} at source row {row_index}')
        if not text.strip():
            counts['empty_rows'] += 1
            continue
        task_id = row_index if dataset == 'gsm8k' else row.get('task_id')
        if task_id is None:
            raise ValueError(f'Missing MBPP task_id at source row {row_index}')
        identity, text_sha = str(task_id), _text_sha(text)
        if identity in seen_tasks:
            counts['duplicate_task_rows'] += 1
            continue
        seen_tasks.add(identity)
        if text_sha in seen_prompts:
            counts['duplicate_prompt_rows'] += 1
            continue
        seen_prompts.add(text_sha)
        ids = encode_all(text, tokenizers, lease_path)
        lengths = {alias: len(value) for alias, value in ids.items()}
        if max(lengths.values()) > maximum:
            counts['overlong_rows'] += 1
            exclusions.append({'row_index': row_index, 'task_id': task_id,
                               'reason': 'complete_question_exceeds_common_limit', 'token_counts': lengths})
            continue
        source = {'row_index': row_index, 'task_id': task_id,
                  'filename': DATASETS[dataset]['config'] + '/test-00000-of-00001.parquet',
                  'full_document_sha256': text_sha, 'input_field': field}
        eligible.append({'id': f'{dataset}:test:{identity}', 'prompt': text,
                         'source': source, 'token_ids': ids})
    counts['eligible_rows'] = len(eligible)
    if len(eligible) < number:
        raise ValueError(f'Only {len(eligible)} complete, distinct eligible {dataset} tasks; need {number}')
    return random.Random(seed).sample(eligible, number), dict(counts, exclusions=exclusions)


def _output_path(output_path):
    requested = Path(output_path).absolute()
    try:
        requested.parent.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix='.moe-am-write-probe-', dir=requested.parent)
        os.close(fd)
        Path(probe).unlink()
        return requested, False
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        fallback = ROOT / 'data' / requested.name
        fallback.parent.mkdir(parents=True, exist_ok=True)
        return fallback, True


def _validate_existing(path, manifest, configuration, tokenizers, lease_path=None):
    if manifest.get('passed') is not True or manifest.get('configuration_sha256') != digest(configuration):
        raise ValueError('Existing prompt manifest does not match the pinned preparation configuration')
    if sha_file(path) != manifest.get('jsonl_sha256'):
        raise ValueError('Existing prompt JSONL digest differs from its manifest')
    rows = load_requests(path)
    entries = manifest.get('requests', [])
    if len(rows) != configuration['num_requests'] or len(rows) != len(entries):
        raise ValueError('Existing prompt count differs from manifest')
    for row, entry in zip(rows, entries):
        check_lease(lease_path)
        ids = encode_all(row['prompt'], tokenizers, lease_path)
        if row['id'] != entry.get('id') or _text_sha(row['prompt']) != entry.get('prompt_sha256'):
            raise ValueError('Existing request identity differs from manifest')
        if ids != entry.get('token_ids') or max(map(len, ids.values())) > configuration['max_input_tokens']:
            raise ValueError('Existing prompt tokenizer output differs or exceeds the common length limit')
    if len({entry['source']['full_document_sha256'] for entry in entries}) != len(entries):
        raise ValueError('Existing requests repeat source documents')
    return rows


def _jsonl_bytes(rows):
    return ''.join(json.dumps({'id': row['id'], 'prompt': row['prompt']}, ensure_ascii=False,
                              separators=(',', ':'), sort_keys=True) + '\n' for row in rows).encode('utf-8')


def prepare(dataset, output_path, model_paths=None, num_requests=64, seed=42, max_input_tokens=512, lease_path=None):
    if dataset == 'gsm8k':
        raise ValueError('Retired dataset. Use python3 -B -m moe_am.wc_data for WildChat tiers.')
    if dataset not in DATASETS or num_requests < 1 or max_input_tokens < 1:
        raise ValueError('Unknown dataset or invalid preparation size')
    check_lease(lease_path)
    tokenizers, fingerprints = _load_tokenizers(model_paths)
    if set(tokenizers) != set(MODELS):
        raise ValueError('All three pinned tokenizers are required for shared input validation')
    output, fallback = _output_path(output_path)
    manifest_path = output.with_name(output.name + '.manifest.json')
    pending_path = output.with_name(output.name + '.manifest.pending.json')
    configuration = {'protocol': PROTOCOL, 'dataset': dataset, 'dataset_spec': DATASETS[dataset],
                     'num_requests': num_requests, 'seed': seed, 'max_input_tokens': max_input_tokens,
                     'tokenizers': fingerprints, 'special_tokens': 'native_add_special_tokens_true',
                     'chat_template': False, 'preparation_source_sha256': sha_file(__file__),
                     'spec_source_sha256': sha_file(Path(__file__).with_name('spec.py')),
                     'transformers_version': _dependency_version('transformers'),
                     'c4_prefix_algorithm': 'unicode_prefix_max8192_then_reencode_proportional_shrink'}
    if manifest_path.exists() or output.exists():
        if not output.is_file():
            raise ValueError('Prompt manifest exists without its JSONL; preserve and investigate')
        if manifest_path.exists():
            manifest = read_json(manifest_path)
        elif pending_path.exists():
            manifest = read_json(pending_path)
        else:
            raise ValueError('Existing JSONL has no owned preparation manifest; refusing overwrite')
        _validate_existing(output, manifest, configuration, tokenizers, lease_path)
        if not manifest_path.exists():
            check_lease(lease_path)
            atomic_json(manifest_path, manifest)
        if pending_path.exists():
            pending = read_json(pending_path)
            if pending.get('jsonl_sha256') != manifest.get('jsonl_sha256'):
                raise ValueError('Pending prompt manifest conflicts with committed prompts')
            pending_path.unlink()
        print(json.dumps({'phase': 'prepared_prompts_reused', 'dataset': dataset,
                          'prepared_jsonl': str(output), 'requests': num_requests}), flush=True)
        return output
    if pending_path.exists() and read_json(pending_path).get('configuration_sha256') != digest(configuration):
        raise ValueError('Pending prompt preparation belongs to a different configuration')

    source_files = []
    if dataset == 'c4':
        sampled, audit = reservoir_unique(_iter_c4(lease_path, source_files), num_requests, seed, lease_path)
        selected = []
        for item in sampled:
            check_lease(lease_path)
            prompt, ids = common_prefix(item['text'], tokenizers, max_input_tokens, lease_path)
            source = dict(item['source'], prefix_char_end=len(prompt), full_text_characters=len(item['text']))
            identity = f"c4:en:validation:{Path(source['filename']).name}:{source['row_index']}"
            selected.append({'id': identity, 'prompt': prompt, 'source': source, 'token_ids': ids})
        algorithm = 'Algorithm_R_seeded_uniform_reservoir_over_unique_nonempty_full_documents'
    else:
        rows, file_receipt = _task_source_rows(dataset, lease_path)
        source_files.append(file_receipt)
        selected, audit = sample_task_rows(rows, dataset, tokenizers, num_requests, seed, max_input_tokens, lease_path)
        algorithm = 'seeded_random_sample_without_replacement_after_complete_task_length_filter'
    if len({row['id'] for row in selected}) != num_requests:
        raise ValueError('Sample identities are not distinct')
    rows = [{'id': row['id'], 'prompt': row['prompt']} for row in selected]
    payload = _jsonl_bytes(rows)
    entries = []
    for row in selected:
        ids = row['token_ids']
        entries.append({'id': row['id'], 'prompt_sha256': _text_sha(row['prompt']),
                        'token_ids': ids, 'token_counts': {key: len(value) for key, value in ids.items()},
                        'source': row['source']})
    manifest = {'passed': True, 'created_utc': now(), 'dataset': dataset, 'dataset_spec': DATASETS[dataset],
                'configuration': configuration, 'configuration_sha256': digest(configuration),
                'tokenizers': fingerprints, 'sampling_algorithm': algorithm, 'sampling_audit': audit,
                'source_files': source_files, 'source_row_index_base': 0,
                'jsonl_sha256': hashlib.sha256(payload).hexdigest(), 'request_count': num_requests,
                'unique_full_document_count': len({x['source']['full_document_sha256'] for x in entries}),
                'unique_prompt_count': len({x['prompt_sha256'] for x in entries}),
                'requested_output_path': str(Path(output_path).absolute()), 'actual_output_path': str(output),
                'permission_fallback_used': fallback, 'requests': entries,
                'reference_answers_codes_tests_in_generation_inputs': False,
                'C4_full_shards_saved': False, 'training_split_read': False}
    check_lease(lease_path)
    atomic_json(pending_path, manifest)
    fd, temp = tempfile.mkstemp(prefix='.' + output.name, dir=output.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        check_lease(lease_path)
        os.replace(temp, output)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    _validate_existing(output, manifest, configuration, tokenizers, lease_path)
    check_lease(lease_path)
    atomic_json(manifest_path, manifest)
    pending_path.unlink()
    print(json.dumps({'phase': 'prepared_prompts', 'dataset': dataset, 'prepared_jsonl': str(output),
                      'manifest': str(manifest_path), 'requests': num_requests,
                      'unique_prompts': manifest['unique_prompt_count']}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--num-requests', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-input-tokens', type=int, default=512)
    parser.add_argument('--lease-path', type=Path)
    parser.add_argument('--model-path', action='append', default=[], metavar='ALIAS=PATH')
    args = parser.parse_args()
    overrides = {}
    for value in args.model_path:
        if '=' not in value:
            parser.error('--model-path requires ALIAS=PATH')
        alias, path = value.split('=', 1)
        overrides[alias] = path
    output = args.output or Path('/opt/moe/data/prompts') / DATASETS[args.dataset]['filename']
    try:
        prepare(args.dataset, output, overrides, args.num_requests, args.seed, args.max_input_tokens, args.lease_path)
    except BusinessBusy as error:
        print(json.dumps({'phase': 'interrupted_business', 'error': str(error)}), flush=True)
        raise SystemExit(75)


if __name__ == '__main__':
    main()
