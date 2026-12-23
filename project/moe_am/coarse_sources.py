"""Pinned local data readers and CPU-only sampling for coarse history banks.

No network, credential access, dataset scripts, model imports, or experiments
run here.  A caller supplies locally authorized source files and a tokenizer
callback which applies the actual model's native special-token rules.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata


SEED = 17
MAX_INPUT_TOKENS = 512
REQUESTS_PER_SOURCE = 100
QUOTA_RULE = 'one per nonempty stratum, then capacity-proportional largest remainder'
MATH_SUBJECTS = ('Algebra', 'Counting & Probability', 'Geometry', 'Intermediate Algebra',
                 'Number Theory', 'Prealgebra', 'Precalculus')
DIFFICULTIES = ('easy', 'medium', 'hard')
SOURCES = {
    'lmsys': {
        'repo': 'lmsys/lmsys-chat-1m',
        'revision': '200748d9d3cddcc9d782887541057aca0b18c5da',
        'config': 'default', 'split': 'train', 'gated': True,
        'language': 'English', 'input_rule': 'first user message only; no assistant or later turn',
        'columns': ('conversation_id', 'conversation', 'language', 'model', 'redacted'),
        'stratification': 'none',
    },
    'math500': {
        'repo': 'HuggingFaceH4/MATH-500',
        'revision': '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be',
        'config': 'default', 'split': 'test', 'gated': False,
        'input_rule': 'problem only', 'columns': ('problem', 'subject', 'level', 'unique_id'),
        'stratification': 'subject x level1..5',
    },
    'livecodebench': {
        'repo': 'livecodebench/code_generation_lite',
        'revision': '0fe84c3912ea0c4d4a78037083943e8f0c4dd505',
        'config': 'release_v6', 'version_tag': 'release_v6', 'split': 'test', 'gated': False,
        'scenario': 'code_generation', 'input_rule': 'question_content only',
        'columns': ('question_content', 'platform', 'question_id', 'contest_id',
                    'contest_date', 'difficulty'),
        'files': ('test.jsonl', 'test2.jsonl', 'test3.jsonl', 'test4.jsonl', 'test5.jsonl', 'test6.jsonl'),
        'stratification': 'easy / medium / hard',
    },
}


class SampleShortage(ValueError):
    """Includes machine-readable exclusion counts rather than lowering criteria."""
    def __init__(self, source, requested, available, counts):
        self.source, self.requested, self.available = source, requested, available
        self.counts = dict(counts)
        super().__init__(f'{source}: need {requested} eligible distinct requests, have {available}; '
                         + json.dumps(self.counts, sort_keys=True))


def normalize_text(text):
    """Match the existing dedup convention while preserving numeric tokens."""
    if not isinstance(text, str):
        raise ValueError('Expected complete source text')
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def input_ids_sha(ids):
    return text_sha(json.dumps(ids, separators=(',', ':')))


def word_5grams(text):
    words = re.findall(r'\w+', normalize_text(text), flags=re.UNICODE)
    return {tuple(words[i:i + 5]) for i in range(max(0, len(words) - 4))}


def _source(source):
    if source not in SOURCES:
        raise ValueError('Unknown fixed source: ' + str(source))
    return SOURCES[source]


def _nonempty_id(value, field):
    if not isinstance(value, (str, int)) or isinstance(value, bool) or not str(value).strip():
        raise ValueError('Missing or invalid source identity: ' + field)
    return str(value)


def _standardize(source, row, index):
    """Return (input-only record, None), or (None, explicit filter reason)."""
    cfg = _source(source)
    if not isinstance(row, dict):
        raise ValueError(f'{source} row {index} is not an object')
    extra = {}
    if source == 'lmsys':
        if not isinstance(row.get('language'), str) or row['language'].strip().casefold() != 'english':
            return None, 'not_english'
        identity = _nonempty_id(row.get('conversation_id'), 'conversation_id')
        messages = row.get('conversation')
        if not isinstance(messages, list):
            raise ValueError('LMSYS conversation is not a message list')
        first = next((item for item in messages if isinstance(item, dict) and item.get('role') == 'user'), None)
        if first is None:
            return None, 'no_user_message'
        # An empty initial user turn is not replaced with a later contextual turn.
        text = first.get('content')
        extra = {'conversation_id': identity, 'language': 'English',
                 'model': row.get('model'), 'redacted': row.get('redacted')}
        stratum = ('all',)
    elif source == 'math500':
        identity = _nonempty_id(row.get('unique_id'), 'unique_id')
        subject, level = row.get('subject'), row.get('level')
        if subject not in MATH_SUBJECTS or type(level) is not int or level not in range(1, 6):
            raise ValueError('MATH-500 subject/level is outside the fixed schema')
        text = row.get('problem')
        extra = {'unique_id': identity, 'subject': subject, 'level': level}
        stratum = (subject, level)
    else:
        platform = _nonempty_id(row.get('platform'), 'platform').casefold()
        question_id = _nonempty_id(row.get('question_id'), 'question_id')
        difficulty = row.get('difficulty')
        if difficulty not in DIFFICULTIES:
            raise ValueError('LiveCodeBench difficulty is outside easy/medium/hard')
        identity = platform + ':' + question_id
        text = row.get('question_content')
        extra = {'platform': platform, 'question_id': question_id, 'difficulty': difficulty,
                 'contest_id': row.get('contest_id'), 'contest_date': row.get('contest_date'),
                 'scenario': 'code_generation', 'version_tag': 'release_v6'}
        stratum = (difficulty,)
    if not isinstance(text, str):
        raise ValueError(f'{source} row {index} has no string input text')
    if not text.strip():
        return None, 'empty_input'
    normalized_sha = text_sha(normalize_text(text))
    source_info = {'repo': cfg['repo'], 'revision': cfg['revision'], 'config': cfg['config'],
                   'split': cfg['split'], 'source_id': identity, 'row_index': index, **extra}
    local = row.get('_local_source')
    if isinstance(local, dict):
        source_info['local_file'] = local.get('path')
        source_info['local_row_index'] = local.get('row_index')
    rid = source + ':' + identity
    return {'id': rid, 'source_id': identity, 'dataset': source, 'domain': source,
            'prompt': text, 'text_sha256': text_sha(text), 'normalized_text_sha256': normalized_sha,
            'document_group': 'text-' + normalized_sha, 'source_group': rid,
            'source': source_info, 'stratum': list(stratum), '_source_order': index}, None


def iter_standardized(source, records, counters=None):
    """Yield input-only records in the supplied fixed source order."""
    _source(source)
    counts = counters if counters is not None else Counter()
    for index, record in enumerate(records):
        counts['source_rows'] += 1
        row, reason = _standardize(source, record, index)
        if row is None:
            counts[reason] += 1
        else:
            counts['standardized_rows'] += 1
            yield row


def iter_local_records(source, paths):
    """Read local files only, projecting away answers/tests for Parquet.

    File order is canonicalized; rows retain their original file/row metadata.
    JSON arrays are intended for small inputs; large sources should use JSONL
    or Parquet.  No remote dataset code or private-test deserializer is called.
    """
    cfg = _source(source)
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files = [Path(path) for path in paths]
    if not files or len({str(p.resolve()) for p in files}) != len(files):
        raise ValueError('Need distinct explicit local source files')
    order = {name: i for i, name in enumerate(cfg.get('files', ()))}
    files.sort(key=lambda p: (order.get(p.name, len(order)), str(p)))
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        suffix = path.suffix.casefold()
        if suffix == '.parquet':
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(path)
            row_index = 0
            for batch in parquet.iter_batches(batch_size=128, columns=list(cfg['columns']), use_threads=False):
                for item in batch.to_pylist():
                    item['_local_source'] = {'path': str(path.resolve()), 'row_index': row_index}
                    row_index += 1
                    yield item
        elif suffix in ('.jsonl', '.ndjson'):
            with path.open(encoding='utf-8') as stream:
                for line_index, line in enumerate(stream):
                    if not line.strip():
                        raise ValueError(f'Empty source JSONL line: {path}:{line_index + 1}')
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError('Source JSONL line must be an object')
                    # Strip unwanted columns immediately; do not retain tests/answers.
                    item = {key: item.get(key) for key in cfg['columns']}
                    item['_local_source'] = {'path': str(path.resolve()), 'row_index': line_index}
                    yield item
        elif suffix == '.json':
            with path.open(encoding='utf-8') as stream:
                records = json.load(stream)
            if not isinstance(records, list):
                raise ValueError('Local JSON source must be an array of records')
            for index, item in enumerate(records):
                if not isinstance(item, dict):
                    raise ValueError('Source JSON row must be an object')
                record = {key: item.get(key) for key in cfg['columns']}
                record['_local_source'] = {'path': str(path.resolve()), 'row_index': index}
                yield record
        else:
            raise ValueError('Only local JSON/JSONL/Parquet source files are supported: ' + str(path))


class EvaluationExclusion:
    """Small fixed evaluation set, including exact numeric-preserving 5-grams."""
    def __init__(self, records=()):
        self.ids, self.normalized, self.input_hashes = set(), set(), set()
        self.grams = []
        self.inverted = {}
        for row in records:
            text = next((row[k] for k in ('prompt', 'question', 'problem', 'text')
                         if isinstance(row.get(k), str)), None)
            if text is None or not text.strip():
                raise ValueError('Evaluation exclusions require complete prompt text for near-duplicate checks')
            if row.get('id') is not None:
                self.ids.add(str(row['id']))
            self.normalized.add(text_sha(normalize_text(text)))
            if row.get('input_ids') is not None:
                self.input_hashes.add(input_ids_sha(_validate_ids(row['input_ids'])))
            grams = word_5grams(text)
            index = len(self.grams)
            self.grams.append(grams)
            for gram in grams:
                self.inverted.setdefault(gram, set()).add(index)

    def reason(self, row, ids_hash):
        if row['id'] in self.ids:
            return 'excluded_evaluation_id'
        if row['normalized_text_sha256'] in self.normalized:
            return 'excluded_evaluation_text'
        if ids_hash in self.input_hashes:
            return 'excluded_evaluation_input_ids'
        grams = word_5grams(row['prompt'])
        possible = set()
        for gram in grams:
            possible.update(self.inverted.get(gram, ()))
        for index in sorted(possible):
            other = self.grams[index]
            if min(len(grams), len(other)) * 10 < max(len(grams), len(other)) * 9:
                continue
            if len(grams & other) * 10 >= len(grams | other) * 9:
                return 'excluded_evaluation_near_duplicate'
        return None


def _validate_ids(value):
    if isinstance(value, dict):
        value = value.get('input_ids')
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError('Tokenizer callback must return actual nonempty flat input IDs')
    ids = list(value)
    if any(type(x) is not int or x < 0 for x in ids):
        raise ValueError('Tokenizer callback returned invalid input IDs')
    return ids


def allocate_quotas(counts, number):
    """Cover every populated stratum, then distribute by remaining capacity."""
    if type(number) is not int or number < 1:
        raise ValueError('Requested sample size must be a positive integer')
    keys = sorted(counts)
    if not keys or any(type(counts[k]) is not int or counts[k] < 1 for k in keys):
        raise ValueError('Stratum counts must be positive integers')
    if sum(counts.values()) < number:
        raise ValueError('Insufficient total stratum capacity')
    if len(keys) > number:
        raise ValueError('Sample size cannot cover all nonempty strata')
    quotas = {key: 1 for key in keys}
    remaining = number - len(keys)
    capacity = sum(counts[k] - 1 for k in keys)
    if remaining:
        remainders = {}
        for key in keys:
            numerator = remaining * (counts[key] - 1)
            extra, residue = divmod(numerator, capacity)
            quotas[key] += extra
            remainders[key] = residue
        leftover = number - sum(quotas.values())
        for key in sorted(keys, key=lambda k: (-remainders[k], k))[:leftover]:
            quotas[key] += 1
    if sum(quotas.values()) != number or any(quotas[k] > counts[k] for k in keys):
        raise AssertionError('Stratified sample allocation is inconsistent')
    return quotas


def _rng(source, stratum, stage, seed):
    body = json.dumps([seed, source, list(stratum), stage], separators=(',', ':'))
    return random.Random(int.from_bytes(hashlib.sha256(body.encode()).digest()[:16], 'big'))


def sample_source(source, records, tokenize, evaluation=(), number=REQUESTS_PER_SOURCE,
                  seed=SEED, maximum=MAX_INPUT_TOKENS):
    """Return (requests, audit), independently for exactly one named source.

    ``tokenize(text)`` supplies actual flat IDs with native special tokens.
    No truncation/decode/re-encode is performed.  Each stratum maintains a
    bounded Algorithm-R reservoir; its final quota is sampled from that
    reservoir, which avoids prefix bias when the stratum has <100 rows.
    All old evaluation prompts remain unavailable for library membership.
    """
    cfg = _source(source)
    if seed != SEED or type(number) is not int or number < 1 or maximum != MAX_INPUT_TOKENS:
        raise ValueError('Seed17 and complete inputs <=512 tokens are fixed; sample size must be positive')
    exclusion = evaluation if isinstance(evaluation, EvaluationExclusion) else EvaluationExclusion(evaluation)
    counts, stratum_counts, reservoirs, randoms = Counter(), Counter(), {}, {}
    seen_source, seen_normalized, seen_inputs = set(), set(), set()
    length_sum, length_min, length_max = 0, None, None
    for row in iter_standardized(source, records, counts):
        if row['source_id'] in seen_source:
            counts['duplicate_source_identity'] += 1
            continue
        seen_source.add(row['source_id'])
        ids = _validate_ids(tokenize(row['prompt']))
        length_sum += len(ids)
        length_min = len(ids) if length_min is None else min(length_min, len(ids))
        length_max = len(ids) if length_max is None else max(length_max, len(ids))
        counts['encoded_rows'] += 1
        if len(ids) > maximum:
            counts['over512_full_input'] += 1
            continue
        ids_hash = input_ids_sha(ids)
        reason = exclusion.reason(row, ids_hash)
        if reason:
            counts[reason] += 1
            continue
        normalized = row['normalized_text_sha256']
        if normalized in seen_normalized:
            counts['duplicate_normalized_text'] += 1
            continue
        if ids_hash in seen_inputs:
            counts['duplicate_input_ids'] += 1
            continue
        seen_normalized.add(normalized); seen_inputs.add(ids_hash)
        counts['eligible_rows'] += 1
        row.update(input_ids=ids, input_ids_sha256=ids_hash, token_count=len(ids),
                   original_token_length=len(ids), truncated_token_length=len(ids), truncated=False,
                   special_tokens='caller supplied native encoding; no decode/re-encode')
        key = tuple(row['stratum'])
        stratum_counts[key] += 1
        reservoir = reservoirs.setdefault(key, [])
        if key not in randoms:
            randoms[key] = _rng(source, key, 'reservoir', seed)
        generator = randoms[key]
        if len(reservoir) < number:
            reservoir.append(row)
        else:
            slot = generator.randrange(stratum_counts[key])
            if slot < number:
                reservoir[slot] = row
    if counts['eligible_rows'] < number:
        raise SampleShortage(source, number, counts['eligible_rows'], counts)
    quotas = allocate_quotas(stratum_counts, number)
    chosen = []
    for key in sorted(quotas):
        chosen.extend(_rng(source, key, 'quota_selection', seed).sample(reservoirs[key], quotas[key]))
    chosen.sort(key=lambda row: row['_source_order'])
    selected = [{key: value for key, value in row.items() if key != '_source_order'} for row in chosen]
    strata = [{'stratum': list(key), 'eligible': stratum_counts[key], 'quota': quotas[key],
               'reservoir_rows': len(reservoirs[key])} for key in sorted(quotas)]
    audit = {'passed': True, 'source': source, 'configuration': dict(cfg), 'seed': seed,
             'requested': number, 'selected': len(selected), 'maximum_input_tokens': maximum,
             'input_policy': 'complete source input only; long inputs excluded, never truncated',
             'quota_rule': QUOTA_RULE, 'counts': dict(counts), 'strata': strata,
             'sampling': 'fixed source order, per-stratum Algorithm R then seeded quota subsampling',
             'encoded_length_min': length_min, 'encoded_length_max': length_max,
             'encoded_length_mean': length_sum / counts['encoded_rows'] if counts['encoded_rows'] else None,
             'evaluation_exclusion_count': len(exclusion.grams),
             'near_duplicate_rule': 'numeric-preserving normalized word 5-gram Jaccard >=0.90',
             'selected_ids': [row['id'] for row in selected],
             'selected_normalized_text_sha256': [row['normalized_text_sha256'] for row in selected],
             'tokenizer_callback_responsibility': 'native special-token rules, no truncation',
             'source_access': 'local authorized files only; no authentication or terms acceptance performed'}
    return selected, audit
