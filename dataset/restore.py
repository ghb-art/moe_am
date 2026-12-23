"""Offline recovery of the five WildChat splits from pinned Parquet files.

Only local files are accessed. The output directory will contain private data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_SHA = '20cc98c5fc5610f4ba6182fca5662772ed6b608007927324350fc03331418d8d'
PLAN_SHA = '261412c6acb958e8a9b4c92d18ebe813892512e09fb7cb37db15a81122b61014'
ORDER_SHA = 'a9e45476c569289f0914de16ac16032e56f237898a2cdf275ba4fc90088c0bd7'
NAMES = ('d1', 'd2', 'd3', 'history', 'calibration')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_plan():
    manifest = (HERE / 'manifest.json').read_bytes()
    check(sha(manifest) == MANIFEST_SHA, 'Manifest mismatch.')
    meta = json.loads(manifest)
    check(fingerprint(HERE / 'matching.json') == PLAN_SHA, 'Matching index mismatch.')
    check(fingerprint(HERE / 'order.csv') == ORDER_SHA, 'Row index mismatch.')
    plan = json.loads((HERE / 'matching.json').read_bytes())
    splits, groups, shards = (plan[k] for k in ('sets', 'groups', 'shards'))
    check(len(groups) == 1714 and len(shards) == 72, 'Invalid plan dimensions.')
    check(all(re.fullmatch(r'data/train-[0-9]{5}-of-00086\.parquet', s['path']) for s in shards),
          'Invalid shard path.')
    check(len({s['path'] for s in shards}) == len(shards), 'Repeated shard.')
    keys = [key for group in groups for shard, key in group]
    check(len(keys) == len(set(keys)) == 1843 and all(groups), 'Invalid source groups.')
    check({s for group in groups for s, _ in group} == set(range(len(shards))), 'Shard list mismatch.')
    check(splits['d3'] + splits['history'] + splits['calibration'] == list(range(len(groups))),
          'Overlapping cohorts.')
    with (HERE / 'order.csv').open(encoding='utf-8', newline='') as stream:
        order = list(csv.DictReader(stream))
    check([int(row['group_index']) for row in order] == list(range(len(groups))), 'Order mismatch.')
    for name in NAMES:
        chosen = splits[name]
        pos = {g: str(i) for i, g in enumerate(chosen)}
        check(len(pos) == len(chosen) == meta['sets'][name]['count'], f'{name} size mismatch.')
        check(all(row[name + '_index'] == pos.get(i, '') for i, row in enumerate(order)),
              f'{name} row mapping mismatch.')
        counts = Counter(order[i]['category'] for i in chosen)
        check(counts == meta['sets'][name]['categories'], f'{name} category mismatch.')
    for a, b in (('d1', 'd2'), ('d2', 'd3')):
        selected = set(splits[a])
        check([i for i in splits[b] if i in selected] == splits[a], f'{a} is not nested in {b}.')
    return meta, plan


def matched_rows(path, shard, wanted):
    """Scan only the first user message for matching. Keep metadata only on hits."""
    import pyarrow.parquet as pq

    columns = ['conversation', 'conversation_hash', 'language']
    row_base = 0
    remaining = set(wanted)
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=256, columns=columns, use_threads=False):
            chats = batch.column('conversation')
            offsets = chats.offsets.to_pylist()
            messages = chats.values
            roles = messages.field('role').to_pylist()
            contents = messages.field('content')
            for i in range(batch.num_rows):
                if not chats[i].is_valid:
                    continue
                first = next((j for j in range(offsets[i], offsets[i + 1]) if roles[j] == 'user'), None)
                if first is None:
                    continue
                text = contents[first].as_py()
                if not isinstance(text, str):
                    continue
                row = row_base + i
                key = sha(packed([shard, row, text]))
                if key not in remaining:
                    continue
                msg = messages[first].as_py()
                language = msg.get('language') or batch.column('language')[i].as_py()
                turns = messages.field('turn_identifier').slice(
                    offsets[i], offsets[i + 1] - offsets[i]).to_pylist()
                yield key, {
                    'text': text, 'language': language, 'shard': shard, 'row_index': row,
                    'first_user_turn_identifier': str(msg.get('turn_identifier') or ''),
                    'turn_identifiers': sorted({str(t) for t in turns if t is not None and str(t).strip()}),
                    'conversation_hash': batch.column('conversation_hash')[i].as_py(),
                }
                remaining.remove(key)
                if not remaining:
                    return
            row_base += batch.num_rows
    check(not remaining, f'{shard} missing {len(remaining)} selected rows.')


def scan(root, plan):
    targets = defaultdict(set)
    for group in plan['groups']:
        for shard, key in group:
            targets[shard].add(key)
    records = {}
    for i, shard in enumerate(plan['shards']):
        name = shard['path']
        path = root / name
        check(path.is_file(), f'Missing shard {name}.')
        check(path.stat().st_size == shard['bytes'] and fingerprint(path) == shard['sha256'],
              f'Unexpected Parquet version for {name}.')
        records.update(matched_rows(path, name, targets[i]))
        print(f"Checked {i + 1}/{len(plan['shards'])} shards, matched {len(records)} rows.", flush=True)
    return records


def assemble(meta, plan, matches, tokenizer):
    from _labels import classify

    def record_id(item):
        return 'wildchat:' + digest([meta['revision'], item['shard'], item['row_index'],
                                     item['first_user_turn_identifier']])[:24]

    result = []
    evaluation = set(plan['sets']['d3'])
    for index, group in enumerate(plan['groups']):
        rows = [matches[key] for _, key in group]
        row = rows[0]
        text = row['text']
        ids = tokenizer.encode(text, add_special_tokens=True).ids
        check(1 <= len(ids) <= 512, 'Unexpected input length.')
        category, evidence, topic = classify(text)
        quality = dict(passed=True, first_user_only=True, language=row['language'])
        if category is None:
            check(evidence == 'unclassified_or_context_ambiguous', 'Unexpected recall category.')
            category, topic = 'chat', 'chat_recall'
            evidence = 'recall only; manual input review required'
            method = 'paper1600-chat-recall-v1'
            prefix = 'wildchat-merged-group-'
        else:
            method = 'first-user-explicit-intent-v4'
            quality['rule_version'] = method
            prefix = 'wildchat-group-'
        source = {k: v for k, v in row.items() if k not in ('text', 'language')}
        source.update(repo=meta['repo'], revision=meta['revision'])
        normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
        result.append(dict(
            id=record_id(row), dataset='wildchat', category=category, domain=category,
            prompt=text, input_ids=ids, input_ids_sha256=sha(packed(ids)),
            text_sha256=sha(text.encode()), normalized_text_sha256=sha(normalized.encode()),
            original_token_length=len(ids), truncated_token_length=len(ids), truncated=False,
            length_bin=next(i for i, limit in enumerate((64, 128, 256, 512)) if len(ids) <= limit),
            topic=topic, source=source, quality=quality,
            classification=dict(method=method, evidence=evidence, topic=topic),
            document_group=prefix + digest(sorted(map(record_id, rows)))[:24],
            group_member_count=len(rows), split='paper1600' if index in evaluation else 'paper1600_reserve',
            semantic_review_status='accepted_input_only_review' if index in evaluation else 'pending',
        ))
        if str(index) in plan['review_order']:
            result[-1]['review_order'] = plan['review_order'][str(index)]
    return result


def verify(folder, meta):
    check(fingerprint(folder / 'manifest.json') == MANIFEST_SHA, 'Manifest file mismatch.')
    for name in NAMES:
        check(fingerprint(folder / (name + '.jsonl')) == meta['sets'][name]['sha256'],
              f'{name} checksum mismatch.')
    print('Verified all five JSONL files and the manifest byte for byte.')


def write_checked(output, meta, plan, records):
    output = output.absolute()
    check(not output.exists() and not output.is_symlink(), 'Choose a new output directory.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / 'inputs'
        folder.mkdir(mode=0o700)
        (folder / 'manifest.json').write_bytes((HERE / 'manifest.json').read_bytes())
        for name in NAMES:
            selected = [records[i] for i in plan['sets'][name]]
            check(digest([r['id'] for r in selected]) == meta['sets'][name]['order'],
                  f'{name} order mismatch.')
            (folder / (name + '.jsonl')).write_bytes(b''.join(packed(row) + b'\n' for row in selected))
        verify(folder, meta)
        folder.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='WildChat checkout containing data/train-*.parquet')
    parser.add_argument('--tokenizer', type=Path, help='Local DeepSeek-V2-Lite tokenizer.json')
    parser.add_argument('--output', type=Path, help='New private directory for the reconstructed inputs')
    parser.add_argument('--verify', type=Path, help='Verify an existing input directory')
    parser.add_argument('--list-shards', action='store_true', help='Print required relative paths')
    options = parser.parse_args()
    os.umask(0o077)
    meta, plan = read_plan()
    build = any((options.source, options.tokenizer, options.output))
    if sum(map(bool, [build, options.list_shards, options.verify])) > 1:
        parser.error('Choose one mode.')
    if options.list_shards:
        for shard in plan['shards']:
            print(shard['path'])
    elif options.verify:
        verify(options.verify, meta)
    elif build:
        if not all((options.source, options.tokenizer, options.output)):
            parser.error('Rebuilding requires --source, --tokenizer and --output.')
        check(not options.output.exists(), 'Choose a new output directory.')
        check(fingerprint(options.tokenizer) == plan['tokenizer']['sha256'], 'Wrong tokenizer.json.')
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(options.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        rows = scan(options.source, plan)
        records = assemble(meta, plan, rows, tokenizer)
        write_checked(options.output, meta, plan, records)
    else:
        print('Verified the offline index, row order, nested tiers and category counts.')
        print('No input data was read. Use --help to rebuild or verify local files.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f'Input recovery failed ({type(exc).__name__}): {exc}')
