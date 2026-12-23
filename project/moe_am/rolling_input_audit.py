"""Independent checks of the selected input manifest, without model execution."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from .common import atomic_json, now, read_json, sha_file
from .history_data import _ids_sha, _normal_text, _sha_text
from .rolling_budget import ROOT, budget
from .rolling_data import Distinct, OLD, SEED, SOURCES


def audit():
    path = ROOT/'requests.jsonl'; receipt = read_json(ROOT/'sampling_audit.json')
    if receipt.get('passed') is not True or sha_file(path) != receipt.get('requests_sha256'):
        raise ValueError('Input manifest hash differs from sampling receipt')
    old = [json.loads(x) for x in OLD.read_text().splitlines() if x.strip()]
    if len(old) != 50 or sha_file(OLD) != receipt.get('previous_gsm8k_sha256'):
        raise ValueError('Old GSM8K exclusion file differs')
    seen = Distinct()
    for row in old: seen.add(row['prompt'], str(row['id']))
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    counts, sources, ids, groups = Counter(), Counter(), set(), set()
    for row in rows:
        domain, role = row['dataset'], row['role']
        rid = row['id']; values = row['input_ids']; text = row['prompt']
        if (domain not in ('gsm8k','math','code') or role not in ('history','evaluation')
            or rid in ids or not isinstance(text, str) or not text.strip()
            or not isinstance(values, list) or not 1 <= len(values) <= 512
            or any(type(x) is not int or x < 0 for x in values)
            or row['input_ids_sha256'] != _ids_sha(values) or row['text_sha256'] != _sha_text(text)
            or row['original_token_length'] != len(values) or row['truncated'] is not False):
            raise ValueError('Invalid selected input: '+str(rid))
        expected_group = 'docgroup-' + hashlib.sha256(_normal_text(text).encode()).hexdigest()[:24]
        if (row['document_group'] != expected_group or row['group_id'] != expected_group
                or expected_group in groups
                or not seen.add(text, row['source_id'], row['source'].get('url'))):
            raise ValueError('Input overlaps an existing document group: '+rid)
        matching = [name for name, (repo, rev) in SOURCES.items()
                    if row['source_dataset'] == repo and row['source_revision'] == rev]
        if len(matching) != 1:
            raise ValueError('Unknown source identity: '+rid)
        source = matching[0]
        if ((domain in ('gsm8k','math') and source != domain)
                or (domain == 'code' and source not in ('apps','mbpp'))
                or (role == 'evaluation' and '/test' not in row['source']['filename']
                    and '/apps-test' not in row['source']['filename'])
                or (role == 'history' and '/train' not in row['source']['filename']
                    and '/apps-train' not in row['source']['filename'])):
            raise ValueError('Task or source split differs: '+rid)
        ids.add(rid); groups.add(expected_group); counts[(domain, role)] += 1
        sources[(domain,role,source)] += 1
    if len(rows) != 3300 or any(counts[(d,r)] != n for d in ('gsm8k','math','code')
                                 for r,n in (('history',100),('evaluation',1000))):
        raise ValueError('Requested task counts differ')
    for domain in ('gsm8k','math','code'):
        selected = [r['id'] for r in rows if r['dataset']==domain and r['role']=='evaluation']
        expected = sorted(random.Random(f'{SEED}:timing:{domain}').sample(selected,20))
        if expected != receipt['timing_request_ids'][domain] or expected[:5] != receipt['audit_request_ids'][domain]:
            raise ValueError('Frozen timing or audit subset differs')
    report = {'passed':True, 'checked_at':now(), 'input_sha256':sha_file(path),
              'sampling_audit_sha256':sha_file(ROOT/'sampling_audit.json'),
              'input_count':len(rows), 'old_gsm8k_exclusions':len(old),
              'counts':{':'.join(k):v for k,v in sorted(counts.items())},
              'source_counts':{':'.join(k):v for k,v in sorted(sources.items())},
              'scope':'identity, hash, length and selected-document separation; tokenizer re-encoding not repeated'}
    budget(1<<20); atomic_json(ROOT/'input_audit.json',report)
    return report


if __name__ == '__main__': print(json.dumps(audit(), ensure_ascii=False))
