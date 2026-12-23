"""Recover and verify all fixed GSM8K questions for real-generation checks."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

from .common import atomic_json, check_lease, read_json, sha_file
from .history_common import MODEL_REVISION
from .history_v2_budget import v2_budget
from .local_cross_layer_request import _check_selected_input, _load_rows

ROOT=Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
LIMIT=24<<30


def prepare(job):
    from .history_data import _task_records, _tokenizer
    root=Path(job['output_dir']).resolve();source=Path(job['source_dir']).resolve()
    if root!=ROOT.resolve() or job.get('revision')!=MODEL_REVISION or job.get('result_limit_bytes')!=LIMIT:
        raise ValueError('Incorrect experiment identity')
    check_lease(job['lease_path']);v2_budget(1<<20,limit_bytes=LIMIT)
    pre=read_json(job['precheck_path']);requests=source/'requests.jsonl'
    if not pre.get('passed') or sha_file(requests)!=pre['requests_sha256']:
        raise ValueError('Existing source inputs do not match precheck')
    rows={r['id']:r for r in _load_rows(requests) if r['dataset']=='gsm8k'}
    if len(rows)!=50:raise ValueError('Expected 50 GSM8K requests')
    tokenizer,proof=_tokenizer(job['model_path'])
    out=root/'inputs';path=out/'gsm8k_50.jsonl';receipt=out/'complete.json'
    if receipt.exists():
        saved=read_json(receipt)
        if (not saved.get('passed') or saved.get('requests_sha256')!=sha_file(requests)
                or saved.get('inputs_sha256')!=sha_file(path) or saved.get('tokenizer')!=proof):
            raise ValueError('Saved input identity changed')
        data=_load_rows(path)
        if {x['id'] for x in data}!=set(rows):raise ValueError('Saved input inventory changed')
        for x in data:
            if _check_selected_input(x['prompt'],rows[x['id']],tokenizer)!=x:
                raise ValueError('Saved text or token IDs changed')
        return saved
    records,source_receipt=_task_records('gsm8k',job['lease_path']);selected={}
    for text,info,rid in records:
        check_lease(job['lease_path'])
        if rid in rows:
            if info!=rows[rid]['source'] or rid in selected:raise ValueError('Source row identity changed')
            selected[rid]=_check_selected_input(text,rows[rid],tokenizer)
    if set(selected)!=set(rows):raise ValueError('Could not recover all 50 original questions')
    out.mkdir(parents=True,exist_ok=True);partial=out/'.gsm8k_50.jsonl.partial'
    with partial.open('w',encoding='utf-8') as f:
        for rid in sorted(selected):f.write(json.dumps(selected[rid],ensure_ascii=False,sort_keys=True)+'\n')
        f.flush();os.fsync(f.fileno())
    check_lease(job['lease_path']);v2_budget(1<<20,limit_bytes=LIMIT);partial.replace(path)
    value={'passed':True,'requests':50,'requests_sha256':sha_file(requests),'inputs_sha256':sha_file(path),
           'tokenizer':proof,'source_receipt':source_receipt,'source_revision':'740312add88f781978c0658806c59bc2815b9866',
           'input_text_and_token_ids_verified':True}
    atomic_json(receipt,value);return value


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
    print(json.dumps(prepare(read_json(a.job)),ensure_ascii=False))


if __name__=='__main__':main()
