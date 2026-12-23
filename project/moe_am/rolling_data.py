"""Prepare the pinned, independent 300-history/3000-evaluation inputs."""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import sys

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .history_data import _ids_sha, _normal_text, _sha_text, _tokenizer, _url_key, _word_shingles
from .prompts import RateLimitedReader, _open_url
from .rolling_budget import ROOT, EXECUTION, budget
from .local_single_pipeline import MODEL

SEED = 17
LIMIT = 512
MATH_PARTS = ('algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra',
              'number_theory', 'prealgebra', 'precalculus')
SOURCES = {
    'gsm8k': ('openai/gsm8k', '740312add88f781978c0658806c59bc2815b9866'),
    'mbpp': ('google-research-datasets/mbpp', '4bb6404fdc6cacfda99d4ac4205087b89d32030c'),
    'math': ('EleutherAI/hendrycks_math', '21a5633873b6a120296cce3e2df9d5550074f4a3'),
    'apps': ('codeparrot/apps', 'cb34737fdeb05ab0db1c6cc390e505e3c002cce1'),
}
OLD = Path('/opt/moe/data/results/local_cross_layer_noextra_v1/inputs/gsm8k_50.jsonl')


class Distinct:
    """Incremental exact/near-duplicate rejection, using the old 5-gram rule."""
    def __init__(self):
        self.texts, self.urls, self.ids = set(), set(), set()
        self.shingles = []
        self.inverted = defaultdict(list)

    def add(self, text, source_id, url=None):
        normalized = _normal_text(text)
        key = _url_key(url)
        if normalized in self.texts or source_id in self.ids or (key and key in self.urls):
            return False
        grams = _word_shingles(text)
        candidates = set()
        for gram in grams:
            candidates.update(self.inverted.get(gram, ()))
        for idx in candidates:
            other = self.shingles[idx]
            if min(len(grams), len(other))*10 < max(len(grams), len(other))*9:
                continue
            overlap = len(grams & other)
            if overlap*10 >= 9*(len(grams)+len(other)-overlap):
                return False
        idx = len(self.shingles)
        self.texts.add(normalized); self.ids.add(source_id)
        if key: self.urls.add(key)
        self.shingles.append(grams)
        for gram in grams: self.inverted[gram].append(idx)
        return True


def source_identity(name, part, split, number):
    if name in ('apps', 'mbpp'):
        return f'{name}:{number}'  # Dataset IDs are stable across splits.
    return f'{name}:{part}:{split}:{number}'


def download(name, part, split, lease_path):
    """Stream one pinned parquet shard to bounded RAM; never persist source shards."""
    import pyarrow.parquet as pq
    repo, rev = SOURCES[name]
    if name == 'apps':
        filenames = ([f'{part}/apps-{split}.parquet'] if part != 'interview' or split != 'test'
                     else [f'{part}/apps-test-{i:05d}-of-00002.parquet' for i in range(2)])
        columns, field = ['problem_id', 'question', 'url'], 'question'
    else:
        filenames = [f'{part}/{split}-00000-of-00001.parquet']
        columns = {'gsm8k':['question'], 'mbpp':['task_id','text'], 'math':['problem']}[name]
        field = {'gsm8k':'question', 'mbpp':'text', 'math':'problem'}[name]
    for filename in filenames:
        check_lease(lease_path)
        url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}'
        with _open_url(url) as response:
            reader = RateLimitedReader(response, lease_path, max_bytes=512 << 20)
            payload = io.BufferedReader(reader).read()
            receipt = {'repo':repo, 'revision':rev, 'filename':filename,
                       'bytes':reader.bytes_read, 'sha256':reader.hasher.hexdigest()}
        rows = pq.read_table(io.BytesIO(payload), columns=columns).to_pylist()
        del payload
        print(json.dumps({'phase':'data_source_read','source':name,'split':split,
                          'filename':filename,'rows':len(rows)}, ensure_ascii=False), flush=True)
        for index, row in enumerate(rows):
            if index % 128 == 0: check_lease(lease_path)
            number = row.get('problem_id') if name == 'apps' else row.get('task_id') if name == 'mbpp' else index
            if number is None: raise ValueError('Source row lacks its problem ID')
            original = source_identity(name, part, split, number)
            # Preserve the original GSM8K test IDs used by the prior run.
            rid = f'gsm8k:{split}:{number}' if name == 'gsm8k' else f'{name}:{part}:{split}:{number}'
            yield {'id':rid, 'source_id':original, 'source_dataset':repo, 'source_revision':rev,
                   'source':{'filename':filename,'row_index':index,'original_id':number,
                             'input_field':field,'url':row.get('url')}, 'prompt':row.get(field)}, receipt


def eligible(records, domain, role, tokenizer, lease_path, receipts, counters):
    values = []
    for row, receipt in records:
        if not receipts or receipts[-1] != receipt: receipts.append(receipt)
        counters['rows'] += 1
        text = row['prompt']
        if not isinstance(text, str) or not text.strip():
            counters['empty'] += 1; continue
        ids = list(tokenizer.encode(text, add_special_tokens=True, truncation=False))
        if not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError('Tokenizer returned invalid IDs')
        counters['token_length_sum'] += len(ids)
        counters['token_length_max'] = max(counters['token_length_max'],len(ids))
        if len(ids)>LIMIT:
            counters['over_512'] += 1; continue
        row.update(dataset=domain, role=role, input_ids=ids, input_ids_sha256=_ids_sha(ids),
                   text_sha256=_sha_text(text), original_token_length=len(ids),
                   truncated_token_length=len(ids), truncated=False)
        values.append(row)
    return values


def select(pool, count, distinct, *, tag, used_ids, counters, allow_short=False):
    if type(count) is not int or count < 1:
        raise ValueError('Requested selection count must be positive')
    pool = sorted(pool, key=lambda x: x['id'])
    random.Random(f'{SEED}:{tag}').shuffle(pool)
    selected = []
    for row in pool:
        if row['id'] in used_ids or not distinct.add(row['prompt'],row['source_id'],row['source'].get('url')):
            counters['duplicate_or_group_overlap'] += 1; continue
        normalized_sha = hashlib.sha256(_normal_text(row['prompt']).encode()).hexdigest()
        row['document_group'] = 'docgroup-' + normalized_sha[:24]
        row['group_id'] = row['document_group']
        used_ids.add(row['id']); selected.append(row)
        if len(selected) == count: break
    if not allow_short and len(selected) != count:
        raise ValueError(f'{tag}: only {len(selected)} eligible distinct questions; need {count}')
    return selected


def prepare(output_dir=ROOT, lease_path=None):
    root=Path(output_dir)
    if root.resolve()!=ROOT.resolve() or root.is_symlink():
        raise ValueError('Expected the dedicated rolling experiment directory')
    check_lease(lease_path); budget(16 << 20)
    tokenizer, fingerprint = _tokenizer(MODEL)
    sampler_sha = sha_file(__file__)
    if (root/'sampling_audit.json').exists():
        audit=read_json(root/'sampling_audit.json')
        if (audit.get('passed') is not True or audit.get('sampler_sha256') != sampler_sha
                or audit.get('tokenizer') != fingerprint or audit.get('seed') != SEED
                or audit.get('requests_sha256') != sha_file(root/'requests.jsonl')):
            raise ValueError('Previously prepared inputs differ from this sampler')
        return audit
    old = [json.loads(x) for x in OLD.read_text().splitlines() if x.strip()]
    if len(old)!=50 or len({str(x['id']) for x in old})!=50:
        raise ValueError('Prior GSM8K exclusion manifest is incomplete')
    distinct, used = Distinct(), set()
    for row in old:
        distinct.add(row['prompt'], str(row['id'])); used.add(str(row['id']))
    receipts, counters, pools = [], defaultdict(Counter), {}
    checkpoint = EXECUTION/'tmp'/'input_candidates'
    checkpoint.mkdir(parents=True,exist_ok=True)
    checkpoint_identity = digest({'sampler_sha256':sampler_sha,'tokenizer':fingerprint,'sources':SOURCES})
    def gather(name, part, split, domain, role):
        tag=f'{name}:{part}:{split}'
        if tag not in pools:
            saved = checkpoint/(tag.replace(':','_')+'.json')
            if saved.exists():
                item=read_json(saved)
                if (item.get('identity')!=checkpoint_identity or item.get('tag')!=tag
                        or item.get('payload_sha256')!=digest(item.get('rows'))):
                    raise ValueError('Candidate checkpoint differs from sampler')
                pools[tag]=item['rows']; counters[tag].update(item['counters'])
                receipts.extend(item['source_receipts'])
            else:
                prior_count=len(receipts)
                pools[tag]=eligible(download(name,part,split,lease_path),domain,role,tokenizer,
                                    lease_path,receipts,counters[tag])
                item={'identity':checkpoint_identity,'tag':tag,'rows':pools[tag],
                      'payload_sha256':digest(pools[tag]),'counters':dict(counters[tag]),
                      'source_receipts':receipts[prior_count:]}
                budget(16 << 20); check_lease(lease_path); atomic_json(saved,item); budget()
        return pools[tag]
    def choose(pool,n,tag,allow_short=False):
        return select(pool,n,distinct,tag=tag,used_ids=used,counters=counters[tag],allow_short=allow_short)

    selected=[]
    selected += choose(gather('gsm8k','main','test','gsm8k','evaluation'),1000,'gsm8k_eval')
    math_test=[]
    for part in MATH_PARTS: math_test.extend(gather('math',part,'test','math','evaluation'))
    selected += choose(math_test,1000,'math_eval')
    code = choose(gather('mbpp','full','test','code','evaluation'),500,'mbpp_eval',allow_short=True)
    if len(code)>500: raise ValueError('Unexpected MBPP test count')
    needed=1000-len(code)
    extra=choose(gather('apps','introductory','test','code','evaluation'),needed,'apps_intro_eval',allow_short=True)
    code.extend(extra)
    if len(code)<1000:
        code += choose(gather('apps','interview','test','code','evaluation'),1000-len(code),'apps_interview_eval')
    selected += code
    selected += choose(gather('gsm8k','main','train','gsm8k','history'),100,'gsm8k_history')
    math_train=[]
    for part in MATH_PARTS: math_train.extend(gather('math',part,'train','math','history'))
    selected += choose(math_train,100,'math_history')
    selected += choose(gather('mbpp','full','train','code','history'),50,'mbpp_history')
    selected += choose(gather('apps','introductory','train','code','history'),50,'apps_history')
    counts=Counter((row['dataset'],row['role']) for row in selected)
    if any(counts[(d,r)]!=n for d in ('gsm8k','math','code') for r,n in (('evaluation',1000),('history',100))):
        raise ValueError('Dataset counts differ from the fixed protocol')
    root.mkdir(parents=True,exist_ok=True)
    path=root/'requests.jsonl'; tmp=root/'.requests.jsonl.partial'
    ordered=sorted(selected,key=lambda x:(x['dataset'],x['role'],x['id']))
    with tmp.open('w',encoding='utf-8') as stream:
        for row in ordered: stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    check_lease(lease_path); budget(tmp.stat().st_size); tmp.replace(path)
    identity={'seed':SEED,'input_limit':LIMIT,'sources':SOURCES,'tokenizer':fingerprint,
              'sampler_sha256':sampler_sha,
              'previous_gsm8k_sha256':sha_file(OLD),'requests_sha256':sha_file(path)}
    timing={d:sorted(random.Random(f'{SEED}:timing:{d}').sample(
        [r['id'] for r in ordered if r['dataset']==d and r['role']=='evaluation'],20))
        for d in ('gsm8k','math','code')}
    audit={**identity,'identity':digest(identity),'passed':True,'counts':
           {f'{d}:{r}':n for (d,r),n in sorted(counts.items())},'source_receipts':receipts,
           'screening':{name:dict(value) for name,value in sorted(counters.items())},
           'timing_request_ids':timing,'audit_request_ids':{d:timing[d][:5] for d in timing},
           'group_rule':'selected rows pairwise distinct by normalized text/source ID/URL and 5-gram Jaccard >=0.90',
           'completed_at':now()}
    atomic_json(root/'sampling_audit.json',audit)
    import shutil
    shutil.rmtree(checkpoint)
    budget();return audit


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--lease',required=True)
    args=parser.parse_args(); result=prepare(lease_path=args.lease)
    print(json.dumps({'passed':True,'identity':result['identity'],'counts':result['counts']}),flush=True)


if __name__=='__main__': main()
