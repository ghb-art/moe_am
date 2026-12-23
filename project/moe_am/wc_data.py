"""Fixed nested WildChat tiers. Preserve the reviewed 80/1600 cohorts and their order."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import atomic_json, digest, read_json, sha_file

ROOT = Path('/opt/moe/data/results/wc_only_v1')
INPUTS = ROOT / 'inputs'
SOURCE = ROOT.parent/'deepseek_paper_wildchat1600_v1/inputs'
SEALS = {
    'main': '59b08f9e7bd69230a66d1c13d3a7b517fe0d03ae2ffafbc0d1be3982efc88d1d',
    'repeat80': 'e664d135fc67b1e224b52130e5fac974c7153e77c88af32fb69681948ac098e1',
    'reserves': 'dec41202112eb281bb08f15f5afd9ba6cccddd65b292806e11cff6bf8a14e276',
}
REVISION = '264a684493dd7740541fa23a5310580a86b6f609'
REPO = 'yuntian-deng/WildChat-4.8M'
TAGS = ('knowledge','math','code','writing','summary','translation','planning','chat')
SIZES = dict(d1=80, d2=400, d3=1600, history=64, calibration=50)
MANIFEST = '20cc98c5fc5610f4ba6182fca5662772ed6b608007927324350fc03331418d8d'


def keys(r):
    return (r['id'], r['document_group'], r['source']['conversation_hash'], r['normalized_text_sha256'],
            r['input_ids_sha256'], ' '.join(r['prompt'].split()).casefold())


def check(name, rows):
    counts = Counter(r['category'] for r in rows)
    if len(rows) != SIZES[name] or set(counts) != set(TAGS) or max(counts.values())-min(counts.values()) > 1:
        raise ValueError('Invalid tier or calibration allocation: '+name)
    if not all(len(set(col)) == len(rows) for col in zip(*map(keys, rows))):
        raise ValueError('Duplicate WildChat item in '+name)
    for row in rows:
        src = row['source']
        ids = row['input_ids']
        if (src['repo'] != REPO or src['revision'] != REVISION or row['dataset'] != 'wildchat'
                or not row['id'].startswith('wildchat:') or not row['prompt'].strip()
                or not row['quality']['passed'] or not row['quality']['first_user_only'] or row['truncated']
                or row['text_sha256'] != sha256(row['prompt'].encode()).hexdigest()
                or not 1 <= len(ids) <= 512 or any(type(t) is not int or t < 0 for t in ids)
                or row['input_ids_sha256'] != sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
                or (name.startswith('d') and row['semantic_review_status'] != 'accepted_input_only_review')):
            raise ValueError('Invalid WildChat provenance, text or tokens: '+row['id'])


def validate(sets):
    for name in SIZES:
        check(name, sets[name])
    for small,big in (('d1','d2'),('d2','d3')):
        selected = {r['id'] for r in sets[small]}
        if [r for r in sets[big] if r['id'] in selected] != sets[small]:
            raise ValueError('Non-nested tier: '+small)
    joined = sets['d3'] + sets['history'] + sets['calibration']
    if any(len(set(col)) != len(joined) for col in zip(*map(keys,joined))):
        raise ValueError('WildChat history, calibration and evaluation overlap')


def select():
    def read(key):
        path = SOURCE/(key+'.jsonl')
        if sha_file(path) != SEALS[key]:
            raise ValueError('Frozen source changed: '+key)
        return list(map(json.loads,path.read_bytes().splitlines()))
    full,small,reserve = read('main'),read('repeat80'),read('reserves')
    def rank(row):
        return sha256(('wc-only-v1:17:'+row['id']).encode()).digest()
    chosen = {r['id'] for r in small}
    for tag in TAGS:
        pool = [r for r in full if r['category']==tag and r['id'] not in chosen]
        chosen.update(r['id'] for r in sorted(pool,key=rank)[:40])
    sets = dict(d1=small,d2=[r for r in full if r['id'] in chosen],d3=full)
    used = [set(col) for col in zip(*map(keys,full))]
    for name in ('history','calibration'):
        subset = []
        for i in range(SIZES[name]):
            tag = TAGS[i%8]
            for row in sorted((r for r in reserve if r['category']==tag),key=rank):
                if row['truncated'] or not (16 if name=='history' else 4)<=len(row['input_ids'])<=256:
                    continue
                k = keys(row)
                if any(key in seen for key,seen in zip(k,used)):
                    continue
                subset.append(row)
                for key,seen in zip(k,used):
                    seen.add(key)
                break
        sets[name]=subset
    # Frozen substitutions verified with both tokenizers for distinct full 16-token prefixes.
    # Zero-based offsets in the SHA-256-pinned reserve. Keep IDs local.
    replacements = {reserve[i]['id']:reserve[j]['id']
                    for i, j in ((4647, 4198), (4614, 4711), (714, 112))}
    by_id = {r['id']:r for r in reserve}
    sets['history'] = [by_id[replacements.get(r['id'],r['id'])] for r in sets['history']]
    validate(sets)
    return sets


def build():
    sets=select()
    ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder=Path(tmp)/'inputs'
        folder.mkdir(mode=0o700)
        records={}
        for name,rows in sets.items():
            file=folder/(name+'.jsonl')
            body=b''.join(json.dumps(row,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()+b'\n' for row in rows)
            if name in ('d1','d3'):
                body=(SOURCE/('main.jsonl' if name=='d3' else 'repeat80.jsonl')).read_bytes()
            file.write_bytes(body)
            file.chmod(0o600)
            if list(map(json.loads, body.splitlines())) != rows:
                raise ValueError(name)
            records[name]=dict(sha256=sha_file(file), count=len(rows), categories=dict(Counter(r['category'] for r in rows)),
                               order=digest([r['id'] for r in rows]))
        atomic_json(folder/'manifest.json',dict(repo=REPO,revision=REVISION,source_files=SEALS,sets=records,
                    selection='wc-only-v1:17; d1 plus 40 SHA256-ranked per class in d3 order; independent reserve'))
        seal=sha_file(folder/'manifest.json')
        if MANIFEST and seal!=MANIFEST:
            raise ValueError('Unexpected regenerated manifest')
        if not INPUTS.exists():
            os.rename(folder,INPUTS)
        elif sha_file(INPUTS/'manifest.json')!=seal:
            raise ValueError('Existing data differs')
    return seal


def load(name):
    if name not in SIZES or sha_file(INPUTS/'manifest.json')!=MANIFEST:
        raise ValueError('Unknown tier or changed WildChat manifest')
    entry=read_json(INPUTS/'manifest.json')['sets'][name]
    path=INPUTS/(name+'.jsonl')
    if sha_file(path)!=entry['sha256']:
        raise ValueError('WildChat tier changed: '+name)
    rows=list(map(json.loads,path.read_bytes().splitlines()))
    check(name,rows)
    return rows


if __name__=='__main__':
    print(build())
    if MANIFEST:
        validate({name:load(name) for name in SIZES})
