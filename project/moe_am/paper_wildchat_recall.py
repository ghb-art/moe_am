"""Input-only bounded recall of additional WildChat chat candidates.

This broadens *candidate retrieval only*.  Every retained record remains
pending an explicit semantic review; neither generation nor routing is read.
Grouping covers all retained old pool records, saved turn aliases and every
new recalled record, including duplicate/near-duplicate bridges.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .coarse_sources import input_ids_sha, normalize_text, text_sha
from .paper_wildchat_data import OLD, ROOT, read_rows
from .wildchat_data import (REPO, REVISION, GroupPool, RangeReader, classify,
                            length_bin, quality_reason)

OUT = ROOT/'inputs'/'chat_recall'
DATA_MOUNT = Path('/opt/moe/data')
TARGET = 256
CHECKPOINT_ROWS = 8192
BUDGET_RESERVE = 128 << 20
RECALL = re.compile(
    r"(?:^|[\n.!?]\s*)(?:good\s+(?:morning|afternoon|evening|night)|"
    r"greetings|hiya|yo\b|sup\b|what(?:'s| is) up\b|how(?:'s| is) it going\b|"
    r"how(?:'s| is) your (?:day|week|morning|evening)\b|how have you been\b|"
    r"nice to meet you\b|pleased to meet you\b|thanks\b|thank you\b|"
    r"(?:can|could|may|would) (?:we|you) (?:chat|talk|be friends)\b|"
    r"i(?:'d| would) like (?:to chat|to talk|a friend)\b|"
    r"i (?:need|want) (?:someone|somebody) to (?:talk|chat)\b|"
    r"i(?:'m| am) (?:feeling|lonely|upset|anxious|stressed|depressed)\b|"
    r"(?:hello|hi|hey)[!,.:\s]+(?:there\b|my friend\b|everyone\b))",
    re.IGNORECASE)


def recall_text(text):
    if quality_reason(text):return False
    old_category, reason, _ = classify(text)
    return old_category is None and reason == 'unclassified_or_context_ambiguous' and bool(RECALL.search(text))


def candidate(source, shard, index, tokenize):
    if not isinstance(source,dict) or not isinstance(source.get('conversation'),list):return None
    messages=source['conversation']
    first=next((x for x in messages if isinstance(x,dict) and x.get('role')=='user'),None)
    if first is None:return None
    text=first.get('content')
    if not isinstance(text,str) or not recall_text(text):return None
    language=first.get('language') or source.get('language')
    if not isinstance(language,str) or language.strip().casefold() not in ('english','en'):return None
    ids=list(tokenize(text))
    if not 1<=len(ids)<=512 or any(type(x)is not int or x<0 for x in ids):return None
    turns=sorted({str(m['turn_identifier']) for m in messages if isinstance(m,dict)
                  and m.get('turn_identifier') is not None and str(m['turn_identifier']).strip()})
    coordinate={'repo':REPO,'revision':REVISION,'shard':shard,'row_index':index,
        'first_user_turn_identifier':str(first.get('turn_identifier') or ''),
        'turn_identifiers':turns,'conversation_hash':source.get('conversation_hash')}
    rid='wildchat:'+digest([REVISION,shard,index,coordinate['first_user_turn_identifier']])[:24]
    return {'id':rid,'dataset':'wildchat','category':'chat','domain':'chat',
        'prompt':text,'input_ids':ids,'input_ids_sha256':input_ids_sha(ids),
        'text_sha256':text_sha(text),'normalized_text_sha256':text_sha(normalize_text(text)),
        'original_token_length':len(ids),'truncated_token_length':len(ids),'truncated':False,
        'length_bin':length_bin(len(ids)),'topic':'chat_recall','source':coordinate,
        'classification':{'method':'paper1600-chat-recall-v1','evidence':'recall only; manual input review required',
                          'topic':'chat_recall'},
        'quality':{'passed':True,'first_user_only':True,'language':language},
        'semantic_review_status':'pending'}


def eligible(pool, old_count):
    """Exclude a whole component if any retained old record belongs to it."""
    old_roots={pool.find(i) for i in range(old_count)}
    groups=defaultdict(list)
    for i in range(old_count,len(pool.records)):
        root=pool.find(i)
        if root not in old_roots:groups[root].append(i)
    result=[]
    for members in groups.values():
        index=min(members,key=lambda i:pool.records[i]['id'])
        row=dict(pool.records[index]); ids=sorted(pool.records[i]['id'] for i in members)
        row['document_group']='wildchat-recall-group-'+digest(ids)[:24]
        row['group_member_count']=len(members)
        result.append(row)
    return sorted(result,key=lambda r:r['id'])


def append_protected(pool, records):
    """Add independent GSM8K texts as protected members of the same closure."""
    for row in records:
        prompt=row.get('prompt'); ids=row.get('input_ids')
        if not isinstance(prompt,str) or not prompt.strip() or not isinstance(ids,list) or not ids:
            raise ValueError('Protected input is missing its real prompt or token IDs')
        item={'id':'protected-gsm8k:'+str(row['id']),'category':'knowledge','prompt':prompt,
            'normalized_text_sha256':text_sha(normalize_text(prompt)),
            'input_ids_sha256':input_ids_sha(ids),'source':{'turn_identifiers':[]}}
        pool.add(item,maximum=50_000)
    return pool


def fresh_pool(protected=()):
    records=read_rows(OLD/'candidate_pool.jsonl')
    checkpoint=read_json(OLD/'scan_checkpoint.json')
    pool=GroupPool(records,checkpoint['parents'])
    aliases=checkpoint['turn_aliases']
    if any(type(v)is not int or not 0<=v<len(records) for v in aliases.values()):
        raise ValueError('Invalid prior turn alias')
    pool.turns.update(aliases)
    append_protected(pool,protected)
    return pool,len(pool.records)


def check_disk_reserve(additional=0):
    """Inspect the results bind mount, not the container's /data overlay."""
    free=shutil.disk_usage(DATA_MOUNT).free
    if free < (20 << 30) + additional:raise RuntimeError('Disk reserve exhausted')
    return free


def budget(additional=BUDGET_RESERVE):
    """Reserve workspace within this campaign and both global disk limits."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    execution=Path('/opt/moe/data/execution')
    new=tree_bytes(ROOT)+tree_bytes(execution/ROOT.name)
    total=tree_bytes(ROOT.parent)+tree_bytes(execution)
    free=check_disk_reserve(additional)
    if new+additional>1<<30:raise RuntimeError('New campaign exceeds 1 GiB with reserve')
    if total+additional>36<<30:raise RuntimeError('Global results exceed 36 GiB with reserve')
    return {'new_bytes':new,'global_bytes':total,'free_bytes':free,'reserved_bytes':additional}


def _candidate_bytes(rows):
    return ''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n'
                   for r in rows).encode('utf8')


def _atomic_bytes(path, body):
    fd,name=tempfile.mkstemp(prefix='.candidates.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(body);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def scan(*, lease=None, max_rows=None, target=TARGET, output=OUT):
    """Write reviewed-pending candidates, checkpoint after each Parquet batch."""
    import pyarrow.parquet as pq
    from .history_data import _tokenizer
    from .wildchat_spec import MODEL
    from .wildchat_data import old_evaluation_records
    def guard():
        check_lease(lease)
        check_disk_reserve()
    guard();budget()
    out=Path(output)
    if not out.resolve().is_relative_to((ROOT/'inputs').resolve()):
        raise ValueError('Recall output must stay in the new experiment inputs directory')
    if target<1 or (max_rows is not None and max_rows<1):raise ValueError('Invalid recall limits')
    out.mkdir(parents=True,exist_ok=True)
    inventory=OLD/'source_inventory.json'
    sources={str(p):sha_file(p) for p in (inventory,OLD/'candidate_pool.jsonl',OLD/'scan_checkpoint.json',Path(__file__))}
    tokenizer,fingerprint=_tokenizer(MODEL)
    protected,protected_receipt=old_evaluation_records(tokenizer)
    config={'schema':'paper-chat-recall-v1','seed':17,'revision':REVISION,'target_groups':target,
        'rule':RECALL.pattern,'rule_sha256':hashlib.sha256(RECALL.pattern.encode()).hexdigest(),
        'source_sha256':sources,'tokenizer':fingerprint,'protected_gsm8k':protected_receipt,'max_rows':max_rows,
        'checkpoint_rows':CHECKPOINT_ROWS,'write_reserve_bytes':BUDGET_RESERVE,
        'final_classification':'pending assistant input-only review',
        'dedup_scope':'all old retained candidates, turn aliases, protected GSM8K100 and all new recalled candidates; not all discarded raw source rows'}
    configpath=out/'config.json'
    if configpath.exists():
        if read_json(configpath)!=config:raise ValueError('Frozen recall configuration differs')
    else:atomic_json(configpath,config)
    result=out/'candidates.jsonl'; statepath=out/'checkpoint.json'; rawpath=out/'new_records.jsonl'
    complete=out/'complete.json'
    if result.exists() and complete.exists():
        old=read_json(complete)
        if old['config_sha256']!=sha_file(configpath) or old['candidates_sha256']!=sha_file(result):
            raise ValueError('Published recall identity differs')
        return old
    if complete.exists():raise ValueError('Recall receipt exists without its candidates')
    pool,old_count=fresh_pool(protected); start_shard=start_row=0; counts=Counter(); ranges=[]
    if statepath.exists():
        state=read_json(statepath)
        if state['config_sha256']!=sha_file(configpath):raise ValueError('Recall state/config mismatch')
        if state['protected_records']!=old_count:raise ValueError('Protected closure changed during resume')
        if rawpath.stat().st_size < state['raw_bytes']:raise ValueError('Recall raw journal is truncated')
        with rawpath.open('r+b') as stream:stream.truncate(state['raw_bytes'])
        new=read_rows(rawpath)
        pool=GroupPool(pool.records+new,state['parents']); pool.turns.update(state['turn_aliases'])
        start_shard,start_row=state['next_shard'],state['next_row'];counts.update(state['counts'])
        ranges=state.get('range_audits',[])
        if state.get('active_ranges'):
            part=state['active_ranges']
            ranges.append(dict(shard=state['active_shard'],rows_consumed=start_row,
                bytes_read=sum(x['bytes'] for x in part),ranges=part,interrupted_attempt=True))
    elif rawpath.exists():
        # With no committed checkpoint, any partial journal belongs to an
        # interrupted first batch; never append it to a fresh pool.
        with rawpath.open('r+b') as stream:stream.truncate(0)
    if result.exists():
        if not statepath.exists():raise ValueError('Recall candidates exist without committed grouping state')
        body=_candidate_bytes(eligible(pool,old_count))
        if hashlib.sha256(body).hexdigest()!=sha_file(result):
            raise ValueError('Unsealed candidate file differs from committed grouping state')
        state=read_json(statepath)
        done={'schema':'paper-chat-recall-result-v1','at':now(),'config_sha256':sha_file(configpath),
            'candidates_sha256':sha_file(result),'scanned_rows':counts['source_rows'],
            'recalled_records':counts['recalled_records'],'candidate_groups':len(eligible(pool,old_count)),
            'requested_groups':target,'target_reached':len(eligible(pool,old_count))>=target,
            'semantic_review_complete':False,'ready_for_gpu':False,'recovered_after_candidate_publish':True,
            'end_cursor':{'shard':state['next_shard'],'row':state['next_row']},'range_audits':ranges,
            'range_accounting':'committed receipts; bytes after a prior interrupted checkpoint are not measured'}
        budget();atomic_json(complete,done);return done
    files=read_json(inventory)['files']
    if len(files)!=86:raise ValueError('Original fixed WildChat shard inventory differs')
    begun=time.monotonic(); scanned=0; shard_id=start_shard;position=start_row
    with rawpath.open('a',encoding='utf8') as stream:
        pending_bytes=0
        def checkpoint(shard,row,active=None):
            nonlocal pending_bytes
            stream.flush();os.fsync(stream.fileno());guard();budget()
            atomic_json(statepath,{'config_sha256':sha_file(configpath),'next_shard':shard,'next_row':row,
                'protected_records':old_count,'parents':pool.parents,'turn_aliases':pool.turns,'raw_bytes':rawpath.stat().st_size,
                'counts':dict(counts),'range_audits':ranges,
                'active_shard':files[shard]['path'] if active is not None else None,
                'active_ranges':list(active.range_receipts) if active is not None else [],'at':now()})
            pending_bytes=0
        stop=False
        for shard_id in range(start_shard,len(files)):
            item=files[shard_id]
            url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{item["path"]}'
            reader=RangeReader(url,item['bytes'],lease=lease)
            try:
                parquet=pq.ParquetFile(reader); position=0
                for batch in parquet.iter_batches(batch_size=64,columns=['conversation','language','conversation_hash'],use_threads=False):
                    guard()
                    for source in batch.to_pylist():
                        index=position;position+=1
                        if shard_id==start_shard and index<start_row:continue
                        scanned+=1;counts['source_rows']+=1
                        row=candidate(source,item['path'],index,lambda t:tokenizer.encode(t,add_special_tokens=True,truncation=False))
                        if row is not None:
                            before=len(pool.records); pool.add(row,maximum=50_000)
                            if len(pool.records)>before:
                                line=json.dumps(pool.records[-1],ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n'
                                size=len(line.encode('utf8'))
                                if size>64<<20:raise RuntimeError('One candidate exceeds the protected write reserve')
                                stream.write(line);pending_bytes+=size
                                counts['recalled_records']+=1
                                if pending_bytes>=64<<20:checkpoint(shard_id,position,reader)
                        if max_rows is not None and counts['source_rows']>=max_rows:stop=True;break
                    boundary=counts['source_rows'] % CHECKPOINT_ROWS==0
                    if boundary:
                        checkpoint(shard_id,position,reader)
                    if stop or (boundary and len(eligible(pool,old_count))>=target):
                        if not boundary:checkpoint(shard_id,position,reader)
                        stop=True;break
                if len(eligible(pool,old_count))>=target:stop=True
                ranges.append({'shard':item['path'],'rows_consumed':position,'bytes_read':sum(x['bytes'] for x in reader.range_receipts),
                               'ranges':reader.range_receipts})
                checkpoint(shard_id if stop else shard_id+1,position if stop else 0)
            finally:reader.close()
            if stop:break
    final=eligible(pool,old_count)
    budget();_atomic_bytes(result,_candidate_bytes(final))
    done={'schema':'paper-chat-recall-result-v1','at':now(),'config_sha256':sha_file(configpath),
        'candidates_sha256':sha_file(result),'scanned_rows':counts['source_rows'],'recalled_records':counts['recalled_records'],
        'candidate_groups':len(final),'requested_groups':target,'target_reached':len(final)>=target,
        'semantic_review_complete':False,'ready_for_gpu':False,'elapsed_seconds_this_attempt':time.monotonic()-begun,
        'end_cursor':{'shard':shard_id,'row':position},'range_audits':ranges,
        'range_accounting':'committed receipts; bytes after a prior interrupted checkpoint are not measured'}
    budget();atomic_json(complete,done)
    return done


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('scan','status'))
    p.add_argument('--lease');p.add_argument('--max-rows',type=int);p.add_argument('--target',type=int,default=TARGET)
    p.add_argument('--output',default=str(OUT))
    args=p.parse_args()
    if args.command=='scan':result=scan(lease=args.lease,max_rows=args.max_rows,target=args.target,output=args.output)
    else:
        path=OUT/'complete.json';result=read_json(path) if path.exists() else {'status':'not_complete','ready_for_gpu':False}
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
