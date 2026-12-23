"""Copy user JSONL unchanged at text level and validate all three tokenizers."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from .common import atomic_json, check_lease, load_requests, sha_file, read_json, BusinessBusy
from .prompts import _load_tokenizers

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--dataset',required=True);p.add_argument('--num-requests',type=int,default=64)
    p.add_argument('--max-input-tokens',type=int,default=512);p.add_argument('--lease-path')
    p.add_argument('--model-path',action='append',default=[]);a=p.parse_args()
    try:
        tokenizers,fingerprints=_load_tokenizers(dict(x.split('=',1) for x in a.model_path));rows=load_requests(a.input,a.num_requests)
        if len(rows)!=a.num_requests:raise ValueError('Custom request count is insufficient')
        entries=[]
        for row in rows:
            check_lease(a.lease_path);ids={k:t.encode(row['prompt'],add_special_tokens=True,truncation=False) for k,t in tokenizers.items()}
            if any(not v or len(v)>a.max_input_tokens for v in ids.values()):raise ValueError('Custom prompt exceeds shared input limit; no model-specific truncation')
            entries.append(dict(id=row['id'],prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest(),token_ids=ids,
                token_counts={k:len(v) for k,v in ids.items()}))
        output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
        payload=''.join(json.dumps({'id':r['id'],'prompt':r['prompt']},ensure_ascii=False)+'\n' for r in rows)
        if output.exists() and output.read_text()!=payload:raise ValueError('Existing custom request copy differs')
        fd,temp=tempfile.mkstemp(prefix='.'+output.name,dir=output.parent)
        try:
            with os.fdopen(fd,'w') as stream:
                stream.write(payload);stream.flush();os.fsync(stream.fileno())
            check_lease(a.lease_path);os.replace(temp,output)
        finally:
            if os.path.exists(temp):os.unlink(temp)
        atomic_json(str(output)+'.manifest.json',dict(passed=True,dataset=a.dataset,requests=entries,tokenizers=fingerprints,
            source_path=str(Path(a.input).absolute()),source_sha256=sha_file(a.input),jsonl_sha256=sha_file(output)))
    except BusinessBusy:raise SystemExit(75)

if __name__=='__main__':main()
