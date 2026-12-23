"""Round-trip one already completed request through typed Parquet."""
import argparse
import gzip
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .common import atomic_json,check_lease,now,sha_file
from .mechanism_event_store import decode,encode,schema


def rows(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:yield json.loads(line)


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--lease',required=True);args=p.parse_args()
    source=Path(args.input);dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise ValueError('Refuse to overwrite storage probe')
    tmp=dest.with_name('.'+dest.name+'.partial');count=0;batch=[]
    with pq.ParquetWriter(tmp,schema(),compression='zstd',compression_level=5,
                          use_dictionary=['request_id','method','scope'],write_statistics=False) as writer:
        for row in rows(source):
            batch.append(encode(row));count+=1
            if len(batch)==1600:
                check_lease(args.lease);writer.write_table(pa.Table.from_pylist(batch,schema=schema()));batch.clear()
        if batch:writer.write_table(pa.Table.from_pylist(batch,schema=schema()))
    tmp.replace(dest)
    original=rows(source);verified=0
    for batch in pq.ParquetFile(dest).iter_batches(batch_size=1024):
        check_lease(args.lease)
        for value in batch.to_pylist():
            try:expected=next(original)
            except StopIteration:raise ValueError('Parquet added extra events')
            observed=decode(value)
            if expected!=observed:
                raise ValueError('Round-trip event differs at index '+str(verified))
            verified+=1
    try:next(original);raise ValueError('Parquet omitted an event')
    except StopIteration:pass
    if count!=19200 or verified!=count:raise ValueError('Unexpected event coverage')
    atomic_json(dest.with_suffix('.audit.json'),{'passed':True,'source':str(source),'source_sha256':sha_file(source),
        'source_bytes':source.stat().st_size,'output':str(dest),'output_sha256':sha_file(dest),
        'output_bytes':dest.stat().st_size,'events':count,'decoded_event_equality':True,'completed_at':now()})
    print('roundtrip',count,'source_bytes',source.stat().st_size,'parquet_bytes',dest.stat().st_size,flush=True)


if __name__=='__main__':main()
