"""Compare the first old text request with its fresh compact replay."""
import gzip
import json
from pathlib import Path

import pyarrow.parquet as pq

from .common import atomic_json,now,sha_file
from .mechanism_event_store import decode

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')


def main():
    previous=list((ROOT/'accuracy_storage_v1/requests').glob('*/events.jsonl.gz'))
    if len(previous)!=1:raise ValueError('Expected exactly one prior completed text request')
    old=previous[0];new=ROOT/'accuracy/requests'/old.parent.name/'events.parquet';count=0
    with gzip.open(old,'rt',encoding='utf-8') as source:
        for batch in pq.ParquetFile(new).iter_batches(batch_size=512,use_threads=False):
            for item in batch.to_pylist():
                expected=json.loads(next(source));observed=decode(item)
                observed['metadata'].pop('query_state_suffix',None);observed['metadata'].pop('selected_table_key',None)
                if expected!=observed:raise ValueError('Event differs: '+str((expected['method'],expected['decode_step'],expected['target_layer'])))
                count+=1
        try:next(source);raise ValueError('Missing compact events')
        except StopIteration:pass
    if count!=19200:raise ValueError('Wrong event count')
    atomic_json(ROOT/'storage_probe/replay_parity.json',{'passed':True,'events':count,'old_sha256':sha_file(old),
        'new_sha256':sha_file(new),'source_sha256':sha_file(__file__),
        'scope':'All fields equal after removing newly added state-key metadata','completed_at':now()})
    print('validated events',count)


if __name__=='__main__':main()
