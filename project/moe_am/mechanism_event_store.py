"""Lossless typed Parquet encoding for sealed prediction events.

The scientific metrics are FP32 torch scalars. Encoding them as IEEE float32
preserves their bits, unlike rounding decimal text. Expert IDs and SHA256 are
stored in compact binary form; variable audit metadata remains canonical JSON.
"""
from __future__ import annotations
import json

COMPONENTS=('a','m','sum')
MODES=('raw','centered')
FIELDS=('rmse','relative_l2','cosine','mean_signed_error','positive_error_mean','negative_error_mean')


def schema():
    import pyarrow as pa
    fields=[pa.field('request_id',pa.string(),False),pa.field('decode_step',pa.uint8(),False),
        pa.field('target_layer',pa.uint8(),False),pa.field('method',pa.string(),False),
        pa.field('scope',pa.string(),False),pa.field('history_version',pa.uint8(),False),
        pa.field('predicted_ids',pa.list_(pa.uint8(),6),False),pa.field('truth_ids',pa.list_(pa.uint8(),6),False),
        pa.field('recall_at_6',pa.float64(),False),pa.field('exact_set',pa.bool_(),False),
        pa.field('predicted_state_sha256',pa.binary(32),False),pa.field('predicted_m_sha256',pa.binary(32),False),
        pa.field('predicted_a_sha256',pa.binary(32),False),pa.field('metadata_json',pa.string(),False)]
    for part in COMPONENTS:
        for mode in MODES:
            prefix=part+'_'+mode+'_'
            fields.extend((pa.field(prefix+'valid',pa.bool_(),False),pa.field(prefix+'reason',pa.string()),
                           pa.field(prefix+'cosine_undefined',pa.bool_(),False)))
            fields.extend(pa.field(prefix+name,pa.float32()) for name in FIELDS)
    return pa.schema(fields,metadata={b'format':b'mechanism-events-v1',
        b'numeric_policy':b'gate error fields are original torch FP32 scalars; recall is FP64'})


def encode(row):
    result={k:row[k] for k in ('request_id','decode_step','target_layer','method','scope','history_version',
                               'predicted_ids','truth_ids','recall_at_6','exact_set')}
    for name in ('predicted_state_sha256','predicted_m_sha256','predicted_a_sha256'):
        value=bytes.fromhex(row[name])
        if len(value)!=32:raise ValueError('Expected SHA-256')
        result[name]=value
    result['metadata_json']=json.dumps(row['metadata'],sort_keys=True,separators=(',',':'),allow_nan=False)
    for part in COMPONENTS:
        for mode in MODES:
            x=row['contribution_error'][part][mode];prefix=part+'_'+mode+'_'
            result[prefix+'valid']=bool(x['valid']);result[prefix+'reason']=x.get('reason')
            result[prefix+'cosine_undefined']=bool(x.get('cosine_undefined',True))
            for field in FIELDS:result[prefix+field]=x.get(field)
    return result


def decode(row):
    result={k:row[k] for k in ('request_id','decode_step','target_layer','method','scope','history_version',
                               'predicted_ids','truth_ids','recall_at_6','exact_set')}
    for name in ('predicted_state_sha256','predicted_m_sha256','predicted_a_sha256'):
        result[name]=row[name].hex()
    result['metadata']=json.loads(row['metadata_json']);result['contribution_error']={}
    for part in COMPONENTS:
        result['contribution_error'][part]={}
        for mode in MODES:
            prefix=part+'_'+mode+'_';valid=row[prefix+'valid'];reason=row[prefix+'reason']
            x={'valid':valid}
            if reason is not None:x['reason']=reason
            if valid:
                x['cosine_undefined']=row[prefix+'cosine_undefined']
                x.update({name:row[prefix+name] for name in FIELDS})
            result['contribution_error'][part][mode]=x
    return result
