"""Lossless full-JSON archives for scientific writing after timing ends.

The gzip file still contains an ordinary JSON object, so existing readers
can parse its envelope before decode restores the entire actual raw value.
No expected labels, reconstructed events, model code or CUDA are involved.
serialization_ns measures the inner JSON/XZ/base64 preparation only; file
writing is separate setup work, never an online prediction optimization.
"""
import base64
import binascii
import gzip
import hashlib
import json
import lzma
import time


SCHEMA='moe_lossless_xz_json_v1'
MAX_RAW_BYTES=64*1024*1024
MAX_XZ_MEMORY=128*1024*1024
_PAYLOAD_FIELDS=('payload_sha256','raw_json_bytes','payload_b64')


def _limit(value):
    if type(value) is not int or value<=0:raise ValueError('Expected a positive raw JSON byte limit')
    return value


def _b64_limit(raw_limit):
    # XZ framing may exceed tiny input size. This bounded overhead allowance
    # covers the encoder without accepting an unbounded compressed payload.
    return 4*((raw_limit+1024*1024+2)//3)


def _reject_constant(value):
    raise ValueError('Non-finite JSON number: '+value)


def encode(value,*,max_raw_bytes=MAX_RAW_BYTES):
    """Return an envelope of the complete JSON value; reject NaN/Infinity."""
    limit=_limit(max_raw_bytes);started=time.perf_counter_ns()
    raw=json.dumps(value,allow_nan=False).encode('utf-8')
    if len(raw)>limit:raise ValueError('Raw JSON exceeds the archive byte limit')
    payload=lzma.compress(raw,format=lzma.FORMAT_XZ,preset=3)
    result=dict(schema=SCHEMA,payload_sha256=hashlib.sha256(raw).hexdigest(),
                raw_json_bytes=len(raw),payload_b64=base64.b64encode(payload).decode('ascii'))
    result['serialization_ns']=time.perf_counter_ns()-started
    return result


def decode(value,*,max_raw_bytes=MAX_RAW_BYTES):
    """Verify and restore an archive, or return ordinary old raw unchanged.

    Unknown archive schemas are rejected. An old raw object may have its
    own unrelated schema, provided it does not impersonate an archive.
    """
    limit=_limit(max_raw_bytes)
    if not isinstance(value,dict):return value
    schema=value.get('schema')
    is_archive=(schema==SCHEMA or (isinstance(schema,str) and schema.startswith('moe_lossless_'))
                or any(name in value for name in _PAYLOAD_FIELDS))
    if not is_archive:return value
    if schema!=SCHEMA:raise ValueError('Unknown or missing lossless archive schema')
    length=value.get('raw_json_bytes');digest=value.get('payload_sha256');encoded=value.get('payload_b64')
    if type(length) is not int or not 0<=length<=limit:
        raise ValueError('Invalid or excessive declared raw JSON size')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid payload SHA256')
    if not isinstance(encoded,str) or len(encoded)>_b64_limit(limit):
        raise ValueError('Invalid or excessive base64 payload')
    if 'serialization_ns' in value and (type(value['serialization_ns']) is not int or value['serialization_ns']<0):
        raise ValueError('Invalid serialization duration')
    try:payload=base64.b64decode(encoded,validate=True)
    except (binascii.Error,ValueError) as error:raise ValueError('Invalid base64 payload') from error
    try:
        decoder=lzma.LZMADecompressor(format=lzma.FORMAT_XZ,memlimit=MAX_XZ_MEMORY)
        raw=decoder.decompress(payload,max_length=length+1)
    except lzma.LZMAError as error:raise ValueError('Invalid or excessive XZ payload') from error
    if len(raw)!=length or not decoder.eof or decoder.unused_data:
        raise ValueError('Raw length mismatch, truncated XZ stream or trailing data')
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Payload SHA256 mismatch')
    try:return json.loads(raw.decode('utf-8'),parse_constant=_reject_constant)
    except (UnicodeError,json.JSONDecodeError) as error:raise ValueError('Invalid UTF-8 JSON payload') from error


def save(path,value,*,max_raw_bytes=MAX_RAW_BYTES):
    """Create a new gzip JSON envelope; never overwrite an existing log."""
    archive=encode(value,max_raw_bytes=max_raw_bytes);started=time.perf_counter_ns()
    outer=json.dumps(archive,allow_nan=False).encode('utf-8')
    outer_ns=time.perf_counter_ns()-started;started=time.perf_counter_ns()
    with gzip.open(path,'xb') as stream:stream.write(outer)
    return dict(serialization_ns=archive['serialization_ns'],outer_json_serialization_ns=outer_ns,
                file_write_ns=time.perf_counter_ns()-started,raw_json_bytes=archive['raw_json_bytes'])


def load(path,*,max_raw_bytes=MAX_RAW_BYTES):
    """Load either a new envelope or an existing ordinary gzip JSON log."""
    limit=_limit(max_raw_bytes);outer_limit=_b64_limit(limit)+4096
    with gzip.open(path,'rb') as stream:outer=stream.read(outer_limit+1)
    if len(outer)>outer_limit:raise ValueError('Outer JSON exceeds the bounded archive size')
    return decode(json.loads(outer.decode('utf-8'),parse_constant=_reject_constant),max_raw_bytes=limit)
