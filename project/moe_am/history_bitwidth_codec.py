"""Actual packed history formats; no model or query precision is changed."""
from pathlib import Path
import json
import struct
import numpy as np

EMPTY, VALID, ZERO, NONFINITE = 0, 1, 2, 3
VALUE_BITS = (16, 8, 4)
KEY_BITS = (32, 16, 8, 4)


def pack_states(states):
    x = np.asarray(states, dtype=np.uint8).reshape(-1)
    if np.any(x > 3): raise ValueError('A two-bit state must be in0..3')
    out = np.zeros((len(x)+3)//4, dtype=np.uint8)
    for shift in range(4): out[:len(x[shift::4])] |= x[shift::4] << (2*shift)
    return out


def unpack_states(packed, count):
    p = np.asarray(packed)
    if p.dtype != np.uint8 or p.ndim != 1 or len(p) != (count+3)//4:
        raise ValueError('Two-bit packed state capacity differs')
    indices = np.arange(count)
    return ((p[indices//4] >> (2*(indices%4))) & 3).astype(np.uint8)


def row_states(a_valid, a_zero, m_valid, m_zero, value_a, value_m):
    arrays = [np.asarray(x, bool).reshape(-1) for x in (a_valid,a_zero,m_valid,m_zero,value_a,value_m)]
    if len({len(x) for x in arrays}) != 1: raise ValueError('Status rows must align')
    av,az,mv,mz,va,vm = arrays
    if np.any(av & az) or np.any(mv & mz): raise ValueError('A valid key cannot have zero norm')
    a = np.where(av, VALID, np.where(az, ZERO, NONFINITE)).astype(np.uint8)
    m = np.where(mv, VALID, np.where(mz, ZERO, NONFINITE)).astype(np.uint8)
    # Four two-bit fields in one byte. Finite zero values remain legal values.
    return a | (m << 2) | (np.where(va,VALID,NONFINITE).astype(np.uint8) << 4) | (np.where(vm,VALID,NONFINITE).astype(np.uint8) << 6)


def set_field(rows, index, field, state):
    if not 0 <= field < 4 or not 0 <= state < 4: raise ValueError('Bad two-bit field')
    mask = 3 << (2*field)
    rows[index] = (int(rows[index]) & (255 ^ mask)) | (int(state) << (2*field))


def pack_int4(q):
    q = np.asarray(q)
    if q.ndim < 1 or q.shape[-1] % 2 or np.any(q < -7) or np.any(q > 7):
        raise ValueError('Expected an even symmetric INT4 vector in[-7,7]')
    u = q.astype(np.int8).view(np.uint8) & 15
    return np.ascontiguousarray(u[...,0::2] | (u[...,1::2] << 4))


def unpack_int4(p):
    p = np.asarray(p)
    if p.dtype != np.uint8: raise ValueError('INT4 needs actual packed uint8 bytes')
    out = np.empty((*p.shape[:-1],p.shape[-1]*2),np.int8)
    lo,hi = (p & 15).astype(np.int8),(p >> 4).astype(np.int8)
    out[...,0::2] = np.where(lo >= 8,lo-16,lo)
    out[...,1::2] = np.where(hi >= 8,hi-16,hi)
    return out


def sum64(x):
    """The frozen eight-lane NumPy/C++ FP32 reduction, row by row."""
    x = np.asarray(x,np.float32)
    if x.shape[-1] != 64: raise ValueError('Expected64 expert scores')
    lanes = x[..., :8].copy()
    for start in range(8,64,8): lanes += x[...,start:start+8]
    left = (lanes[...,0]+lanes[...,1])+(lanes[...,2]+lanes[...,3])
    right = (lanes[...,4]+lanes[...,5])+(lanes[...,6]+lanes[...,7])
    return np.asarray(left+right,np.float32)


def symmetric_encode(x, bits):
    if bits not in (8,4): raise ValueError('Only symmetric INT8/INT4 encoding')
    x = np.asarray(x,np.float32)
    if x.ndim != 2: raise ValueError('Expected a matrix of vectors')
    finite = np.isfinite(x).all(axis=1)
    clean = np.where(finite[:,None],x,np.float32(0))
    maximum = np.max(np.abs(clean),axis=1)
    qmax = 127 if bits == 8 else 7
    scale = np.maximum(maximum/np.float32(qmax),np.nextafter(np.float32(0),np.float32(1)))
    scale[maximum == 0] = 1
    with np.errstate(over='raise',invalid='raise'):
        q = np.clip(np.rint(clean/scale[:,None]),-qmax,qmax).astype(np.int8)
    return (q if bits == 8 else pack_int4(q)),scale.astype(np.float32),finite


def encode_keys(x,bits):
    """Quantize immutable normalized keys; low-bit reads use decoded L2-unit rows.

    INT key max scales cancel in cosine normalization, so the one stored FP32
    factor is inverse L2 of the integer codes. FP16 similarly stores a norm
    correction. FP32 is byte-preserved, with no re-normalization.
    """
    x = np.asarray(x,np.float32)
    if bits not in KEY_BITS or x.ndim != 2 or x.shape[1] != 64: raise ValueError('Bad key geometry')
    if bits == 32: return np.ascontiguousarray(x),np.empty(0,np.float32)
    if bits == 16:
        data = np.ascontiguousarray(np.where(np.isfinite(x),x,0).astype(np.float16))
        restored = data.astype(np.float32)
    else:
        data,_,_ = symmetric_encode(x,bits)
        restored = data.astype(np.float32) if bits == 8 else unpack_int4(data).astype(np.float32)
    norm = np.sqrt(sum64(restored*restored)).astype(np.float32)
    factor = np.zeros(len(x),np.float32)
    good = np.isfinite(norm) & (norm > 0)
    factor[good] = np.float32(1)/norm[good]
    return data,factor


def decode_keys(data,factor,bits):
    if bits == 32: return np.asarray(data,np.float32)
    x = unpack_int4(data).astype(np.float32) if bits == 4 else np.asarray(data,np.float32)
    return x*np.asarray(factor,np.float32)[:,None]


def tensor_header(path):
    with Path(path).open('rb') as f:
        length = struct.unpack('<Q',f.read(8))[0]
        return json.loads(f.read(length)),8+length


def raw_bf16(path,name):
    """Copy-on-write mapping: no file changes and no duplicate BF16 payload."""
    header,offset = tensor_header(path);entry = header[name]
    if entry['dtype'] != 'BF16': raise ValueError('Expected original BF16 trace')
    return np.memmap(path,mode='c',dtype=np.uint16,offset=offset+entry['data_offsets'][0],shape=tuple(entry['shape']))


def bf16_float(x):
    words = np.asarray(x,dtype=np.uint16).astype(np.uint32) << 16
    return words.view(np.float32)


class ValueBank:
    """Offline value payload only; each of50 records retains both27-layer arrays."""
    def __init__(self,manifest,bits,guard=lambda:None):
        if bits not in VALUE_BITS: raise ValueError('Bad value bit width')
        self.bits,self.records,self.stats = bits,{},{}
        self.payload_bytes=self.scale_bytes=0
        error_sum=0.;error_count=0;nonfinite=0
        for item in sorted(manifest['traces'],key=lambda x:str(x['id'])):
            guard();entry={}
            for name in ('a','ffn'):
                raw=raw_bf16(item['trace_path'],name)
                if raw.shape != (64,27,2048): raise ValueError('Fixed50 history geometry differs')
                if bits == 16:
                    data=raw.reshape(-1,2048);scale=np.empty(0,np.float32)
                else:
                    width=2048 if bits==8 else 1024
                    data=np.empty((64*27,width),np.int8 if bits==8 else np.uint8)
                    scale=np.empty(64*27,np.float32)
                    for start in range(0,64*27,128):
                        guard();x=bf16_float(raw.reshape(-1,2048)[start:start+128])
                        q,s,finite=symmetric_encode(x,bits)
                        data[start:start+len(q)]=q;scale[start:start+len(q)]=s
                        nonfinite+=int((~finite).sum())
                        # Offline codec diagnostic; not included in predictor timing.
                        recovered=(q.astype(np.float32) if bits==8 else unpack_int4(q).astype(np.float32))*s[:,None]
                        norm=np.linalg.norm(x,axis=1);good=finite & (norm>0)
                        if np.any(good):
                            rel=np.linalg.norm(recovered[good]-x[good],axis=1)/norm[good]
                            error_sum+=float(rel.sum(dtype=np.float64));error_count+=len(rel)
                    del raw
                entry[name]=(data,scale)
                self.payload_bytes+=data.nbytes;self.scale_bytes+=scale.nbytes
            self.records[str(item['id'])]=entry
        self.stats={'payload_bytes':self.payload_bytes,'scale_bytes':self.scale_bytes,
            'nonfinite_source_rows':None if bits==16 else nonfinite,'codec_FP32_relative_l2_mean':0. if bits==16 else (None if not error_count else error_sum/error_count),
            'row_scale':'FP32 maxabs/127 or maxabs/7 per2048-vector; no clipping; ties-to-even'}

    def row(self,rid,step,layer,branch):
        data,scale=self.records[rid][branch];i=step*27+layer
        return data[i],1. if self.bits==16 else float(scale[i])


class KeyBank:
    def __init__(self,base,bits):
        self.bits,self.layers,self.stats=bits,{},{}
        payload=factors=flags=0;cos_sum=0.;cos_count=0
        for layer in range(2,27):
            part={}
            for name in ('a','old'):
                x=np.load(Path(base)/f'{layer}_{name}.npy',mmap_mode='r')
                data,scale=encode_keys(x,bits);part[name]=(data,scale)
                payload+=data.nbytes;factors+=scale.nbytes
                if bits!=32:
                    rec=decode_keys(data,scale,bits);norm=np.linalg.norm(x,axis=1);good=norm>0
                    cos=np.sum(np.asarray(x)[good]*rec[good],axis=1)/norm[good]
                    cos_sum+=float(cos.sum(dtype=np.float64));cos_count+=len(cos)
            state=np.load(Path(base)/f'{layer}_state.npy')
            part['state']=state;flags+=state.nbytes;self.layers[layer]=part
        self.stats={'key_payload_bytes':payload,'key_norm_factor_bytes':factors,'packed_status_bytes':flags,
            'key_reconstruction_cosine_mean':None if not cos_count else cos_sum/cos_count,
            'lowbit_key_decode':'FP32 reconstruction then L2 unit; no second centering; FP32 baseline byte-preserved'}
