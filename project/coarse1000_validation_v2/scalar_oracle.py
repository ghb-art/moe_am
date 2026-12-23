"""Slow scalar CPU reference for local joint retrieval, gamma-only routing.

Pure Python only; no Torch, NumPy, BLAS, CUDA, dataset mutation or model
forward. It intentionally uses sequential IEEE float32 arithmetic; native
BLAS may sum/FMA in another order. Any candidate, BF16 state, fallback or
Top-6 mismatch is retained, not masked. Near-ties and score errors are reported
for diagnosis, not used to turn mismatches into passes.

Input contains only already legally revealed z, a[l-1], e or m[l-2] and a
snapshot of legal historical coordinates. Values are native BF16 uint16 words;
query keys and weights are FP32. Caller must independently create the causal
snapshot and compare against actual sealed CPU predictor event records.
"""
from __future__ import annotations
import math, struct, numbers


def _f32(x):
    try:return struct.unpack('<f',struct.pack('<f',float(x)))[0]
    except OverflowError:return math.copysign(math.inf,float(x))


def _bits32(x):return struct.unpack('<I',struct.pack('<f',_f32(x)))[0]


def bf16_float(word):
    if not isinstance(word,numbers.Integral) or not 0<=word<=65535:raise ValueError('Expected BF16 word')
    return struct.unpack('<f',struct.pack('<I',int(word)<<16))[0]


def bf16_word(x):
    b=_bits32(x)
    if (b & 0x7f800000)==0x7f800000 and (b & 0x7fffff):
        return ((b>>16)|0x40)&0xffff
    return ((b+0x7fff+((b>>16)&1))>>16)&0xffff


def _mul32(a,b):return _f32(_f32(a)*_f32(b))
def _add32(a,b):return _f32(_f32(a)+_f32(b))


def add_bf16(a,b):
    if len(a)!=len(b):raise ValueError('BF16 vector dimensions differ')
    return [bf16_word(_add32(bf16_float(x),bf16_float(y))) for x,y in zip(a,b)]


def mul_bf16(a,b):
    if len(a)!=len(b):raise ValueError('BF16 vector dimensions differ')
    return [bf16_word(_mul32(bf16_float(x),bf16_float(y))) for x,y in zip(a,b)]


def _scalar_dot(left,right):
    if len(left)!=len(right):raise ValueError('Dot dimensions differ')
    total=0.0
    for a,b in zip(left,right):total=_add32(total,_mul32(a,b))
    return total


def _sum_eight_lanes(v):
    if len(v)!=64:raise ValueError('Pinned model needs exactly 64 experts')
    lanes=[_f32(x) for x in v[:8]]
    for base in range(8,64,8):
        for i in range(8):lanes[i]=_add32(lanes[i],v[base+i])
    l=_add32(_add32(lanes[0],lanes[1]),_add32(lanes[2],lanes[3]))
    r=_add32(_add32(lanes[4],lanes[5]),_add32(lanes[6],lanes[7]))
    return _add32(l,r)


def project_key(query,gamma,weight,*,guard=lambda:None):
    """Independent scalar B_l query projection and original 64-lane centering.

    Torch/BLAS projection has different accumulation; differences are emitted
    to the caller, never silently tolerated. Outputs are FP32 lists.
    """
    if len(query)!=len(gamma) or len(weight)!=64 or any(len(r)!=len(query) for r in weight):
        raise ValueError('Projection geometry differs')
    x=[_mul32(bf16_float(q),bf16_float(g)) for q,g in zip(query,gamma)]
    projected=[]
    for index,row in enumerate(weight):
        if index%4==0:guard()
        projected.append(_scalar_dot(x,row))
    if not all(map(math.isfinite,projected)):
        return {'valid':False,'zero':False,'key':[0.0]*64}
    mean=_f32(_sum_eight_lanes(projected)/64.0)
    centered=[_f32(v-mean) for v in projected]
    squares=[_mul32(v,v) for v in centered]
    total=_sum_eight_lanes(squares)
    length=_f32(math.sqrt(total)) if math.isfinite(total) and total>=0 else math.inf
    if not math.isfinite(length):return {'valid':False,'zero':False,'key':[0.0]*64}
    if length==0:return {'valid':False,'zero':True,'key':[0.0]*64}
    return {'valid':True,'zero':False,'key':[_f32(v/length) for v in centered]}


def _candidate_valid(c):
    """Check native two-bit key/value status and actual finite components."""
    flag=c.get('flag')
    if type(flag) is not int or not 0<=flag<=255:return False
    if (flag&3)!=1 or ((flag>>2)&3)!=1 or ((flag>>4)&3) not in (1,2) or ((flag>>6)&3) not in (1,2):
        return False
    for name in ('key_a','key_m'):
        key=c.get(name)
        if not hasattr(key,'__len__') or len(key)!=64 or not all(math.isfinite(x) for x in key):return False
        norm=0.0
        for x in key:norm=_add32(norm,_mul32(x,x))
        if not math.isfinite(norm) or norm<=0:return False
    for name in ('a_value','m_value'):
        v=c.get(name)
        if not hasattr(v,'__len__') or len(v)==0:return False
        # BF16 finiteness has an exact integer-bit predicate. The vectorized
        # path is only used for this predicate; all scores remain scalar.
        if hasattr(v,'dtype'):
            import numpy as np
            if v.dtype!=np.uint16 or np.any((v & np.uint16(0x7f80))==np.uint16(0x7f80)):return False
        elif any(not isinstance(x,numbers.Integral) or not 0<=x<=65535 or (int(x)&0x7f80)==0x7f80 for x in v):return False
    return True


def match_candidates(qa,qm,candidates,*,request_id,group,step,cutoff,guard=lambda:None):
    """Match all candidates, filtering true causal/identity and value rules."""
    if len(qa)!=64 or len(qm)!=64 or type(step) is not int or step<0 or type(cutoff) is not int or cutoff<0:
        raise ValueError('Invalid query or causal cutoff')
    reason=None
    for key in (qa,qm):
        if not all(math.isfinite(x) for x in key):reason='nonfinite_query';break
        if not any(x!=0 for x in key):reason='zero_query';break
        norm=_f32(sum(_mul32(x,x) for x in key))
        if not math.isfinite(norm) or norm<=0:reason='nonfinite_query';break
    winners=[];raw=valid=0
    for index,c in enumerate(candidates):
        if index%32==0:guard()
        source=c['source'];rid=c['request_id'];grp=c['document_group'];u=c['decode_step']
        if source=='coarse':legal=rid!=request_id and grp!=group
        elif source=='fine':legal=(c['active'] and c['publish_seq']<=cutoff and
            ((rid==request_id and u<step) or (rid!=request_id and grp!=group)))
        else:raise ValueError('Unknown history source')
        if not legal:continue
        raw+=1
        if not _candidate_valid(c):continue
        valid+=1
        if reason is not None:continue
        score=_mul32(.5,_add32(_scalar_dot(c['key_a'],qa),_scalar_dot(c['key_m'],qm)))
        if math.isfinite(score):winners.append((score,(rid,u),c))
    winners.sort(key=lambda x:(-x[0],x[1],0 if x[2]['source']=='coarse' else 1))
    if not winners:
        return {'candidate':None,'source':None,'score':None,'fallback_reason':reason or
                ('no_history' if not raw else 'no_valid_candidate'),'raw_candidates':raw,
                'valid_candidates':valid,'scalar_runner_up_gap':None}
    best=winners[0]
    return {'candidate':best[1],'source':best[2]['source'],'record':best[2],
            'score':best[0],'fallback_reason':None,'raw_candidates':raw,'valid_candidates':valid,
            'scalar_runner_up_gap':None if len(winners)<2 else _f32(best[0]-winners[1][0])}


def route(z,gamma,weight,*,candidate=None,guard=lambda:None):
    """Two BF16 adds, BF16 gamma product, scalar FP32 Gate + Top6."""
    if len(z)!=len(gamma) or len(weight)!=64 or any(len(r)!=len(z) for r in weight):
        raise ValueError('Invalid router geometry')
    state=list(z);finite=True
    if candidate is not None:
        state=add_bf16(add_bf16(state,candidate['m_value']),candidate['a_value'])
        finite=all(math.isfinite(bf16_float(w)) for w in state)
        if not finite:state=list(z)
    x=[bf16_float(w) for w in mul_bf16(gamma,state)]
    logits=[]
    for index,row in enumerate(weight):
        if index%4==0:guard()
        logits.append(_scalar_dot(x,row))
    if not all(map(math.isfinite,logits)):raise ValueError('Nonfinite gamma-only logits')
    top=max(logits);exps=[_f32(math.exp(_f32(v-top))) for v in logits]
    denominator=0.0
    for v in exps:denominator=_add32(denominator,v)
    probs=[_f32(v/denominator) for v in exps]
    order=sorted(range(64),key=lambda i:(-probs[i],i))
    return {'state':state,'ids':order[:6],'finite':finite,'logits':logits,
            'boundary_tie':probs[order[5]]==probs[order[6]],
            'scalar_gate_logit_gap':_f32(logits[order[5]]-logits[order[6]])}


def event(*,z,gamma,weight,qa,qm,candidates,request_id,group,step,cutoff,query_status=None,guard=lambda:None):
    match=match_candidates(qa,qm,candidates,request_id=request_id,group=group,step=step,cutoff=cutoff,guard=guard)
    if query_status is not None:
        if (not isinstance(query_status,(tuple,list)) or len(query_status)!=2
                or any(not isinstance(v,dict) or type(v.get('valid')) is not bool
                       or type(v.get('zero')) is not bool or (v['valid'] and v['zero'])
                       for v in query_status)):
            raise ValueError('Malformed independent query status')
        reason=next(('zero_query' if v['zero'] else 'nonfinite_query'
                     for v in query_status if not v['valid']),None)
        if reason is not None:
            match.update(candidate=None,source=None,record=None,fallback_reason=reason)
    routed=route(z,gamma,weight,candidate=match.get('record'),guard=guard)
    if not routed['finite']:
        match.update(candidate=None,source=None,fallback_reason='nonfinite_composed_state')
    return {'candidate':match['candidate'],'source':match['source'],
            'fallback_reason':match['fallback_reason'],'raw_candidates':match['raw_candidates'],
            'valid_candidates':match['valid_candidates'],'state':routed['state'],'ids':routed['ids'],
            'scalar_runner_up_gap':match['scalar_runner_up_gap'],
            'scalar_gate_logit_gap':routed['scalar_gate_logit_gap'],'boundary_tie':routed['boundary_tie']}


def compare(reference,observed):
    """Strict event comparison; also distinguish possible numerical boundary."""
    expected=reference['candidate'];actual=observed.get('candidate')
    if isinstance(actual,dict):actual=(str(actual['request_id']),int(actual['decode_step']))
    checks={'candidate':expected==actual,'source':reference['source']==observed.get('source'),
            'fallback':reference['fallback_reason']==observed.get('fallback_reason'),
            'state_bits':reference['state']==list(observed.get('state',[])),
            'top6_set':set(reference['ids'])==set(observed.get('ids',[]))}
    return {'passed':all(checks.values()),'checks':checks,
            'scalar_runner_up_gap':reference.get('scalar_runner_up_gap'),
            'scalar_gate_logit_gap':reference.get('scalar_gate_logit_gap'),
            'boundary_tie':reference.get('boundary_tie',False),
            'note':'Scalar FP32 accumulation order differs from native BLAS; investigate every mismatch.'}
