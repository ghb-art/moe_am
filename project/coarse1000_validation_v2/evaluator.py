"""Four-arm causal evaluation over transient a0: no CUDA or disk writes.

An external owner supplies authenticated one-request-at-a-time frames, a
request sink and platform/budget guard. This module does not launch owners,
claim resource release or publish a science-complete marker.
"""
from __future__ import annotations


def _require(ok, why):
    if not ok:raise ValueError(why)


def evaluate(*, bank_data, validation, embedding, gate, module, provider,
             receive, seal, guard, mode='full', smoke_ids=None, predictor_audit=None):
    import torch
    from moe_am import coarse1000_layer1_eval as core
    from moe_am.coarse1000_layer1_eval_worker import (ARMS,CATEGORIES,order_validation,
        read_validation_trace,validation_supplement)
    _require(mode in ('full','smoke') and all(callable(x) for x in (receive,seal,guard)),
             'Invalid mode or owner callbacks')
    _require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
             and not torch.cuda.is_initialized(),'Expected fixed one-thread CPU image')
    _require(set(bank_data)=={'baseline','candidate'},'Two immutable banks required')
    order=order_validation(validation['traces'],seed=17)
    if mode=='smoke':
        _require(isinstance(smoke_ids,(tuple,list)) and len(smoke_ids)==2
                 and len(set(smoke_ids))==2,'Two explicit smoke identities required')
        by_id={row['id']:row for row in order}
        _require(all(x in by_id for x in smoke_ids),'Smoke identity outside validation split')
        order=[by_id[x] for x in smoke_ids]
    histories={}
    for arm in ARMS:
        bank='baseline' if arm.startswith('baseline') else 'candidate'
        mode_name='coarse_recent' if arm.endswith('fifo64') else 'coarse_only'
        arrays,coordinates,_=bank_data[bank]
        state=core.make_state(arrays,coordinates,mode=mode_name)
        predictor=core.Predictor26(state,gate,module,provider)
        if predictor_audit is not None:
            _require(mode=='smoke','The scalar predictor audit is smoke-only')
            predictor=predictor_audit.proxy(arm,predictor,state)
        histories[arm]=(state,predictor)
    layer_rows={arm:[] for arm in ARMS};span_rows={arm:[] for arm in ARMS}
    for number,row in enumerate(order,1):
        guard();trace,_=read_validation_trace(row,guard=guard)
        a0,proof,ack=receive(row,trace,guard)
        _require(callable(ack),'Missing completion ACK')
        supplemental=validation_supplement(row,trace,embedding,attention_a0=a0,proof=proof)
        compact={'request_id':row['id'],'category':row['category'],
                 'source_trace_sha256':row['trace_sha256'],
                 'transient_a0_sha256':proof['a0_sha256'],'arms':{}}
        for arm in ARMS:
            guard();state,predictor=histories[arm]
            result=core.replay_request(state,predictor,row,trace,supplemental,guard=guard)
            layer,span=core.summarize_request(row,result['events'])
            _require(len(result['events'])==26*row['n_decode'],'Incomplete scoring events')
            compact['arms'][arm]={'by_layer':layer,'by_span':span,
                                  'decode_steps':result['decode_steps'],'empty':result['empty']}
            layer_rows[arm].extend(layer);span_rows[arm].extend(span)
            del result
        # Persist compact statistics before ACK; never retain raw a0 in output.
        seal(number-1,row,compact)
        del supplemental,a0,trace,compact
        guard();ack()
        print('completed validation requests:',number,'/',len(order),flush=True)
    paired={}
    if mode=='full':
        for family in ('coarse_only','fifo64'):
            paired[family]=core.paired_bootstrap(span_rows['baseline_'+family],span_rows['candidate_'+family],
                                                  CATEGORIES,draws=2000,seed=17)
    _require(not torch.cuda.is_initialized(),'CPU evaluator initialized CUDA')
    return {'passed':True,'mode':mode,'n_requests':len(order),'ordered_ids':[r['id'] for r in order],
            'banks':{k:v[2] for k,v in bank_data.items()},'by_layer':layer_rows,'by_span':span_rows,
            'paired':paired,'cuda_initialized':False,'model_forward':False,
            'scope':'WildChat development replay; not independent confirmation or a benchmark'}
