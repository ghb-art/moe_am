"""CPU validation peer using pre-existing authenticated IPC helpers.

The external supervisor must create its private socket directory and nonce,
prove 2 CPU/4 GiB limits, enforce the platform lease and seal both owners'
exit and GPU release. This helper alone is not a science-completion receipt.
"""
from __future__ import annotations
import gzip,os,socket
from pathlib import Path


def _need(ok,why):
    if not ok:raise ValueError(why)


def serve(*, identity, secret, ipc_directory, phase_directory, mode, smoke_ids,
          guard, budget, announce_ready):
    """Build both banks, stream a0 and produce compact request summaries.

    ``announce_ready`` must publish an identity-bound private endpoint to the
    supervisor; it is not permission to bypass owner/resource verification.
    """
    import torch
    from moe_am import coarse_1000_layer1 as study
    from moe_am.coarse_replay import context
    from moe_am.coarse1000_layer1_eval_worker import (ARMS,RequestSink,SocketReceiver,
        _csv_bytes,_publish_once,order_validation,summarize_stream)
    from .real_bank import load_banks
    from .producer import ordered_rows
    from .evaluator import evaluate
    from .oracle_proxy import Audit
    _need(mode in ('full','smoke') and isinstance(identity,str) and len(identity)==64
          and isinstance(secret,str) and len(secret)>=32
          and all(callable(x) for x in (guard,budget,announce_ready)),'Invalid identity or peer callbacks')
    _need(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
          and not torch.cuda.is_initialized(),'Expected fixed CPU-only image')
    ipc=Path(ipc_directory);phase=Path(phase_directory)
    _need(not ipc.is_symlink() and ipc.is_dir() and not phase.is_symlink() and
          phase.resolve().is_relative_to(study.ROOT.resolve()),'Unsafe IPC/output path')
    endpoint=ipc/'channel.sock';_need(not endpoint.exists() and not endpoint.is_symlink(),'Stale endpoint')
    listener=None;receiver=None
    with load_banks(guard=guard) as (banks,build,validation,embedding_audit,embedding):
        order=ordered_rows(validation,mode=mode,smoke_ids=smoke_ids)
        gate,module,provider=context(str(study.MODEL))
        audit=Audit(gate,guard=guard) if mode=='smoke' else None
        sink=RequestSink(phase/'requests',identity,order,guard=guard,budget=budget)
        try:
            listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
            listener.bind(str(endpoint));os.chmod(endpoint,0o600);listener.listen(1)
            receiver=SocketReceiver(listener,identity,secret,sink)
            guard();announce_ready(endpoint)
            result=evaluate(bank_data=banks,validation=validation,embedding=embedding,
                gate=gate,module=module,provider=provider,receive=receiver,
                seal=lambda number,row,compact:sink(compact),guard=guard,mode=mode,smoke_ids=smoke_ids,
                predictor_audit=audit)
            expected=[r['id'] for r in order]
            _need(sink.index==len(expected) and receiver.acked==expected and receiver.pending is None,
                  'CPU peer is missing an ACK or request')
            outputs={}
            for record in sink.sealed:
                path=Path(record['path']);outputs[str(path.relative_to(study.ROOT))]=record['sha256']
            oracle_passed=False
            if audit is not None:
                from moe_am.coarse1000_layer1_eval_worker import _canonical
                summary=audit.summary();expected_events={(arm,row['id'],step,target)
                    for arm in ARMS for row in order for step in (0,1) if step<row['n_decode']
                    for target in (1,12,26)}
                actual_events={(e['arm'],e['request_id'],e['decode_step'],e['target_layer'])
                               for e in summary['events']}
                summary['expected_events']=len(expected_events)
                summary['scope_complete']=(len(summary['events'])==len(actual_events)
                                           and actual_events==expected_events)
                summary['passed']=summary['passed'] and summary['scope_complete']
                path=phase/'scalar_oracle.json'
                outputs[str(path.relative_to(study.ROOT))]=_publish_once(
                    path,_canonical(summary),guard=guard,budget=budget)
                oracle_passed=summary['passed']
                _need(oracle_passed,'Smoke predictor scalar oracle mismatch; diagnostic retained')
            if mode=='full':
                by_layer=[dict(arm=arm,**r) for arm in ARMS for r in result['by_layer'][arm]]
                by_span=[dict(arm=arm,**r) for arm in ARMS for r in result['by_span'][arm]]
                paired=[dict(mode=family,**r) for family in ('coarse_only','fifo64') for r in result['paired'][family]]
                for name,data in (('by_request_layer.csv.gz',gzip.compress(_csv_bytes(by_layer),mtime=0)),
                                  ('by_request.csv.gz',gzip.compress(_csv_bytes(by_span),mtime=0)),
                                  ('summary.csv',_csv_bytes(summarize_stream(result['by_span']))),
                                  ('paired.csv',_csv_bytes(paired))):
                    path=phase/name;outputs[str(path.relative_to(study.ROOT))]=_publish_once(path,data,guard=guard,budget=budget)
            guard()
            return {'passed':True,'identity':identity,'mode':mode,'ordered_ids':expected,
                    'request_count':len(expected),'ack_count':len(receiver.acked),'pending':0,
                    'banks':result['banks'],'embedding':embedding_audit,'outputs':outputs,
                    'smoke_prediction_oracle_verified':oracle_passed,
                    'cuda_initialized':False,'model_forward':False,'raw_a0_persisted':False,
                    'owner_release_verified':False,
                    'caveat':'CPU peer result only; both owners and releases require supervisor validation'}
        finally:
            if receiver is not None:receiver.close()
            if listener is not None:listener.close()
