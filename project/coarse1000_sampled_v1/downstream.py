"""Data-plane adapters for sampled-bank m0 replay and four-arm validation.

The caller owns resource admission, the active lease, CUDA lifecycle, stage
receipts and scientific source snapshots. These functions never start a model
or a subprocess and never modify legacy study files.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import gzip
import socket
import os
from pathlib import Path
import tempfile

from moe_am.common import atomic_json, check_lease, digest, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_sampled_v1')
DATA = ROOT / 'supplement' / 'selected_m0'


def _need(ok, text):
    if not ok:
        raise ValueError(text)


def selection_inputs(provider):
    """Verify selected bank and build a source-coordinate union with old 1000."""
    from moe_am import coarse_1000_layer1 as study, coarse1000_layer1_worker as old
    config = provider.read_config()
    receipt = provider.verify_selection_receipt(config)
    source_sha = sha_file(old.BUILD)
    _need(config['build_manifest_sha256'] == source_sha == receipt['build_manifest_sha256'],
          'Build manifest does not match selected bank')
    selected_path = Path(receipt['selection_path'])
    _need(not selected_path.is_symlink() and selected_path.is_file()
          and sha_file(selected_path) == receipt['selection_sha256'], 'Selected bank changed')
    candidate, baseline = read_json(selected_path), read_json(old.OLD)
    legacy = study.verify_config()
    _need(sha_file(old.OLD) == legacy['input_manifest_sha256'][str(old.OLD)],
          'Baseline bank changed')
    build, validation = old.manifests()
    from moe_am.coarse1000_layer1_eval import validate_disjoint
    validate_disjoint(build, validation)
    coordinates = old.selected_coordinates(candidate, baseline, build)
    grouped = {}
    for rid, step in coordinates:
        grouped.setdefault(rid, []).append(step)
    _need(bool(coordinates) and len(coordinates) <= 2000, 'Invalid union size')
    return {'selection_config':config, 'selection_receipt':receipt,
            'candidate':candidate, 'baseline':baseline, 'build':build,
            'validation':validation, 'coordinates':coordinates, 'grouped':grouped,
            'selection_sha256':receipt['selection_sha256'],
            'baseline_sha256':sha_file(old.OLD), 'model_revision':old.REVISION}


def value_binding(info, row, values_identity):
    _need(isinstance(values_identity, str) and len(values_identity) == 64,
          'Expected an explicit new values identity')
    return {'schema':'coarse1000-sampled-m0-v1', 'model_revision':info['model_revision'],
            'values_identity':values_identity, 'selection_sha256':info['selection_sha256'],
            'baseline_sha256':info['baseline_sha256'], 'request_id':row['id'],
            'source_trace_sha256':row['trace_sha256']}


def values_config(info):
    """Bind new data to verified selection, source, and implementation."""
    body = {'schema':'coarse1000-sampled-values-v1',
            'selection_identity':info['selection_config']['identity'],
            'continuation_identity':info['selection_config']['continuation_identity'],
            'build_manifest_sha256':info['selection_config']['build_manifest_sha256'],
            'selection_sha256':info['selection_sha256'], 'baseline_sha256':info['baseline_sha256'],
            'model_revision':info['model_revision'], 'downstream_sha256':sha_file(__file__)}
    return dict(body, identity=digest(body))


def _paths(directory, rid):
    directory = Path(directory)
    _need(not directory.is_symlink() and directory.resolve().is_relative_to(ROOT.resolve()),
          'Values directory outside sampled study')
    stem = hashlib.sha256(rid.encode()).hexdigest()[:24]
    return directory / (stem + '.safetensors'), directory / (stem + '.json')


def read_value(row, identity, *, directory=DATA, guard=lambda:None):
    """Read a receipt-bound raw BF16 m0 sidecar as native CPU tensors."""
    import torch
    from safetensors import safe_open
    guard(); path, receipt_path = _paths(directory, row['id'])
    _need(not path.is_symlink() and path.is_file() and not receipt_path.is_symlink()
          and receipt_path.is_file(), 'Selected m0 sidecar missing')
    receipt = read_json(receipt_path)
    _need(receipt.get('passed') is True and receipt.get('request_id') == row['id']
          and receipt.get('identity') == digest(identity) and receipt.get('path') == str(path.resolve())
          and receipt.get('sha256') == sha_file(path) and receipt.get('bytes') == path.stat().st_size
          and set(receipt.get('fields', [])) == {'decode_steps','input_token_ids','dense_m0'},
          'Selected m0 receipt differs')
    with safe_open(str(path), framework='pt', device='cpu') as source:
        _need(set(source.keys()) == {'decode_steps','input_token_ids','dense_m0'}, 'Unexpected sidecar fields')
        result = {k:source.get_tensor(k) for k in source.keys()}
    _need(result['dense_m0'].dtype == torch.bfloat16, 'm0 is not native BF16')
    return result, receipt


def _publish_value(row, identity, payload, *, directory, lease, budget):
    from safetensors.torch import save_file
    path, receipt_path = _paths(directory, row['id'])
    check_lease(lease)
    if receipt_path.exists():
        return read_value(row, identity, directory=directory, guard=lambda:check_lease(lease))[1]
    _need(not path.exists() and not path.is_symlink(), 'Unsealed value data requires inspection')
    nbytes = sum(int(t.numel() * t.element_size()) for t in payload.values())
    budget(nbytes + (64 << 10));path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.stem + '-', suffix='.partial', dir=path.parent)
    os.close(fd); temporary = Path(name)
    try:
        save_file(payload, str(temporary))
        with temporary.open('rb') as stream: os.fsync(stream.fileno())
        check_lease(lease);budget(64 << 10)
        os.link(temporary, path)
        metadata = {'passed':True, 'request_id':row['id'], 'identity':digest(identity),
                    'path':str(path.resolve()), 'sha256':sha_file(path),
                    'bytes':path.stat().st_size, 'fields':sorted(payload)}
        atomic_json(receipt_path, metadata)
        return metadata
    finally:
        temporary.unlink(missing_ok=True)


def replay_values(info, *, values_identity, model, gate, lease, budget,
                  memory=lambda:None, directory=DATA):
    """Replay native BF16 m0 only for old/new union coordinates, per request."""
    import torch
    from moe_am import coarse1000_layer1_worker as old
    from moe_am.coarse1000_layer1_supplement import replay_request
    _need(callable(memory) and callable(budget), 'Explicit memory and budget callbacks required')
    guard = lambda:check_lease(lease)
    receipts = []
    for row in info['build']['traces']:
        wanted = info['grouped'].get(row['id'])
        if wanted is None: continue
        guard();memory();steps, ids = old._source_coordinates(row, guard)
        identity = value_binding(info, row, values_identity)
        path, receipt = _paths(directory, row['id'])
        if receipt.exists():
            saved, metadata = read_value(row, identity, directory=directory, guard=guard)
        else:
            trace, metadata_source = old.source_request(row, 'build', guard)
            out = replay_request(model, trace, metadata_source, gate, source_schema='wildchat_build', lease=lease)
            payload = {'decode_steps':out['decode_steps'][wanted].contiguous(),
                       'input_token_ids':out['input_token_ids'][wanted].contiguous(),
                       'dense_m0':out['dense_m0'][wanted].contiguous()}
            _need(torch.isfinite(payload['dense_m0'].float()).all().item(), 'Nonfinite selected m0')
            metadata = _publish_value(row, identity, payload, directory=directory, lease=lease, budget=budget)
            saved, _ = read_value(row, identity, directory=directory, guard=guard)
            _need(torch.equal(saved['dense_m0'].view(torch.uint16), payload['dense_m0'].view(torch.uint16)),
                  'Saved m0 bits differ')
            del trace, metadata_source, out, payload
        _need(saved['decode_steps'].tolist() == wanted and torch.equal(saved['input_token_ids'], ids[wanted])
              and tuple(saved['dense_m0'].shape) == (len(wanted), 2048), 'Saved m0 coordinates differ')
        receipts.append({'request_id':row['id'], 'source_trace_sha256':row['trace_sha256'],
                         'decode_steps':wanted, 'receipt_sha256':sha_file(receipt)})
        print('sampled selected m0:',len(receipts),'/',len(info['grouped']),flush=True)
    _need(len(receipts) == len(info['grouped']), 'Some selected requests were not replayed')
    return {'passed':True, 'values_identity':values_identity, 'selection_sha256':info['selection_sha256'],
            'baseline_sha256':info['baseline_sha256'], 'request_count':len(receipts),
            'selected_coordinate_count':len(info['coordinates']), 'receipts':receipts}


def verify_values(info, values_identity, *, directory=DATA, guard=lambda:None):
    """Recheck every data file and original input coordinate on resume."""
    import torch
    from moe_am import coarse1000_layer1_worker as old
    count = 0
    for row in info['build']['traces']:
        wanted = info['grouped'].get(row['id'])
        if wanted is None: continue
        guard();saved, _ = read_value(row, value_binding(info, row, values_identity),
                                    directory=directory, guard=guard)
        _, ids = old._source_coordinates(row, guard)
        _need(saved['decode_steps'].tolist() == wanted and torch.equal(saved['input_token_ids'], ids[wanted])
              and tuple(saved['dense_m0'].shape) == (len(wanted), 2048)
              and torch.isfinite(saved['dense_m0'].float()).all().item(), 'm0 verification failed')
        count += 1
    _need(count == len(info['grouped']), 'm0 request coverage differs')
    return {'passed':True, 'values_identity':values_identity, 'request_count':count,
            'selected_coordinate_count':len(info['coordinates'])}


def evaluate(*, bank_data, validation, embedding, gate, module, provider,
             receive, seal, guard, mode='full', smoke_ids=None, predictor_audit=None):
    """Reuse existing causal CPU evaluator and its four-arm/FIFO semantics."""
    from coarse1000_validation_v2.evaluator import evaluate as original
    return original(bank_data=bank_data, validation=validation, embedding=embedding,
                    gate=gate, module=module, provider=provider, receive=receive,
                    seal=seal, guard=guard, mode=mode, smoke_ids=smoke_ids,
                    predictor_audit=predictor_audit)


@contextmanager
def load_banks(provider, values_identity, *, guard, budget, verify_owner, directory=DATA):
    """Adapt the verified v2 bank loader to the new selection and m0 files.

    The substitutions are scoped to this process and reversed before exit;
    scientific source files and their old identities remain unchanged.
    ``verify_owner`` must check this new values worker's exit and release.
    """
    from unittest.mock import patch
    from coarse1000_select_v2 import runner as old_selection
    from coarse1000_values_v2 import runner as old_values
    from coarse1000_validation_v2 import real_bank
    from moe_am import coarse1000_layer1_eval_worker as old_reader, coarse_1000_layer1 as study
    _need(all(callable(x) for x in (guard,budget,verify_owner)), 'Explicit callbacks required')
    guard();info=selection_inputs(provider)
    _need(verify_owner() is True, 'Values worker release not verified')
    verify_values(info,values_identity,directory=directory,guard=guard);budget(2<<20)
    selected_config=info['selection_config']; selected_receipt=info['selection_receipt']
    value_config={'identity':values_identity, 'continuation_identity':selected_config['continuation_identity'],
                  'selection_identity':selected_config['identity'], 'selection_sha256':info['selection_sha256'],
                  'baseline_sha256':info['baseline_sha256'],
                  'build_manifest_sha256':selected_config['build_manifest_sha256']}
    original_reader=old_reader.read_sidecar
    def read_compatible(folder,request_id,identity,*,fields,guard=lambda:None):
        if Path(folder).resolve()==Path(directory).resolve():
            row=next((x for x in info['build']['traces'] if x['id']==request_id),None)
            _need(row is not None and identity==value_binding(info,row,values_identity), 'Value identity differs')
            tensors,receipt=read_value(row,identity,directory=directory,guard=guard)
            _need(set(fields).issubset(tensors), 'Requested value fields missing')
            return {key:tensors[key] for key in fields},receipt
        return original_reader(folder,request_id,identity,fields=fields,guard=guard)
    with (patch.object(study,'budget',side_effect=budget),
          patch.object(old_selection,'read_config',return_value=selected_config),
          patch.object(old_selection,'verify_selection_receipt',return_value=selected_receipt),
          patch.object(old_values,'read_config',return_value=value_config),
          patch.object(old_values,'verify_values_receipt',return_value=True),
          patch.object(old_values,'DATA',Path(directory)),
          patch.object(old_values,'binding',side_effect=lambda config,row:value_binding(info,row,values_identity)),
          patch.object(old_reader,'read_sidecar',side_effect=read_compatible)):
        with real_bank.load_banks(guard=guard) as result:
            yield result


def equal_capacity_banks(bank_data, baseline_selection, candidate_count):
    """Return a baseline trimmed by original rank when the candidate is short."""
    import numpy as np
    _need(type(candidate_count) is int and 1 <= candidate_count <= 1000,
          'Invalid candidate size')
    arrays, coords, meta = bank_data['baseline']
    records = sorted(baseline_selection['representatives'], key=lambda x:x['selection_rank'])
    _need(len(records) == 2500 and [r['selection_rank'] for r in records] == list(range(2500)),
          'Baseline rank sequence differs')
    selected={(r['request_id'],r['decode_step']) for r in records[:candidate_count]}
    indices=[i for i,row in enumerate(coords) if (row['request_id'],row['decode_step']) in selected]
    _need(len(indices)==candidate_count, 'Baseline prefix coordinates are missing')
    trimmed={name:np.take(array,indices,axis=1 if name in ('keys_a','keys_m','flags') else 0)
             for name,array in arrays.items()}
    metadata=dict(meta,records=candidate_count,original_rank_prefix=candidate_count,
                  numeric_payload_bytes=sum(int(array.nbytes) for array in trimmed.values()))
    if trimmed['values_a'].shape[1] == 27 and trimmed['values_m'].shape[1] == 27:
        metadata['padding_bytes']=int(trimmed['values_a'][:,0].nbytes + trimmed['values_m'][:,26].nbytes)
    return dict(bank_data,baseline=(trimmed,[coords[i] for i in indices],metadata))


def render_report(selection, coverage, cpu, smoke_cpu, gpu_smoke, oracle,
                  summaries, paired, storage, *, equal_capacity=None):
    """Render the existing paired report with an explicit sampled-method label."""
    from coarse1000_validation_v2.report import render
    text=render(selection,coverage,cpu,smoke_cpu,gpu_smoke,oracle,summaries,paired,storage)
    text=text.replace('selection_v2/coverage.json.gz','selection/coverage.json.gz')
    result=('# 抽样GPU粗库对照\n\n'
            '本轮使用每请求最多8条候选、4条覆盖样本，每次最多128条候选的抽样贪心；'
            'GPU FP32相似度和FP64收益构成近似选库。每请求最多4条仅用于选点收益估计；'
            '事后覆盖诊断使用全部合法历史，报告中的有效候选指该全池，而非选点抽样。\n\n'+text)
    count=selection['selected_count']
    if count < 1000:
        _need(isinstance(equal_capacity,dict) and equal_capacity.get('baseline_records')==count
              and isinstance(equal_capacity.get('summaries'),list)
              and isinstance(equal_capacity.get('paired'),list),
              'A short candidate bank requires an actual equal-capacity validation')
        result+='\n## 相同容量补充对照\n\n'
        result+=f'旧库按原选择顺序取前 {count} 条；以下数值由另一次实际四组回放得到。\n\n'
        result+='| 范围 | 层 | 方法 | 指标 | 差值及95%区间 |\n|---|---|---|---|---:|\n'
        for row in equal_capacity['paired']:
            _need(int(row.get('draws',0))==2000 and int(row.get('seed',-1))==17,
                  'Equal-capacity bootstrap settings differ')
            result+=('| {scope} | {layer_span} | {mode} | {metric} | '
                     '{difference} [{ci95_low}, {ci95_high}] |\n').format(**row)
    return result


def native_worker(lease, action, *, budget):
    """Run an admitted native-model operation; never claim owner release here.

    The outer resource owner must enforce admission and verify process/GPU
    release. ``action`` receives (model, gate, memory_monitor), and should
    atomically seal its own outputs before returning.
    """
    import gc
    import torch
    from moe_am import coarse_1000_layer1 as study, coarse1000_layer1_worker as old
    from moe_am.history_capture_v2 import decoder_spec, load_native, runtime_precision, validate_architecture
    from moe_am.local_single_cpu_core import CpuGateBank
    from moe_am.gamma_async_cpu_index import CpuGammaGate
    from moe_am.wildchat_collect import _memory_guard, _parameter_device_bytes
    _need(callable(action) and callable(budget), 'Explicit action and budget are required')
    check_lease(lease);budget(1 << 20);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('highest')
    expected=read_json(old.SOURCE/'collection/build/identity.json')
    _need(runtime_precision()==expected['binding']['precision'], 'Original precision differs')
    native={'model_key':'deepseek','model_path':str(study.MODEL),'revision':old.REVISION,
            'lease_path':lease,'gpu_memory_gib':34,'cpu_memory_gib':48}
    memory=_memory_guard(lease,ROOT);model=tokenizer=modules=gate=None
    try:
        torch.cuda.reset_peak_memory_stats()
        model,tokenizer,loading,proof=load_native(native)
        memory();spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
        _need(spec['source_sha256']==expected['binding']['model_source_sha256'], 'Native decoder source differs')
        gate=CpuGammaGate(CpuGateBank.from_checkpoint(study.MODEL,layers=(1,2)))
        result=action(model,gate,memory)
        torch.cuda.synchronize();memory();check_lease(lease)
        return {'passed':True,'result':result,'native_source_sha256':spec['source_sha256'],
                'precision':runtime_precision(),'official_proof':proof,
                'parameter_device_bytes':_parameter_device_bytes(model),
                'owner_release_verified':False}
    finally:
        if torch.cuda.is_initialized():torch.cuda.synchronize()
        modules=gate=tokenizer=model=None;gc.collect();memory.stop()


def run_values_worker(provider, *, lease, budget):
    """Run the actual native replay inside an externally admitted worker."""
    info=selection_inputs(provider);config=values_config(info)
    def run(model,gate,memory):
        return replay_values(info,values_identity=config['identity'],model=model,gate=gate,
                             lease=lease,budget=budget,memory=memory)
    result=native_worker(lease,run,budget=budget)
    _need(selection_inputs(provider)['selection_sha256']==info['selection_sha256'], 'Selection changed during replay')
    result['values_config']=config
    return result


def run_validation_producer(*, validation, mode, smoke_ids, lease, budget, sock, secret, identity):
    """Send native a0 over authenticated IPC; caller owns both process lifecycles."""
    from coarse1000_validation_v2.producer import ordered_rows, run_rows
    rows=ordered_rows(validation,mode=mode,smoke_ids=smoke_ids)
    def run(model,gate,memory):
        return run_rows(rows,model=model,gate=gate,sock=sock,secret=secret,identity=identity,
                        lease=lease,guard=lambda:check_lease(lease),memory=memory)
    return native_worker(lease,run,budget=budget)


def serve_validation(*, selection_provider, values_identity, verify_owner, identity, secret,
                     ipc_directory, phase_directory, mode, smoke_ids, guard, budget,
                     announce_ready, equal_capacity=False):
    """Build both banks, stream a0 and produce compact request summaries.

    ``announce_ready`` must publish an identity-bound private endpoint to the
    supervisor; it is not permission to bypass owner/resource verification.
    """
    import torch
    from moe_am import coarse_1000_layer1 as study
    from moe_am.coarse_replay import context
    from moe_am.coarse1000_layer1_eval_worker import (ARMS,RequestSink,SocketReceiver,
        _csv_bytes,_publish_once,order_validation,summarize_stream)
    from coarse1000_validation_v2.producer import ordered_rows
    from coarse1000_validation_v2.oracle_proxy import Audit
    _need(mode in ('full','smoke') and isinstance(identity,str) and len(identity)==64
          and isinstance(secret,str) and len(secret)>=32
          and all(callable(x) for x in (guard,budget,announce_ready)),'Invalid identity or peer callbacks')
    _need(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
          and not torch.cuda.is_initialized(),'Expected fixed CPU-only image')
    ipc=Path(ipc_directory);phase=Path(phase_directory)
    _need(not ipc.is_symlink() and ipc.is_dir() and not phase.is_symlink() and
          phase.resolve().is_relative_to(ROOT.resolve()),'Unsafe IPC/output path')
    endpoint=ipc/'channel.sock';_need(not endpoint.exists() and not endpoint.is_symlink(),'Stale endpoint')
    listener=None;receiver=None
    with load_banks(selection_provider, values_identity, guard=guard, budget=budget,
                    verify_owner=verify_owner) as (banks,build,validation,embedding_audit,embedding):
        if equal_capacity:
            selected_info=selection_inputs(selection_provider)
            candidate_count=selected_info['candidate']['selected_count']
            banks=equal_capacity_banks(banks,selected_info['baseline'],candidate_count)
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
                path=Path(record['path']);outputs[str(path.relative_to(ROOT))]=record['sha256']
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
                outputs[str(path.relative_to(ROOT))]=_publish_once(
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
                    path=phase/name;outputs[str(path.relative_to(ROOT))]=_publish_once(path,data,guard=guard,budget=budget)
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
