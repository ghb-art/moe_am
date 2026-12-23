"""Two real request smoke on the already admitted 895-slot model.

No GPU access, service modification or artifact creation occurs on import.
The launcher owns the admission lease, container and worker lifetime. A CPU
source/80-request receipt and the independently reviewed data are required
before model assembly; neither a mocked test nor a caller-written flag counts.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from .common import atomic_json, check_lease, digest, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_paper_wildchat1600_v1')
EX = Path('/opt/moe/data/execution/deepseek_paper_wildchat1600_v1')
MODEL = '/opt/moe/project/models/DeepSeek-V2-Lite-604d5664'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SELECTION_SHA = '8d1e57457d0f22f7fdd9490c58e37ff6bf0e948e08410094a308274342f4dd89'


def _need(condition, message):
    if not condition: raise ValueError(message)


def _regular(path, *, root=None):
    path = Path(path)
    _need(not path.is_symlink() and path.is_file(), 'Missing or unsafe evidence: '+str(path))
    if root is not None:
        _need(path.resolve().is_relative_to(Path(root).resolve()), 'Evidence escapes its scope')
    return path


def check_old80():
    """Verify the actual CPU controller and all its recorded source hashes."""
    source_path = _regular(EX/'old80_control_v3/sources.json', root=EX)
    status_path = _regular(EX/'old80_control_v3/status.json', root=EX)
    result_path = _regular(ROOT/'old80_equivalence.json', root=ROOT)
    hashes, status, result = read_json(source_path), read_json(status_path), read_json(result_path)
    required = {str(Path('/opt/moe/project/moe_am')/name) for name in
                ('paper1600_old80.py','paper1600_sealed_bank.py','paper1600_local.py',
                 'coarse1000_layer1_eval.py','fine_sim_lru_state.py','fine_replacement_policy.py',
                 'wildchat_ready_cpu.py')}
    required.update(str(Path('/opt/moe/project/coarse1000_lru64_v1')/name) for name in ('runner.py','policy.py'))
    _need(isinstance(hashes, dict) and set(hashes) == required,
          'Old80 source inventory differs')
    for path, wanted in hashes.items():
        p = _regular(path, root='/opt/moe/project')
        _need(sha_file(p) == wanted, 'Old80 audited source changed: '+str(p))
    _need(status.get('phase') == 'complete' and status.get('result_sha256') == sha_file(result_path),
          'Old80 actual controller has not sealed its matching result')
    _need(result.get('schema') == 'paper1600-old80-equivalence-v1' and result.get('passed') is True
          and result.get('requests') == 80 and result.get('cuda_initialized') is False
          and result.get('candidate_fallback_state_ids_equal') is True
          and result.get('selection_sha256') == SELECTION_SHA
          and type(result.get('events')) is int and result['events'] > 0
          and status.get('events') == result['events'], 'Old80 equivalence incomplete or mismatched')
    return {'result_sha256': sha_file(result_path), 'sources_sha256': sha_file(source_path),
            'status_sha256': sha_file(status_path), 'events': result['events']}


def preflight(job):
    """Require source-replayed review, deterministic streams, and CPU proof."""
    _need(isinstance(job, dict) and job.get('model_revision') == REVISION and job.get('model_path') == MODEL,
          'Fixed DeepSeek model identity differs')
    config_path = _regular(job.get('config_path', ''), root=ROOT)
    _need(config_path == ROOT/'config.json' and sha_file(config_path) == job.get('config_sha256'),
          'Frozen scientific config is missing or changed')
    config = read_json(config_path)
    _need(config.get('model_revision') == REVISION, 'Scientific config model revision differs')
    from .paper1600_source_manifest import verify
    source_identity = verify(config)
    _need(isinstance(config.get('source_sha256'), dict)
          and source_identity == digest(config['source_sha256']), 'Frozen complete science source inventory differs')
    from .paper1600_data_seal import lightweight_verify
    evidence = lightweight_verify(config)
    _need(evidence.get('passed') is True and isinstance(evidence.get('streams'), dict),
          'Independent review has not been reproduced')
    entry = evidence['streams'].get('main', {})
    path = _regular(entry.get('path',''), root=ROOT/'inputs')
    _need(sha_file(path) == entry.get('rows_sha256'), 'Frozen main stream changed')
    with path.open(encoding='utf-8') as file:
        rows = [json.loads(line) for line in file if line.strip()]
    _need(len(rows) == 1600 and len({r.get('id') for r in rows}) == 1600,
          'Frozen main stream is incomplete')
    ordered = json.dumps([r['id'] for r in rows], ensure_ascii=False, separators=(',', ':')).encode()
    _need(hashlib.sha256(ordered).hexdigest() == entry.get('order_sha256'), 'Frozen main order differs')
    return rows[:8], evidence, check_old80(), source_identity


def _gate_recorder(torch, model, modules):
    """Observe only Gate input/outputs, not a/m branches, in a smoke run."""
    from .adapters import hidden_input, tensor_output
    from .paper1600_bits import equal_tensor_bits
    class GateRecorder:
        def __init__(self):
            self.handles=[]; self.calls=0; self.phase=None; self.step=-1; self.rows={}
        def root(self, _module, args, kwargs):
            ids=kwargs.get('input_ids', args[0] if args else None)
            if ids is None or ids.ndim != 2 or ids.shape[0] != 1:
                raise RuntimeError('Smoke batch shape differs')
            self.phase='prefill' if self.calls == 0 else 'decode'
            if self.phase == 'decode':
                if ids.shape[1] != 1 or self.calls > 8: raise RuntimeError('Invalid smoke decode')
                self.step = self.calls - 1
            self.calls += 1
        def row(self, layer): return self.rows.setdefault((self.step,layer),{})
        def norm(self, layer):
            def hook(_module, _args, output):
                if self.phase == 'decode':
                    row=self.row(layer)
                    if 'norm' in row: raise ValueError('Duplicate native Norm')
                    row['norm']=tensor_output(output).detach().reshape(-1).to('cpu',copy=True)
            return hook
        def gate_pre(self, layer):
            def hook(_module,args,kwargs):
                if self.phase == 'decode':
                    row=self.row(layer)
                    if 'input' in row: raise ValueError('Duplicate native Gate input')
                    row['input']=hidden_input(args,kwargs).detach().reshape(-1).to('cpu',copy=True)
            return hook
        def gate_post(self, layer):
            def hook(_module,_args,output):
                if self.phase == 'decode':
                    if not isinstance(output,tuple) or len(output)!=3: raise ValueError('Native Gate shape changed')
                    row=self.row(layer)
                    if 'ids' in row: raise ValueError('Duplicate native Gate output')
                    row['logits'],row['weights'],row['ids']=(x.detach().reshape(-1).to('cpu',copy=True) for x in output)
            return hook
        def __enter__(self):
            try:
                self.handles.append(model.register_forward_pre_hook(self.root,with_kwargs=True))
                for layer in range(1,27):
                    gate=modules[layer][2].gate; norm=modules[layer][3]
                    self.handles.append(norm.register_forward_hook(self.norm(layer)))
                    self.handles.append(gate.register_forward_pre_hook(self.gate_pre(layer),with_kwargs=True))
                    self.handles.append(gate.register_forward_hook(self.gate_post(layer)))
                return self
            except BaseException:
                self.__exit__(None,None,None); raise
        def __exit__(self,*_args):
            for handle in self.handles:handle.remove()
            self.handles.clear()
        def check(self, steps):
            if set(self.rows) != {(t,l) for t in range(steps) for l in range(1,27)}:
                raise ValueError('Gate smoke event coverage incomplete')
            for item in self.rows.values():
                if (set(item) != {'norm','input','logits','weights','ids'}
                        or not equal_tensor_bits(torch,item['norm'],item['input'])):
                    raise ValueError('Native Norm output differs from Gate input')
            return 26*steps
    return GateRecorder()


def _same_gates(torch, left, right, native, steps):
    from .paper1600_bits import equal_tensor_bits
    count=left.check(steps)
    _need(right.check(steps)==count, 'Capture Gate coverage differs')
    for key, before in left.rows.items():
        after=right.rows[key]; t,layer=key
        for field in ('input','norm','logits','weights','ids'):
            a,b=before[field],after[field]
            _need(equal_tensor_bits(torch,a,b), 'Capture changed native Gate '+field)
        for field, tensor in (('logits',native['router_logits']), ('weights',native['expert_weights']), ('ids',native['expert_ids'])):
            want=tensor[t,layer-1].reshape(-1)
            _need(equal_tensor_bits(torch,after[field],want),
                  'Collected native Gate '+field+' differs from direct hook')
    return count


def _residual_replay(torch, captured):
    """Replay all BF16 residuals up to each of the 26 native Gate inputs."""
    from .paper1600_bits import equal_tensor_bits
    native,supp=captured['native'],captured['supplement']
    z=supp['embedding']+native['a'][:,0]
    _need(equal_tensor_bits(torch,z,supp['residual_z0']), 'Dense attention residual bits differ')
    for layer in range(1,27):
        z=(z+native['ffn'][:,layer-1])+native['a'][:,layer]
        _need(equal_tensor_bits(torch,z,native['router_residual'][:,layer-1]),
              'BF16 residual bits differ before physical layer '+str(layer))
    return captured['decode_steps']*27


def _baseline(ctx, layout, plan, cap, move, guard, row, maximum):
    """Native demand path: observe Gate only; never attach a/m capture hooks."""
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .history_live_b import PureDecodeObserver
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .paper1600_capture_live import checked_input
    ids = checked_input(row,ctx.tokenizer,ctx.model.config.vocab_size)
    phase=PureDecodeObserver(ctx.model,ctx.lease_path)
    recorder=_gate_recorder(torch,ctx.model,ctx.modules)
    state=None;ctx.claim()
    try:
        ctx.sink.reset(row['id']);reset_request_state(ctx.model);torch.manual_seed(17)
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(ctx.model))
        with torch.inference_mode(), ExitStack() as stack:
            stack.enter_context(recorder);stack.enter_context(phase)
            stack.enter_context(LruDispatchHooks(ctx.model,ctx.dispatch_proof,phase,'Pure',actor_check=lambda *_:None))
            state=stack.enter_context(install_persistent_lru(ctx,layout,plan,cap,move,guard,
                                                             mode='demand',request_id=row['id']))
            output=ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                      generation_config=generation_config(ctx.model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            ctx.model_stream.synchronize();guard();check_lease(ctx.lease_path)
            _need(isinstance(generated,list) and bool(generated) and len(generated)<=maximum,
                  'Baseline did not produce real token IDs')
            steps=len(generated)-1;recorder.check(steps)
            ctx.release();ctx.sink.release(expected_predictions=0)
        snapshot=ctx.expert_slot_engine.snapshot_metadata()
        _need(snapshot is not None and state is not None and state.get('transfer_records') is not None,
              'Baseline cache did not drain')
        return dict(generated_token_ids=generated,decode_steps=steps,
                    stop_reason=_stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum),
                    recorder=recorder, snapshot=snapshot)
    except BaseException as error:
        if ctx.active:
            try:ctx.release()
            except BaseException as cleanup:error.add_note('Request release failed; discard worker: '+repr(cleanup))
        raise


def _restore_start(engine, snapshot, guard):
    """Restore the actual prior physical values, not metadata alone."""
    engine.reset_stream()
    if snapshot is not None:
        engine.restore_checkpoint(snapshot,observe=guard)


def _source_hashes():
    files = ('paper1600_smoke_worker.py','paper1600_capture_live.py','paper1600_capture.py',
             'paper1600_model.py','paper1600_cache.py','paper1600_dataset_verify.py',
             'history_capture_v2.py','joint_collector.py','collector.py')
    base=Path(__file__).parent
    return {str(base/name): sha_file(_regular(base/name,root='/opt/moe/project')) for name in files}


def run(job, guard):
    """Run the admitted real smoke and publish only after successful cleanup."""
    _need(callable(guard) and bool(job.get('lease_path')), 'External business lease is required')
    # Data and old-80 proof are checked before any model/GPU imports or assembly.
    guard();check_lease(job['lease_path'])
    rows,evaluation,old80,source_identity=preflight(job)
    import torch
    from . import paper1600_cache,paper1600_model,paper1600_capture_live
    from . import prefetch_p75_cache as capacity,cache_transfer_probe as probe
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .shared_during_copy import cache_binding,SharedDuringCopies
    from .prefetch_native_h2d import installed as native_h2d,load as h2d_load
    from .prefetch_transfer_finish import installed as transfer_finish
    from .prefetch_cache_fast import installed as cache_fast
    from .prefetch_hotpath import installed as hotpath
    from .prefetch_runtime_capture import installed as native_export
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .cache_ablation_gpu import _apply_precision
    from .paper_wildchat_supervisor import budget
    from .collector import json_native_info
    _need(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1,
          'Expected pinned Torch and one-thread execution')
    output=ROOT/'smoke'/'complete.json'
    _need(not output.exists() and not output.is_symlink(), 'Refuse to overwrite an existing smoke receipt')
    budget(0); guard();check_lease(job['lease_path']);_apply_precision(torch)
    h2d=h2d_load(); ctx=None;memory_guard=None;records=[];sources=_source_hashes(); setup=None
    external_guard=lambda:(guard(),check_lease(job['lease_path']))
    with ExitStack() as stack:
        stack.enter_context(capacity.memory_target());stack.enter_context(paper1600_cache.installed());stack.enter_context(cache_binding())
        memory_guard=SampledMemoryGuard(probe.nvml_snapshot,probe.enforce_device_limit,job['lease_path'],
            interval=.5,stale_after=3.,fault_path=ROOT/'smoke'/'memory_fault.json').start()
        try:
            indexed={row['id']:{k:row[k] for k in ('id','category','document_group','prompt')} for row in rows}
            metadata={row['id']:{'input_ids':row['input_ids']} for row in rows}
            with execution('demand',torch),shared():
                ctx,layout,plan,cap,move,_,_,setup=paper1600_model.build(job,memory_guard,arm='demand',
                    records=indexed,metadata=metadata)
            compute=SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)
            ctx.expert_slot_engine.reset_stream()
            meaningful=0
            for row in rows:
                external_guard(); start=ctx.expert_slot_engine.snapshot_metadata()
                def trial(kind):
                    with execution('demand',torch),shared(),ExitStack() as scopes:
                        from .paper1600_prefill import installed as prefill_installed
                        scopes.enter_context(prefill_installed())
                        scopes.enter_context(native_h2d(ctx,module=h2d));scopes.enter_context(transfer_finish(True))
                        scopes.enter_context(cache_fast(True));scopes.enter_context(hotpath(True))
                        scopes.enter_context(native_export());scopes.enter_context(compute.installed(audit=False))
                        if kind=='baseline':
                            result=_baseline(ctx,layout,plan,cap,move,memory_guard,row,9)
                        else:
                            recorder=_gate_recorder(torch,ctx.model,ctx.modules)
                            with recorder:
                                result=paper1600_capture_live.capture(ctx,layout,plan,cap,move,memory_guard,row,maximum=9)
                            result['recorder']=recorder
                        compute.validate(result['decode_steps'])
                        return result
                baseline=trial('baseline')
                _restore_start(ctx.expert_slot_engine,start,memory_guard)
                captured=trial('capture')
                _need(baseline['generated_token_ids']==captured['generated_token_ids']
                      and baseline['stop_reason']==captured['stop_reason']
                      and baseline['decode_steps']==captured['decode_steps'], 'Capture changed generation or stop reason')
                steps=captured['decode_steps'];gate_checks=_same_gates(torch,baseline['recorder'],captured['recorder'],captured['native'],steps)
                bitwise_residual_checks=_residual_replay(torch,captured)
                _need(baseline['snapshot']==captured['completed_cache_snapshot'],
                      'Matched cold/warm inputs produced different actual cache state')
                records.append(dict(id=row['id'],category=row['category'],decode_steps=steps,
                    start_state='cold' if start is None else 'warm', generated_token_ids=captured['generated_token_ids'],
                    stop_reason=captured['stop_reason'], gate_checks=gate_checks,
                    route_checks=captured['route_checks'],residual_checks=captured['residual_checks'],
                    bitwise_residual_replay_checks=bitwise_residual_checks,
                    cache_checks=len(captured['cache_checks']), same_generation=True,same_native_gate=True,
                    same_completed_expert_cache=True, hook_scope='baseline Gate/Norm inspection only; capture adds real a/m hooks'))
                if steps:meaningful+=1
                if len(records)>=2 and meaningful>=2:break
            _need(len(records)>=2 and meaningful>=2, 'First eight fixed requests cannot cover two real decode smokes')
            external_guard()
            with memory_guard.lock:
                gpu=dict(sampled_peak_bytes=memory_guard.max_device_used_bytes,samples=memory_guard.samples,
                         sampled_target_bytes=24_000_000_000,hard_instantaneous_limit=False)
        finally:
            import sys
            from .paper1600_cleanup import close_resources
            close_resources(ctx, memory_guard, sys.exception(), close_slots=close_persistent_slots)
    # A receipt does not itself prove container exit; the supervisor must check
    # the actual container and CUDA context after the worker returns.
    from .paper1600_source_manifest import verify
    _need(_source_hashes()==sources and verify(read_json(job['config_path']))==source_identity,
          'Science code changed while running')
    _need(check_old80()==old80, 'Old80 proof changed while running')
    result=dict(schema='paper1600-real-smoke-v1',passed=True,model_revision=REVISION,
        config_sha256=job['config_sha256'],evaluation_sha256=evaluation['evaluation_sha256'],
        old80_receipt_sha256=old80['result_sha256'],old80_evidence=old80,source_sha256=sources,
        source_identity=source_identity,
        request_count=len(records),nonempty_decode_requests=meaningful,requests=records,
        generation_equal=True,native_gate_equal=True,real_branch_residual_verified=True,
        actual_cache_and_input_verified=True,sampled_gpu=gpu,setup=json_native_info(setup),
        baseline_scope='native Norm/Gate hooks only, no a/m collection hooks',
        native_gate_scope='decode only; baseline and capture prefill routing is not separately compared',
        branch_residual_scope=('real single-token decode; bitwise replay through 26 Gate inputs; '
                               'final layer 26 FFN post-residual checked numerically only'),
        expert_slot_engine_closed_in_worker=True,
        model_and_cuda_release='not proven by worker receipt; supervisor must verify after container exit')
    budget(2<<20);atomic_json(output,result)
    return result
