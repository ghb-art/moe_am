"""Independent full-request 16-case audit and nonblocking readiness worker.

No implicit GPU admission or platform changes.  The caller provides the same
lease/guard as the formal worker.  The complete 16-request stream is replayed
in its original order; only the first eight real decode steps are inspected.
All instrumentation is diagnostic and stored outside the formal timing tree.
"""
from contextlib import ExitStack, contextmanager
import gzip
import inspect
import json
from pathlib import Path
import textwrap
from unittest.mock import patch

from .common import read_json, sha_file


def _rewrite(source, edits):
    """Refuse silent source drift and prove edits are independently reversible."""
    changed = source
    for before, after, count in edits:
        if changed.count(before) != count:
            raise RuntimeError('Diagnostic source boundary changed: ' + before)
        changed = changed.replace(before, after)
    restored = changed
    for before, after, count in reversed(edits):
        if restored.count(after) != count:
            raise RuntimeError('Diagnostic source extension is ambiguous: ' + after)
        restored = restored.replace(after, before)
    if restored != source:
        raise RuntimeError('Diagnostic source changed outside declared boundaries')
    return changed


def _function(original, edits, namespace=None):
    source = textwrap.dedent(inspect.getsource(original))
    changed = _rewrite(source, edits)
    scope = dict(original.__globals__)
    if namespace:
        scope.update(namespace)
    exec(compile(changed, __file__ + '<independent-audit>', 'exec'), scope)
    return scope[original.__name__]


def _runner(arm, limit):
    from . import first_layer_prefetch_live, fate_small_live, cpu_prefetch_live
    from . import paper1600_live, paper1600_fate
    original = {'local': first_layer_prefetch_live.run,
                'fate': fate_small_live.run_request,
                'demand': cpu_prefetch_live.run}[arm]
    edits = []
    if arm != 'demand':
        edits.append(('nonlocal audit_count\n',
                      'nonlocal audit_count\n            if step >= _paper_audit_steps:return\n', 1))
    if arm == 'local':
        edits.extend((
            ("'decode_ms':(model_done-start_decode)/1e6", "'decode_ms':_paper_decode_ms(model_done,start_decode)", 1),
            ("'prefill_ms':(start_decode-observer.prefill_start_ns)/1e6", "'prefill_ms':_paper_prefill_ms(model_done,start_decode,observer.prefill_start_ns)", 1),
            ("wanted={k:steps*(27 if k in ('a','ffn') else 26)", "wanted={k:min(steps,_paper_audit_steps)*(27 if k in ('a','ffn') else 26)", 1),
            ('audit_count!=steps*26', 'audit_count!=min(steps,_paper_audit_steps)*26', 1),
        ))
    elif arm == 'demand':
        edits.extend((
            ("wanted={k:steps*(27 if k in ('a','ffn') else 26)", "wanted={k:min(steps,_paper_audit_steps)*(27 if k in ('a','ffn') else 26)", 1),
            ("(mode!='demand' and audit_count!=steps*25)", "(mode!='demand' and audit_count!=min(steps,_paper_audit_steps)*25)", 1),
        ))
    else:
        edits.extend((
            ('decode_ms=(model_done-observer.first_ready_ns)/1e6', 'decode_ms=_paper_decode_ms(model_done,observer.first_ready_ns)', 1),
            ('prefill_ms=(observer.first_ready_ns-observer.prefill_start_ns)/1e6', 'prefill_ms=_paper_prefill_ms(model_done,observer.first_ready_ns,observer.prefill_start_ns)', 1),
            ('from .cache_ablation_live import BoundaryTracker, verify_prediction_events, verify_transfer_records',
             'from .cache_ablation_live import BoundaryTracker, verify_transfer_records\n    from .paper1600_fate import verify_prediction_events_26 as verify_prediction_events', 1),
            ('from .fate_small_core import FateRequest, FateActor',
             'from .fate_small_core import FateActor\n    from .paper1600_fate import FateRequest26 as FateRequest', 1),
            ('target_layers=tuple(range(2, 27))', 'target_layers=tuple(range(1, 27))', 1),
            ('for layer in range(2, 27):', 'for layer in range(1, 27):', 1),
            ('steps*25', 'steps*26', 2),
            ('actor = FateActor(predictor, pool, lease_path=ctx.lease_path)',
             'actor = FateActor(predictor, pool, lease_path=ctx.lease_path)\n        ctx.last_gpu_actor = actor', 1),
            ("wanted = {k:steps*(27 if k in ('a', 'ffn') else 26)", "wanted = {k:min(steps,_paper_audit_steps)*(27 if k in ('a', 'ffn') else 26)", 1),
            ('audit_count != steps*26', 'audit_count != min(steps,_paper_audit_steps)*26', 1),
        ))
    return _function(original, edits, dict(_paper_audit_steps=limit,
        _paper_decode_ms=paper1600_live.decode_ms, _paper_prefill_ms=paper1600_live.prefill_ms,
        observer_class=paper1600_fate.observer_class))


def _incremental_init(limit):
    from .cpu_incremental_actor import IncrementalActor
    return _function(IncrementalActor.__init__, [
        ("if getattr(predictor, 'audit_callback', None) is not None:",
         "if packet.step < _paper_audit_steps and getattr(predictor, 'audit_callback', None) is not None:", 1)
    ], {'_paper_audit_steps': limit})


def _first_scope(limit):
    from . import first_layer_prefetch_runtime as prior, paper1600_local as local
    source = textwrap.dedent(inspect.getsource(prior.installed.__wrapped__))
    source = _rewrite(source, [
        ('@contextmanager\n', '# diagnostic context wrapper applied after compilation\n', 1),
        ('    from .first_layer_prefetch_core import CombinedHistory\n', '    # diagnostic uses the existing 26-layer history\n', 1),
        ('    ctx.cpu_history = CombinedHistory(old_history, ctx.first_history)', '    ctx.cpu_history = old_history', 1),
        ('    first_inputs = ctx.first_inputs\n',
         '    first_inputs = ctx.first_inputs\n'
         '    if "smoke_checks" in vars(first_inputs):\n'
         '        raise ValueError("Stale first-layer audit shadow counter")\n', 1),
        ('                    first_inputs.smoke_checks += 3',
         '                    first_inputs._base.smoke_checks += 3', 1),
        ('            rows, stats = super().finish()\n',
         '            rows, stats = super().finish()\n'
         '            if "smoke_checks" in vars(first_inputs):\n'
         '                raise ValueError("First-layer audit shadow appeared before drain")\n', 1),
        ("if getattr(ctx, 'first_audit_record', None) is not None:",
         "if p.step < _paper_audit_steps and getattr(ctx, 'first_audit_record', None) is not None:", 1),
    ])
    namespace = dict(prior.installed.__wrapped__.__globals__, FirstArenaView=local.DirectFirstArenaView,
                     run_packets=local._extended_run_packets(prior), _paper_audit_steps=limit)
    exec(compile(source, __file__ + '<first-eight-inputs>', 'exec'), namespace)
    return contextmanager(namespace['installed'])


def _observer_class(limit, reports):
    from .five_core_live import SerialMethodObserver
    from .adapters import hidden_input, tensor_output
    from .paper1600_bits import equal_tensor_bits
    import torch
    class FirstEightObserver(SerialMethodObserver):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.extra = {'embedding': 0, 'z0': 0, 'source_norm': 0, 'input_ids': 0}
        def _compare(self, name, actual, expected):
            actual = actual.detach().reshape(-1).cpu()
            expected = expected.reshape(-1)
            if not equal_tensor_bits(torch,actual,expected):
                raise ValueError('Native audit differs: '+name+' step='+str(self.step))
            self.extra[name] += 1
        def pre(self, module, args, kwargs):
            super().pre(module, args, kwargs)
            if self.phase == 'decode' and self.step < limit:
                self._compare('input_ids', self.current_input_ids, self.expected_trace['input_token_ids'][self.step])
        def verify(self, kind, layer, value):
            if self.step >= limit or self.expected_trace is None:
                return
            keys = {'a':'a', 'ffn':'ffn', 'residual':'router_residual',
                    'logits':'router_logits', 'weights':'expert_weights', 'ids':'expert_ids'}
            i = layer-1 if kind in ('residual','logits','weights','ids') else layer
            expected=self.expected_trace[keys[kind]][self.step,i].reshape(-1)
            actual=value.detach().reshape(-1).cpu()
            if not equal_tensor_bits(torch,actual,expected):
                raise RuntimeError(f'Native bitwise audit differs: {kind}, step={self.step}, layer={layer}')
            self.smoke_checks[kind] += 1
        def __enter__(self):
            result = super().__enter__()
            def embedding(_module, _args, value):
                if self.phase == 'decode' and self.step < limit:
                    self._compare('embedding', tensor_output(value), self.expected_trace['embedding'][self.step])
            def z0(_module, args, kwargs):
                if self.phase == 'decode' and self.step < limit:
                    self._compare('z0', hidden_input(args, kwargs), self.expected_trace['z0'][self.step])
            def norm(source):
                def check(_module, _args, value):
                    if self.phase == 'decode' and self.step < limit:
                        self._compare('source_norm', tensor_output(value), self.expected_trace['source_norm'][self.step, source])
                return check
            try:
                self.handles.append(self.model.model.embed_tokens.register_forward_hook(embedding))
                self.handles.append(self.modules[0][3].register_forward_pre_hook(z0, with_kwargs=True))
                for source in range(26):
                    self.handles.append(self.modules[source][3].register_forward_hook(norm(source)))
            except BaseException:
                super().__exit__(None, None, None)
                raise
            return result
        def __exit__(self, *args):
            try:
                return super().__exit__(*args)
            finally:
                reports.append({'native_fields': dict(self.smoke_checks), 'additional_fields': dict(self.extra)})
    return FirstEightObserver


def _load_audit(meta, folder, record, reference, arm):
    from .paper1600_diagnostic import declared_audit_coverage
    coverage = declared_audit_coverage(meta)
    folder = Path(folder); files = (folder/'audit.safetensors', folder/'audit_state_hashes.json')
    for path, key in zip(files, ('tensors_sha256', 'state_hashes_sha256')):
        if path.is_symlink() or not path.is_file() or sha_file(path) != meta['audit'][key]:
            raise ValueError('Audit input file is missing or changed')
    from safetensors.torch import load_file
    tensors = load_file(str(files[0]), device='cpu')
    needed = {'a', 'ffn', 'router_residual', 'source_norm', 'embedding', 'z0',
              'expert_ids', 'router_logits', 'expert_weights', 'input_token_ids'}
    if set(tensors) != needed:
        raise ValueError('Native audit tensor fields differ')
    steps = coverage['steps']
    if type(meta.get('decode_steps')) is not int or steps != min(meta['decode_steps'],8):
        raise ValueError('Audit must cover the first eight available real decode steps')
    if any(len(v) != steps for v in tensors.values()):
        raise ValueError('Native audit token extent differs')
    if tensors['input_token_ids'].tolist() != meta['generated_token_ids'][:steps]:
        raise ValueError('Native audit consumed token IDs differ')
    if tensors['expert_ids'].tolist() != record['expert_ids'][:steps].tolist():
        raise ValueError('Native audit Gate IDs differ')
    loaded = dict(record, **tensors)
    # Full native labels remain necessary to verify the remaining real decode.
    loaded['expert_ids'] = record['expert_ids']
    loaded['embeddings'] = tensors['embedding']
    hashes = read_json(files[1]); expected = dict(reference)
    if arm != 'demand':
        rows = hashes.get(arm)
        if not isinstance(rows, list) or len(rows) != steps*26:
            raise ValueError('Missing prediction state hashes')
        for index, row in enumerate(rows):
            key = divmod(index, 26); key = (key[0], key[1]+1)
            state_sha=row.get('state_sha256')
            if ((row.get('step'), row.get('layer')) != key or not isinstance(state_sha, str)
                    or len(state_sha) != 64 or any(c not in '0123456789abcdef' for c in state_sha)
                    or key not in expected):
                raise ValueError('Prediction state hash identity differs')
            expected[key] = dict(expected[key], predicted_state_sha256=row['state_sha256'])
    return loaded, expected, coverage


@contextmanager
def _audit_instrumentation(arm, limit, reports):
    """Patch only scoped Python observation adapters, restore all on exit."""
    from . import paper1600_live, paper1600_fate, paper1600_local, five_core_live, cpu_prefetch_live
    from .cpu_incremental_actor import IncrementalActor
    runner = _runner(arm, limit)
    with ExitStack() as stack:
        stack.enter_context(patch.object(five_core_live, 'SerialMethodObserver', _observer_class(limit, reports)))
        if arm == 'local':
            stack.enter_context(patch.object(IncrementalActor, '__init__', _incremental_init(limit)))
            stack.enter_context(patch.object(paper1600_local, '_adapt_first_layer_scope', lambda: _first_scope(limit)))
            stack.enter_context(patch.object(paper1600_live, 'prepare_local_runner', lambda: runner))
        elif arm == 'fate':
            stack.enter_context(patch.object(paper1600_fate, 'prepare_runner', lambda: runner))
        else:
            stack.enter_context(patch.object(cpu_prefetch_live, 'run', runner))
        yield


def _verify_reports(result, reports, arm, limit):
    if result['decode_steps'] < limit or len(reports) != 1:
        raise ValueError('Diagnostic did not audit the requested native steps')
    expected = {'embedding': limit, 'z0': limit, 'source_norm': limit*26, 'input_ids': limit}
    if reports[0]['additional_fields'] != expected:
        raise ValueError('Native supplemental audit coverage differs')
    expected_prediction = 0 if arm == 'demand' else 26*limit
    if result['audit_checks'] != expected_prediction:
        raise ValueError('Prediction state hash audit coverage differs')
    first = reconstructed = None
    if arm == 'local':
        first = result['queue']['first_layer_inputs']['smoke_checks']
        reconstructed = result['queue']['residual_audit_events']
        detail = (f"request_id={result.get('request_id', '<missing>')} "
                  f"first_actual={first!r} first_expected={3*limit} "
                  f"residual_actual={reconstructed!r} residual_expected={25*limit}")
        if first != 3*limit:
            raise ValueError('First-layer coverage differs: '+detail)
        if reconstructed != 25*limit:
            raise ValueError('Incremental-residual coverage differs: '+detail)
    return {'passed': True, 'native': reports[0], 'prediction_state_hash_checks': expected_prediction,
            'first_layer_input_checks': first, 'incremental_residual_checks': reconstructed,
            'decode_steps_audited': limit, 'full_decode_steps': result['decode_steps'],
            'full_request_executed': True}


def run(job, guard):
    """Run an independently admitted 16-request diagnostic for one arm.

    Scientific reference flows and input review must already be frozen and
    verified.  No formal timing tree is written.  Per-request full execution
    keeps the warm expert cache and the Local LRU64 history causally correct.
    """
    from . import paper1600_system_worker as system, paper1600_live as live
    from .paper1600_diagnostic import readiness_request
    from .paper1600_prefetch_lifecycle import CopyLedger, installed as lifecycle_installed
    if job.get('reference_scope') != 'ablation16' or job.get('cold', False):
        raise ValueError('Independent audit requires the warm frozen 16-request stream')
    arm = job.get('arm')
    if arm not in ('demand', 'local', 'fate'):
        raise ValueError('Unknown diagnostic arm')
    rows, metadata, refroot, _ = system.preflight(job)
    if any(not isinstance(metadata[r['id']].get('audit'), dict) for r in rows):
        raise ValueError('All 16 preselected requests need sealed native audit material')
    original_reference, original_live, original_write = system._reference_for, live.run, system._write_result
    ledger = CopyLedger()
    completed = []
    def audited_reference(row, meta, root, current_arm, torch):
        record, reference, native = original_reference(row, meta, root, current_arm, torch)
        folder = Path(meta.get('_paper_reference_folder', ''))
        if folder.is_symlink() or not folder.is_dir() or not folder.resolve().is_relative_to(root.resolve()):
            raise ValueError('Audited request reference folder is not in the verified scope')
        record, reference, coverage = _load_audit(meta, folder, record, reference, arm)
        record['_paper_coverage'] = coverage
        return record, reference, native
    def audited_live(ctx, layout, plan, cap, move, request_guard, record, meta, *, arm, **kwargs):
        limit = record['_paper_coverage']['steps']
        reports = []
        kwargs['audit'] = True
        if arm == 'demand':
            with _audit_instrumentation(arm, limit, reports), readiness_request(ctx, record['id'], arm) as finish:
                result = original_live(ctx, layout, plan, cap, move, request_guard, record, meta, arm=arm, **kwargs)
                readiness = finish(result)
        else:
            ledger.begin(record['id'])
            with _audit_instrumentation(arm, limit, reports), readiness_request(ctx, record['id'], arm) as finish:
                result = original_live(ctx, layout, plan, cap, move, request_guard, record, meta, arm=arm, **kwargs)
                readiness = finish(result)
            lifecycle = ledger.finish(ctx.expert_slot_engine.snapshot_metadata(),
                                      readiness['physical_prefetch_copies'])
            completed.append(record['id'])
            # The final summary accounts across all requests in the stream.
            # A resumed partial stream has no provenance for its prior copies.
            if len(completed) == len(rows):
                lifecycle['stream_summary'] = ledger.summary()
        result['_paper_diagnostic'] = {'readiness': readiness,
                                       'audit': _verify_reports(result, reports, arm, limit)}
        if arm != 'demand':
            result['_paper_diagnostic']['prefetch_lifecycle'] = lifecycle
        return result
    def write_diagnostic(folder, index, row, result, *, native_events, budget):
        from .paper1600_system_worker import _atomic_bytes
        diag = result.pop('_paper_diagnostic')
        names = original_write(folder, index, row, result, native_events=native_events, budget=budget)
        name = 'requests/%04d/diagnostic.json.gz' % index
        payload = gzip.compress(json.dumps(diag, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
        budget(len(payload)+(1 << 16)); _atomic_bytes(folder/name, payload)
        return names+[name]
    edits = [
        ("ROOT/'system'/scope/job['run_id']", "ROOT/'diagnostics'/scope/job['run_id']", 2),
        ("(ROOT/'system').resolve()", "(ROOT/'diagnostics').resolve()", 1),
    ]
    with lifecycle_installed(ledger), patch.object(system, '_reference_for', audited_reference), patch.object(system, '_write_result', write_diagnostic), \
            patch.object(live, 'run', audited_live):
        runner = _function(system.run, edits)
        result = runner(job, guard)
    result['diagnostic_only'] = True
    return result
