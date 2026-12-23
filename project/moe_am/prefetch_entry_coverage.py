"""Optional coverage-only native Gate entries for the current request path.

Use inside the genuine ``prefetch_runtime_capture.installed`` scope, before
constructing NativeGateCapture, and outside its hook lifetime. This preserves
Gate entry checks, FusedNativeGateCapture's original CPU cutoff, and the full
original native-I64 validation. It collects no GPU Gate-entry timestamp.
Legacy GPU-clock diagnostics must retain their original timing Events.
"""
from contextlib import contextmanager
from pathlib import Path
import ast
import inspect
import textwrap

SOURCES = {
    'gamma_async_trial.py':'d20545b526952ad2e7f064d6c986b9df815fb99dd36b6318408b7a17ec27c6b4',
    'prefetch_runtime_capture.py':'b91905cbc1e2abefa16ab302abc1c9c2789792fe779ef82b1948261e5335ad6c',
    'prefetch_fused_observer.py':'7e3c1eb1944465afd8747c2b35007d1367ffe1eb3aa22bdf87e011ee452fa4ee',
}


def require(ok,why):
    if not ok:raise RuntimeError(why)


class _CoverageOnly:
    """One immutable marker, deliberately incapable of GPU time measurement."""
    __slots__ = ()
    timing_collected = False
    def __repr__(self):return 'NATIVE_GATE_ENTRY_COVERED_NO_GPU_TIME'
    def _no_clock(self,*args,**kwargs):
        raise RuntimeError('Native Gate entry is coverage-only; GPU timing was not collected')
    elapsed_time = record = query = synchronize = wait = _no_clock
    @property
    def cuda_event(self):return self._no_clock()


COVERED = _CoverageOnly()


def sources():
    from .common import sha_file
    base=Path(__file__).parent
    for name,wanted in SOURCES.items():
        require(sha_file(base/name)==wanted,'Frozen native Gate entry/reference changed: '+name)
    return {str(base/name):wanted for name,wanted in SOURCES.items()}


def prepare():
    """Source-only preparation; no Tensor, CUDA, Event, thread or queue."""
    from .gamma_async_trial import NativeGateCapture
    from .common import sha_file
    identity=sources();original=NativeGateCapture._pre
    require(Path(original.__code__.co_filename).resolve()==Path(__file__).with_name('gamma_async_trial.py')
        and original.__name__=='_pre','Prepare against the original native entry hook factory')
    source=textwrap.dedent(inspect.getsource(original))
    before='''        event = self.torch.cuda.Event(enable_timing=True); event.record(self.stream)
        self.entries[key] = event'''
    after='''        self.entries[key] = COVERED  # Coverage, never a CUDA timestamp.'''
    require(source.count(before)==1,'Expected the original timing Event creation/record boundary')
    changed=source.replace(before,after,1)
    restored=changed.replace(after,before,1)
    require(ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(source),include_attributes=False),
        'Coverage changed native stream/step/duplicate checks')
    namespace=dict(original.__globals__,COVERED=COVERED)
    exec(compile(changed,__file__+'<coverage-only-native-entry>','exec'),namespace)
    return dict(pre=namespace['_pre'],sources=identity,source_AST_reversion_verified=True,
        helper_source_sha256=sha_file(__file__))


def _prepared(value):
    from .common import sha_file
    require(isinstance(value,dict) and value.get('sources')==sources()
        and value.get('helper_source_sha256')==sha_file(__file__)
        and value.get('source_AST_reversion_verified') is True and callable(value.get('pre'))
        and value['pre'].__code__.co_filename==__file__+'<coverage-only-native-entry>',
        'Use actual coverage prepare() before the request')
    return value


@contextmanager
def installed(*,kind,enabled=True,prepared=None):
    """Fair per-request scope for current smoke/warmup/formal Event paths.

    Enabled scopes require the installed keys-only native-export reader. The
    original reader still validates genuine ordered native I64 values after
    the request. Marker validation occurs there too, without per-Gate probes.
    This scope does not prove GPU drain; the existing request owner does that.
    """
    require(type(enabled) is bool,'Explicit coverage enable flag required')
    if not enabled:
        yield None
        return
    require(kind in ('smoke','warmup','timing'), 'Coverage-only entries are not a GPU timing diagnostic')
    from .gamma_async_trial import NativeGateCapture
    from . import prefetch_runtime_capture as export
    original_pre,reader=NativeGateCapture._pre,NativeGateCapture.validate
    require(Path(original_pre.__code__.co_filename).resolve()==Path(__file__).with_name('gamma_async_trial.py')
        and original_pre.__name__=='_pre','Coverage must wrap original native entries once, not a nested override')
    require(Path(reader.__code__.co_filename).resolve()==Path(export.__file__).resolve()
        and reader.__name__=='validate' and reader.__module__==export.__name__,
        'Enter coverage inside the current native-export keys-only reader; legacy timing readers are forbidden')
    value=_prepared(prepared if prepared is not None else prepare())
    selected=value['pre']
    proof=dict(enabled=True,timing_collected=False,entry_timing_collected=False,
        source_path=str(Path(__file__).resolve()),source_sha256=value['helper_source_sha256'],
        original_native_capture_source_sha256=SOURCES['gamma_async_trial.py'],
        entry_marker_semantics='coverage_only_unmeasured_GPU_time',kind=kind,
        captures=0,actual_entries=0,actual_gate_entries=0,actual_decode_steps=0,original_native_I64_validation_calls=0,
        original_native_I64_validation_passed=False,capture_hooks_removed_before_validation=False,
        original_stream_step_duplicate_and_gate_checks=True,Fused_gate_pre_cutoff_unchanged=True,
        native_gate_post_ordered_I64_capture_unchanged=True,per_gate_counter_probe=False,
        CUDA_timing_Event_creation_and_record_omitted=True,new_tensor_payload_bytes=0,new_streams=0,
        new_data_queues=0,source_AST_reversion_verified=True,keys_only_reader_verified=True,
        GPU_drain_verified_by_this_scope=False,scope_restored=False,coverage_passed=False,drained=False,
        drain_scope='Entry hooks removed and original native I64 validation completed; GPU/input drain owned by original request')
    def validate(capture,expected_ids,steps):
        require(type(steps) is int and 0<steps<=64 and not capture.handles,
            'Validate real Gate coverage only after capture hooks are removed')
        required={(step,layer) for step in range(steps) for layer in range(1,27)}
        require(capture.seen==required and set(capture.entries)==required
            and all(marker is COVERED for marker in capture.entries.values()),
            'Actual26-layer coverage missing or an old timing Event leaked into this request')
        require(proof['captures']==0,'One real native capture is required per request scope')
        result=reader(capture,expected_ids,steps)
        proof.update(captures=1,actual_entries=len(capture.entries),actual_gate_entries=len(capture.entries),actual_decode_steps=steps,
            original_native_I64_validation_calls=1,original_native_I64_validation_passed=True,
            capture_hooks_removed_before_validation=True,coverage_passed=True)
        return result
    NativeGateCapture._pre,NativeGateCapture.validate=selected,validate
    try:
        yield proof
        require(proof['captures']==1 and proof['original_native_I64_validation_passed'],
            'Current request did not reach original actual native I64 validation')
        require(NativeGateCapture._pre is selected and NativeGateCapture.validate is validate,
            'Native entry/reader binding changed while coverage was installed')
        proof['drained']=True
    finally:
        NativeGateCapture._pre,NativeGateCapture.validate=original_pre,reader
        proof['scope_restored']=True
