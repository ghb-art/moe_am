"""Export actual native Gate IDs after the request's measured wall boundary."""
from contextlib import contextmanager


def decode_visits(values):
    rows=[]
    for step,layers in enumerate(values):
        if len(layers)!=26:raise ValueError('Native capture must contain26 routed layers')
        for layer,ids in enumerate(layers,1):
            if len(ids)!=6 or len(set(ids))!=6 or any(type(e) is not int or not 0<=e<64 for e in ids):
                raise ValueError('Native capture must contain real uniqueTop6 IDs')
            for expert in sorted(ids):
                rows.append(dict(phase='decode',step=step,layer=layer,expert=expert,
                    state_before_acquire=None,acquire_wall_ns=None,prefetch_origin=None,
                    source='actual_native_gate_after_timing'))
    return rows


@contextmanager
def installed():
    from .gamma_async_trial import NativeGateCapture
    from .five_core_evaluation import _tensor_sha
    previous=NativeGateCapture.validate;captured={}
    def validate(capture,expected_ids,steps):
        required={(step,layer) for step in range(steps) for layer in range(1,27)}
        if capture.seen!=required or set(capture.entries)!=required:
            raise ValueError('Native expert path coverage is incomplete')
        actual=capture.storage[:steps].detach().cpu()
        expected=expected_ids[:steps].detach().reshape(steps,26,6).cpu()
        if actual.dtype!=expected.dtype or not capture.torch.equal(actual,expected):
            raise ValueError('Native expert path differs from recorded generation')
        if 'ids' in captured:raise ValueError('Multiple native captures for one request')
        captured['ids']=actual.tolist()
        return _tensor_sha(actual)
    NativeGateCapture.validate=validate
    try:yield captured
    finally:NativeGateCapture.validate=previous
