"""Optional exact-storage fast path for canonical borrowed CPU input rows.

Existing reveal/first validation is unchanged. A no-grad, contiguous CPU BF16
row of shape[2048], without logical negation/conjugation, is already the view
that prediction consumes. Returning that same read-only object avoids another
detach/view wrapper. Every other input takes the original _borrow function.
No import-time Torch load, installation, Tensor allocation, cache or queue.
Actual Torch full50 equivalence and quiet/model timing have not been measured.
"""
from contextlib import contextmanager
from pathlib import Path

REFERENCE_SHA256='193d5d8db939f28191a010c31db8e69b6e0b44cc0c72f17c6b69eda743c6ad78'


def verify_source():
    from .common import sha_file
    if sha_file(Path(__file__).with_name('cpu_borrowed_inputs.py'))!=REFERENCE_SHA256:
        raise RuntimeError('Frozen borrowed-input reference changed')


def _replacement(original,torch):
    tensor_type,bf16=torch.Tensor,torch.bfloat16
    def borrow(self,value,kind):
        # The unchanged callers already run _cpu_vector. These explicit fast
        # path checks additionally make direct/internal calls retain the old
        # behavior outside the one reviewed canonical class of inputs.
        if (isinstance(value,tensor_type) and value.device.type=='cpu' and value.dtype==bf16
                and tuple(value.shape)==(2048,) and not value.requires_grad
                and value.is_contiguous() and not value.is_neg() and not value.is_conj()):
            counter='borrowed_reveal_vectors' if kind=='reveal' else 'borrowed_residual_vectors'
            self.input_stats[counter]+=1
            return value
        return original(self,value,kind)
    return borrow


@contextmanager
def installed(enabled=True,*,torch_module=None):
    """Use between requests and leave only after the actor has fully drained.

    The scope changes just the inherited _borrow symbol, so frozen first/reveal,
    native mathematics, finite commit and CPU ID delivery retain their actual
    call chains. Original counters and exceptional-input fallback are retained.
    Returning the input changes Python object identity, intentionally; values,
    storage and the whole-request read-only/lifetime requirement are unchanged.
    """
    if not enabled:yield None;return
    from .cpu_borrowed_inputs import BorrowedNativeCpuRequest
    verify_source()
    if torch_module is None:import torch as torch_module
    previous=BorrowedNativeCpuRequest._borrow
    replacement=_replacement(previous,torch_module)
    BorrowedNativeCpuRequest._borrow=replacement
    proof=dict(enabled=True,mode='canonical_cpu_borrow_same_object',
        reference_source_sha256=REFERENCE_SHA256,changes_only='_borrow',
        new_tensor_payload_bytes=0,new_gpu_storage_bytes=0,
        new_history_or_queue=False,real_torch_equivalence_measured=False,performance_measured=False)
    try:yield proof
    finally:BorrowedNativeCpuRequest._borrow=previous
