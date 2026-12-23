"""Raw-value equality for diagnostic tensors, including signed zero and NaN bits."""


def equal_tensor_bits(torch, left, right):
    """Compare dtype, shape and exact bytes without numeric NaN/zero semantics."""
    if left.dtype != right.dtype or tuple(left.shape) != tuple(right.shape):
        return False
    a=left.detach().contiguous().view(torch.uint8)
    b=right.detach().contiguous().view(torch.uint8)
    return bool(torch.equal(a,b))
