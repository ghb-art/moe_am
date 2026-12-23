"""Launch the pinned original INT2 / INT4 Triton kernels on the single worker GPU."""

import torch

from vendor.mixtral_offloading.upstream.src.triton_kernels import (
    triton_matmul2_transpose,
    triton_matmul4_transpose,
)


def matmul(x, packed, scale, zero, bits):
    k = x.shape[-1]
    n = packed.shape[0] * (8 // bits)
    if (bits not in (2, 4) or n % 32 or k % 32 or packed.shape[1] != k
            or scale.shape != zero.shape or scale.shape[1] != k or scale.shape[0] <= 1
            or packed.dtype != torch.uint8 or any(t.dtype != torch.float16 for t in (x, scale, zero))
            or not all(t.is_contiguous() and t.device == x.device for t in (x, packed, scale, zero))):
        raise ValueError('Expected contiguous axis-0 HQQ projections with full 32-column tiles')
    group_size, remainder = divmod(n, scale.shape[0])
    if remainder or group_size != (16 if bits == 2 else 64):
        raise ValueError('Unexpected HQQ axis-0 metadata size')
    kernel = triton_matmul2_transpose if bits == 2 else triton_matmul4_transpose
    return kernel(group_size, x, packed, scale, zero)
