"""Axis-0 mixed quantization for the Mixtral Offloading demo.

Adapted from HQQ 37502bea by Dr. Hicham Badri, Mobius Labs GmbH, 2023.
Apache-2.0, see vendor/mixtral_offloading/upstream/hqq/LICENSE.
Changes include explicit devices, a CPU reference, combined packing and a
single flat allocation for all three projections. Packing and layout follow
dvmazur/mixtral-offloading ce545188, copyright (c) 2023 Artyom Eliseev,
Denis Mazur, MIT, see vendor/mixtral_offloading/upstream/LICENSE.
"""

from dataclasses import dataclass
from math import prod

import torch
from torch import nn
from torch.nn import functional as F

from .aligned_mixtral_source import HQQ_COMMIT as HQQ_COMMIT, quantization


@dataclass(frozen=True)
class Quantization:
    bits: int
    group_size: int
    scale_group_size: int


ATTENTION = Quantization(4, 64, 256)
EXPERT = Quantization(2, 16, 128)


def pack_rows(codes, bits):
    if bits not in (2, 4) or codes.dtype != torch.uint8 or codes.shape[0] % (8 // bits):
        raise ValueError('Expected whole bytes of 2- or 4-bit rows')
    return quantization().pack[bits](codes).as_subclass(torch.Tensor)


def unpack_rows(packed, bits):
    return quantization().unpack[bits](packed)


def layout(shape, config):
    """Return tensor fields in the author's sorted nested_flatten order."""
    n, k = shape
    metadata = n * k // config.group_size
    if (config not in (ATTENTION, EXPERT) or n % 32 or k % 32 or n % config.group_size
            or n <= config.group_size or metadata % config.scale_group_size):
        raise ValueError(f'Unsupported mixed HQQ shape {shape} for {config}')
    count = metadata // config.scale_group_size
    return (
        ('W_q', torch.uint8, (n // (8 // config.bits), k)),
        ('meta_scale_scale', torch.float16, (1, count)),
        ('meta_scale_zero', torch.float16, (1, count)),
        ('meta_zero_scale', torch.float16, ()),
        ('meta_zero_zero', torch.float16, ()),
        ('scale_q', torch.uint8, (config.scale_group_size, count)),
        ('zero_q', torch.uint8, (1, metadata)),
    )


def packed_bytes(shape, config):
    return sum(prod(size) * dtype.itemsize for _, dtype, size in layout(shape, config))


class PackedLinear(nn.Module):
    """Quantized projection backed by a byte slice. Construct on its final device."""

    def __init__(self, shape, config, storage):
        super().__init__()
        self.out_features, self.in_features = shape
        self.config = config
        offset = 0
        for name, dtype, size in layout(shape, config):
            length = prod(size) * dtype.itemsize
            view = storage.narrow(0, offset, length).view(dtype).view(size)
            self.register_buffer(name, view, persistent=False)
            offset += length
        if offset != storage.nbytes:
            raise ValueError('Incorrect HQQ byte slice')

    @classmethod
    def attention(cls, layer):
        if not isinstance(layer, nn.Linear) or layer.bias is not None:
            raise ValueError('Expected a bias-free attention projection')
        weight = layer.weight
        storage = weight.new_empty(packed_bytes(weight.shape, ATTENTION), dtype=torch.uint8)
        result = cls(weight.shape, ATTENTION, storage)
        result.quantize(weight)
        return result

    @torch.inference_mode()
    def quantize(self, weight):
        if weight.shape != (self.out_features, self.in_features):
            raise ValueError('Source projection shape changed')
        cfg = self.config
        api = quantization()
        params = api.config(nbits=cfg.bits, group_size=cfg.group_size, quant_scale=True, quant_zero=True)
        params['scale_quant_params']['group_size'] = cfg.scale_group_size
        quantizer = api.quantizer
        grouped, meta = quantizer.quantize(weight.to(self.W_q.device), **params['weight_quant_params'])
        # The demo consumes saved HQQ weights. Re-establish the logical row
        # order before packing consecutive output rows for the Triton kernel.
        codes = quantizer.unpack[meta['packing']](grouped).reshape(weight.shape)
        self.W_q.copy_(pack_rows(codes, cfg.bits))
        for name in ('scale', 'zero'):
            q, sub = quantizer.quantize(meta[name], **params[name + '_quant_params'])
            getattr(self, name + '_q').copy_(q)
            getattr(self, 'meta_' + name + '_scale').copy_(sub['scale'])
            getattr(self, 'meta_' + name + '_zero').copy_(sub['zero'])
        if not torch.stack([torch.isfinite(t).all() for t in self.metadata()]).all().item():
            raise ValueError('Nonfinite HQQ scale or zero after FP16 storage')

    def metadata(self):
        scale = (self.scale_q.half() - self.meta_scale_zero) * self.meta_scale_scale
        zero = (self.zero_q.half() - self.meta_zero_zero) * self.meta_zero_scale
        return scale.view(-1, self.in_features), zero.view(-1, self.in_features)

    def dequantize(self):
        scale, zero = self.metadata()
        q = unpack_rows(self.W_q, self.config.bits).half().view(self.config.group_size, -1)
        return ((q - zero.flatten()) * scale.flatten()).view(self.out_features, self.in_features)

    def forward(self, x):
        # Only the CPU reference materializes the full weight.
        if x.device.type == 'cpu':
            return F.linear(x.half(), self.dequantize()).to(x.dtype)
        from .aligned_mixtral_kernel import matmul
        scale, zero = self.metadata()
        return matmul(x.half().contiguous(), self.W_q, scale, zero, self.config.bits).to(x.dtype)


class PackedExpert(nn.Module):
    def __init__(self, hidden, intermediate, device):
        super().__init__()
        up = (intermediate, hidden)
        down = (hidden, intermediate)
        size = packed_bytes(up, EXPERT)
        if size != packed_bytes(down, EXPERT):
            raise ValueError('Inconsistent projection size')
        weights = torch.empty(3 * size, dtype=torch.uint8, device=device)
        self.storage = weights.untyped_storage()
        self.w1 = PackedLinear(up, EXPERT, weights[:size])
        self.w2 = PackedLinear(down, EXPERT, weights[size:2 * size])
        self.w3 = PackedLinear(up, EXPERT, weights[2 * size:])

    def quantize(self, gate_up, down):
        gate, up = gate_up.chunk(2, dim=0)
        self.w1.quantize(gate)
        self.w2.quantize(down)
        self.w3.quantize(up)

    def forward(self, hidden):
        x = hidden.half()
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
