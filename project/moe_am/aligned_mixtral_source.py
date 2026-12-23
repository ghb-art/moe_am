"""Verified source bindings for the public Mixtral Offloading demo and its HQQ pin."""

import ast
from functools import lru_cache
from types import SimpleNamespace

from .common import ROOT, sha_file


COMMIT = 'ce545188b804238f0b23a59fc45e6a8f8b390c40'
HQQ_COMMIT = '37502bea31f2969c6680c0c4a88ca74b3bb234a5'
UPSTREAM = ROOT/'vendor/mixtral_offloading/upstream'
HASHES = {
    'src/expert_cache.py': 'b36aba1627391765ce33a2dd6aecc3ce755b4ccce0f528cdcedd6fadb8ed4141',
    'src/expert_wrapper.py': '78853ab2c086d6db693e420962b52a3acd0b9dbea860ca2871a08bee3457e093',
    'src/utils.py': '7cfc912ceaea89750934f622fb91da2f7bc0473aac0979abe32e1dd564d1eb6e',
    'src/custom_layers.py': 'd2ba9efcd75ff36fa4125863db8b832d6ad26b6dd023ee82b8ffed7f5a725382',
    'src/triton_kernels.py': '1caee8722173dec901214bf56fc15797ae146c1cc458c4ecbc24db9aa128aa87',
    'src/packing.py': '03f6dd07e36482fe1d61e3d8494560070d264f9b90d48ada0b1b4c0e238e2713',
    'LICENSE': 'c7e0815283bc902f83b0eb0422b70baa61bcedb1d1ec8dbde4aec659974bd357',
    'hqq/bitpack.py': 'e47e7d749885e37800f905b127c2410d64f0a2f355985e1b2242387e0321278c',
    'hqq/optimize.py': '097a8fac2da94ee61dd84aec858836a45ade87e38c1d317cfece150c965f1f92',
    'hqq/quantize.py': '56917e05ef5789b1c337b902a7931cd13dc9366025893713edc8f1c0900d5dba',
    'hqq/LICENSE': '2d0157263453efd7eb4c4f996a8ed8051ea72ddce9057c2520a0e45d776dde35',
}


def verify_source(root=UPSTREAM):
    for name, expected in HASHES.items():
        if sha_file(root/name) != expected:
            raise ValueError(f'Mixtral source changed at {name}')


def _select(scope, name, symbols, edits=()):
    path = UPSTREAM/name
    code = path.read_text()
    for old, new, count in edits:
        if code.count(old) != count:
            raise ValueError(f'Unexpected Mixtral source in {name}')
        code = code.replace(old, new)
    tree = ast.parse(code, filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in symbols]
    if {node.name for node in tree.body} != set(symbols):
        raise ValueError(f'Missing definitions in {name}')
    exec(compile(tree, str(path), 'exec'), scope)


@lru_cache(maxsize=1)
def quantization():
    """Load the pinned arithmetic without importing the optional HQQ extension."""
    import torch

    verify_source()
    scope = dict(torch=torch, is_divisible=lambda n, d: n % d == 0)
    _select(scope, 'hqq/bitpack.py', ('BitPack',))
    # Keep the CUDA solver's FP16 math in the CPU tests as well. Real weights
    # have already been transferred to this worker's single target device.
    # Avoid emptying the entire allocator three times per tiny metadata pair.
    no_flush = ('torch.cuda.empty_cache()', 'pass', 2)
    _select(scope, 'hqq/optimize.py', ('optimize_weights_proximal',),
            (('.to(dtype).to(device)', '.to(dtype).to(tensor.device)', 3), no_flush))
    _select(scope, 'hqq/quantize.py', ('Quantizer', 'hqq_base_quant_config'),
            (no_flush,))
    _select(scope, 'src/packing.py', ('PackedTensor', 'pack_2bit_u8_common', 'pack_4bit_u8_common',
                                      'unpack_2bit_u8_common', 'unpack_4bit_u8_common'))
    return SimpleNamespace(quantizer=scope['Quantizer'], config=scope['hqq_base_quant_config'],
                           pack={b:scope[f'pack_{b}bit_u8_common'] for b in (2, 4)},
                           unpack={b:scope[f'unpack_{b}bit_u8_common'] for b in (2, 4)})


def dispatch():
    """Use the author's forward from the routing-weight cast through index_add_."""
    import torch

    verify_source()
    path = UPSTREAM/'src/custom_layers.py'
    tree = ast.parse(path.read_text(), filename=str(path))
    wrapper, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SparseMoeWrapper']
    forward, = [n for n in wrapper.body if isinstance(n, ast.FunctionDef) and n.name == 'forward']
    # The native routers determine selected_experts and routing_weights.
    # Keep input reshape and all operations after the Mixtral-specific gate.
    forward.args = ast.parse('def forward(self, hidden_states, selected_experts, routing_weights): pass').body[0].args
    forward.body = [node for node in forward.body if not 276 <= node.lineno <= 280]
    forward.body[-1].value = forward.body[-1].value.elts[0]  # omit Mixtral's router_logits return
    tree.body = [forward]
    scope = dict(torch=torch)
    exec(compile(tree, str(path), 'exec'), scope)
    return scope['forward']
