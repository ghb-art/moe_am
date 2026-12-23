"""Load a verified subset of Fate without importing its download or CUDA entry points."""

import ast
from collections import Counter
import copy
from hashlib import sha256
from pathlib import Path
from textwrap import dedent, indent
import time
from types import SimpleNamespace


COMMIT = 'f7c0eebc9648b0335c2f18a85acf88a438096480'
UPSTREAM = Path('/opt/moe/data/execution/deepseek_native_baselines_13g_v1/upstream') / ('Fate_open-' + COMMIT)
DEEPSEEK = 'models/DeepSeekMoE/modeling_deepseek.py'
QWEN = 'models/Qwen/modeling_qwen_moe.py'
MEMORY, PROBE = 'utils/memory_cost.py', 'utils/prefetch_k.py'
DS_TIME = 'models/DeepSeekMoE/modeling_deepseek_time.py'
QW_TIME = 'models/Qwen/modeling_qwen_moe_time.py'
FILES = {
    'main.py': '55cfd780062e455551eb80a3c7c51883ff1245caa19860c0a8a33ab5f657e0f6',
    MEMORY: 'aa3f3d8fb7149a292185387462d9370d27df986e71af0e58db4b6c2925b06641',
    DS_TIME: '272765d99040605b94ca7a405664d8a9fb4a5f1fd6b4f0e0e7cd1e48a03ee547',
    QW_TIME: 'f9f2d31f8f58f206f18b190618ad0bd451274e957b7802759b6a921fc7d9550e',
    'expert_ARC_cache.py': '93e00929b2ca6cd6cbfb7dd9baa19b9200950f6a76bf03d711e2e05e0ec29de9',
    'quantizer.py': 'a753197f1383e6d5ea27ba3a1daf7d16c027b22565d581ac7a31165c83bce77c',
    'utils/bit_pack.py': '30eb5dca8daec54f340741e520a7d7c5b9bd8d0dbd1d0e476d9323ada6eff0d7',
    'utils/prefetch_k.py': '95bbfe96bf45fb03f0073a536d47dac6ec06e8c977c807161d89812e937540df',
    DEEPSEEK: 'b261ba9da4c519940098cdcb2c02e057896dc7a2d32c33a3e7450803d3ab3778',
    QWEN: '6b00292812d24f189fcfc4fce9fd808c90924100a3015c7b2800aa44ee8adf55',
}


def source(name):
    path = UPSTREAM / name
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != FILES[name]:
        raise ValueError(f'Fate {COMMIT} source mismatch at {path}')
    return payload.decode()


def definitions(scope, name, names, *, owner=None, text=None):
    """Compile only named definitions into an isolated namespace with explicit dependencies."""
    path = str(UPSTREAM / name)
    body = ast.parse(source(name) if text is None else text, filename=path).body
    if owner is not None:
        cls, = (node for node in body if isinstance(node, ast.ClassDef) and node.name == owner)
        body = cls.body
    selected = [n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError(f'Incomplete Fate definitions for {name} {owner}')
    exec(compile(ast.Module(body=selected, type_ignores=[]), path, 'exec'), scope)


def section(name, anchor, first, last):
    """Read an inclusive, indented block within one hash-checked definition."""
    text = source(name)
    pos = text.index(first, text.index(anchor))
    return dedent(text[text.rindex('\n', 0, pos) + 1:text.index(last, pos) + len(last)])


def function(scope, name, signature, body):
    code = 'def ' + signature + ':\n' + indent(body, '    ')
    definitions(scope, name, [signature.split('(')[0]], text=code)


def offload_slots(family, layers, experts, slots):
    """Run the released offload arm with the target expert count and measured INT4 slots."""
    anchor = 'def memory_cost_' + family + '('
    body = section(MEMORY, anchor, 'cache_num = available_memory // expert_int4',
                   'return (offload_map, quan_map)')
    # Only this branch is applicable at 13/24 GB. Its only literals 60/64 are expert counts.
    body = body.replace({'qwen': '60', 'deepseek': '64'}[family], 'num_experts')
    scope = {}
    function(scope, MEMORY, 'plan(num_hidden_layers, num_experts, available_memory, expert_int4, '
             'offload_map, quan_map)', body)
    offload, bits = scope['plan'](layers, experts, slots, 1, {}, {})
    offset = int(family == 'deepseek')
    indices = range(offset, layers + offset)
    if any(bits[i] != 4 or not 0 <= offload[i] <= experts for i in indices):
        raise ValueError('Invalid Fate offload plan')
    return [experts - offload[i] for i in indices]


def prefetch(name):
    """Extract the body executed when a next, partially offloaded layer exists."""
    body = section(name, '# not prefetch only when', 'hidden_cpu = hidden_states.clone()',
                   'del hidden_cpu')
    if name == DEEPSEEK:
        # DeepseekMoE.load_weights uses membership in int2_experts even when it defaults to None.
        before = 'next_layer.mlp.load_weights(next_prefetch_expert_list)'
        if body.count(before) != 1:
            raise ValueError('Ambiguous DeepSeek decode integration point')
        body = body.replace(before, before[:-1] + ', int2_experts=())')
    scope = dict(Counter=Counter)
    function(scope, name, 'forecast(self, hidden_states, next_layer)',
             body + '\nreturn next_prefetch_expert_list')
    return scope['forecast']


def transfer_probe(scope):
    """Take already packed tensors and retain each duration inside the released loop."""
    body = section(PROBE, 'def transfer_time(', '# warmup', 'return transfer_time_recoord')
    body = body.replace('transfer_time_total += (time.perf_counter() - start)',
                        'elapsed = time.perf_counter() - start\n'
                        '    transfer_time_total += elapsed\n    samples.append(elapsed * 1000)')
    function(scope, PROBE, 'measure_transfer(args, down, up, gate, samples)', body)


def resident_generate(family, cache_factory):
    """Run the one-layer time model's greedy loop with a target-native forward and KV cache."""
    import torch

    name, owner = {'deepseek': (DS_TIME, 'DeepseekForCausalLM'),
                   'qwen': (QW_TIME, 'Qwen2MoeForCausalLM')}[family]
    scope = dict(torch=torch, F=torch.nn.functional, copy=copy, DynamicCache=cache_factory)
    definitions(scope, name, ['generate'], owner=owner)
    return scope['generate']


def warmup_count():
    body = section('main.py', '# warmup', 'for i in range(', 'output_ids = model.generate(input_ids)')
    loop, = ast.parse(body).body
    if not isinstance(loop, ast.For) or ast.unparse(loop.iter) != 'range(3)':
        raise ValueError('Unexpected Fate warmup loop')
    return loop.iter.args[0].value


def route_source(family):
    """Use the target model's native gate triple in the otherwise released MoE forward."""
    if family == 'deepseek':
        text = source(DEEPSEEK)
        before = 'topk_idx, topk_weight = self.gate(hidden_states)'
        after = '_, topk_weight, topk_idx = self.gate(hidden_states)'
    elif family == 'qwen':
        text = source(QWEN)
        start = text.index('router_logits = self.gate(hidden_states)', text.index('class Qwen2MoeSparseMoeBlock'))
        end = text.index('final_hidden_states = torch.zeros(', start)
        before = text[start:end]
        after = '_, routing_weights, selected_experts = self.gate(hidden_states)\n        '
    else:
        raise ValueError(f'Unsupported family {family}')
    if text.count(before) != 1:
        raise ValueError('The native gate integration point is ambiguous')
    return text.replace(before, after)


def load(family):
    import torch
    from transformers.activations import ACT2FN

    scope = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, ACT2FN=ACT2FN, Counter=Counter, time=time)
    exec(compile(source('utils/bit_pack.py'), str(UPSTREAM / 'utils/bit_pack.py'), 'exec'), scope)
    definitions(scope, 'quantizer.py', ['quantize', 'dequantize'])
    definitions(scope, 'expert_ARC_cache.py', ['ARC_Cache'])
    definitions(scope, PROBE, ['load_from_cpu', 'back_to_cpu', 'cpu_to_gpu', 'gpu_to_cpu'])
    transfer_probe(scope)
    text = route_source(family)
    if family == 'deepseek':
        name, expert, moe = DEEPSEEK, 'DeepseekMLP', 'DeepseekMoE'
        definitions(scope, name, ['forward'], owner='MoEGate')
        predict = scope.pop('forward')
    else:
        name, expert, moe = QWEN, 'Qwen2MoeMLP', 'Qwen2MoeSparseMoeBlock'
        definitions(scope, name, ['predict'], owner='Qwen2MoeDecoderLayer')
        predict = scope['predict']
    definitions(scope, name, [expert])
    definitions(scope, name, ['load_weights', 'post_comp', 'forward'], text=text, owner=moe)
    return SimpleNamespace(expert=scope[expert], predict=predict, route=scope['forward'], forecast=prefetch(name),
                           **{key: scope[key] for key in ('ARC_Cache', 'quantize', 'load_weights',
                                                         'post_comp', 'measure_transfer')})
