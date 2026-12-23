"""Pinned DALI source loader. Network access is limited to the explicit prepare CLI."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from hashlib import sha256
import os
from pathlib import Path
import time
from types import SimpleNamespace


COMMIT = '67a0c9163339e7c994c455c9907b29a4bd3b0714'
VENDOR = Path('/opt/moe/data/execution/aligned_five_v1/vendor/dali')
BASE = 'ktransformers/dali/'
HASHES = {
    'LICENSE': 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
    'README.md': '0919717ef111bcd49ef56b82951c679060bd2b62858b62107cb21cf214481402',
    BASE+'runtime.py': 'c83d9508b21aabea4b4513b56887242ff9cf546db83435536b23afcaf7ac00e0',
    BASE+'expert_pool.py': '166a5cc801681ec1356446e8d03366837a6af32d7322846933b92a01cf766cfd',
    BASE+'expert_cpugpu.py': '7527bca779d6e025468e91716b1450bbbebd012fca737448bfbde826c2dac87b',
    BASE+'util/prefetch_tool.py': 'b6825b5809c510f54d3cddbc9fbb68189141b4dfccfd39505f69a6c14a9f9696',
    BASE+'util/cache_tool.py': '6397bdf783de1132472baf7d28a141aaf6b355208f6cb5ae9e3f6c0eea905549',
    BASE+'util/find_exe_plan.py': '8ec3b9c4fb76c69c92acd8a87d8cc8e3dd6cdb8908773f705b26eee60840756d',
    'ktransformers/warm_up.py': '500b692c996853be92fadf74315a71dd57921b5c50e8abe454dbd7e8f07a7de0',
    'greedy_cuda/greedy.cpp': 'ec899701f61c34d1474a74afb1ebaf59217461f127efe30e8e084822f7a6ddbb',
}


def sources(root=VENDOR, *, prepare=False):
    files = {}
    for name, expected in HASHES.items():
        path = root/name
        if prepare and not path.exists():
            from urllib.request import urlopen
            with urlopen(f'https://raw.githubusercontent.com/weihai-98/DALI/{COMMIT}/{name}', timeout=20) as r:
                data = r.read(128 * 1024)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f'DALI download hash mismatch: {name}')
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'DALI source hash mismatch: {path}')
        files[name] = data.decode('utf-8')
    return files


def _select(scope, root, files, name, names, *, methods=(), edits=()):
    # Keep the two KTransformers generations in separate namespaces. The v4
    # checkpoint loader still imports its own legacy modules by short names.
    source = files[name]
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f'Unexpected DALI source at {name}: {before}')
        source = source.replace(before, after)
    tree = ast.parse(source, filename=str(root/name))
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 and node.name in names]
    if {node.name for node in tree.body} != set(names):
        raise ValueError(f'Missing DALI definitions in {name}')
    if methods:
        cls, = tree.body
        cls.bases = []
        cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in methods]
        if {node.name for node in cls.body} != set(methods):
            raise ValueError(f'Missing DALI method in {name}')
    exec(compile(tree, str(root/name), 'exec'), scope)


def bindings(torch, root=VENDOR, *, native=None):
    """Build a private namespace per model, without monkey-patching global imports."""
    import numpy as np

    files = sources(root)
    scope = dict(__name__=__name__, os=os, time=time, torch=torch, np=np,
                 F=torch.nn.functional, dataclass=dataclass, field=field,
                 greedy_cuda=None,  # Official NumPy scheduler, not ZIP's CUDA function.
                 GPTQ_MARLIN_MIN_THREAD_N=64, GPTQ_MARLIN_MAX_PARALLEL=16,
                 MarlinWorkspace=lambda *_: None)  # MLP uses each v4 projection's own scratch.
    runtime_names = ('DALIConfig', 'ExpertGPUSlot', 'DALIRuntime')
    if native is not None:
        import ctypes
        runtime_names += ('align256', 'ExpertByteLayout')
        scope.update(ctypes=ctypes, _LIBCUDART=ctypes.CDLL('libcudart.so.13'),
                     KTransformersOps=native.ops, greedy_cuda=native.greedy,
                     GPTQ_MARLIN_MIN_THREAD_K=native.marlin.GPTQ_MARLIN_MIN_THREAD_K,
                     MarlinWorkspace=native.marlin.MarlinWorkspace,
                     marlin_quantize=native.marlin.marlin_quantize)
    _select(scope, root, files, BASE+'runtime.py', runtime_names)
    rt = scope['DALIRuntime']()
    scope['get_runtime'] = lambda: rt
    for filename, cls in (('cache_tool', 'CacheTool'), ('prefetch_tool', 'PrefetchTool'),
                          ('find_exe_plan', 'FindExePlan')):
        # Telemetry keeps full-width residual + history forecasts for the local
        # comparison. Upstream's k_pf, thresholds and actual transfers stay intact.
        edits = (('min(max(2, k_pf), N) if rt.config.track_stats else 0',
                  'min(max(2, k_pf, self.num_experts_per_tok), N) if rt.config.track_stats else 0'),)
        _select(scope, root, files, BASE+f'util/{filename}.py', (cls,),
                edits=edits if cls == 'PrefetchTool' else ())
    scope.update(cache_manager=scope['CacheTool'](), prefetcher=scope['PrefetchTool'](),
                 plan_solver=scope['FindExePlan']())

    slot_safety = (
        ('src_slot.compute_done_event.record(cstream)',
         'src_slot.compute_done_event.record(cstream)\n        self.layer_compute_done_event.record(cstream)'),
        # An in-flight upload for an evicted slot must finish before D2D overwrites it.
        ('cstream.wait_event(src_slot.copy_done_event)',
         'if self.slot_pending_update[slot_idx]:\n            cstream.wait_event(self.slot_ready_events[slot_idx])\n'
         '        cstream.wait_event(src_slot.copy_done_event)'),
    )
    if native is not None:
        _select(scope, root, files, BASE+'expert_pool.py', ('_get_libcudart', 'LayerExpertPool'),
                edits=slot_safety)
        _select(scope, root, files, BASE+'expert_cpugpu.py', ('KExpertsCPUGPU',),
                methods=('forward', '_run_expert_mlp'))
        _select(scope, root, files, 'ktransformers/warm_up.py', ('warm_up', '_piecewise_linear_table'))
    else:
        # Keep the upstream async stream/event ownership and slot replacement.
        # Adapt only host DMA to v4's separately pinned gate, up and down matrices.
        _select(scope, root, files, BASE+'expert_pool.py', ('LayerExpertPool',),
                methods=('allocate_and_init_cache', 'free_cache', 'copy_expert_to_slot_async',
                         'copy_experts_batch_async', 'replace_cache_slot_from_gpu',
                         'replace_cache_slot_from_host_async', 'get_cache_tensors'), edits=(
                    ('self.gpu_cache_packed[slot_idx].copy_(self.host_packed[eid_int], non_blocking=True)',
                     'self.h2d(self.gpu_cache_packed[slot_idx], eid_int)'),
                    ('slot.packed_buf.copy_(self.host_packed[expert_id], non_blocking=True)',
                     'self.h2d(slot.packed_buf, expert_id)'),
                    ('slot.packed_buf.copy_(host_p[eid], non_blocking=True)', 'self.h2d(slot.packed_buf, eid)'),
                    ('self.gpu_cache_packed[slot_idx].copy_(self.host_packed[new_expert_id], non_blocking=True)',
                     'self.h2d(self.gpu_cache_packed[slot_idx], new_expert_id)'),
                    *slot_safety,
                ))
        _select(scope, root, files, BASE+'expert_cpugpu.py', ('KExpertsCPUGPU',), methods=('forward',))
        _select(scope, root, files, 'ktransformers/warm_up.py', ('warm_up', '_piecewise_linear_table'),
                edits=(('slot.packed_buf.copy_(pool.host_packed[eid], non_blocking=True)',
                        'pool.h2d(slot.packed_buf, eid)'),
                       ('    import KTransformersOps', '    KTransformersOps = None')))
    scope['_find_first_moe_expert_op'] = lambda op: op
    return SimpleNamespace(rt=rt, cache=scope['cache_manager'], prefetch=scope['prefetcher'],
                           solver=scope['plan_solver'], pool=scope['LayerExpertPool'],
                           expert=scope['KExpertsCPUGPU'], warm_up=scope['warm_up'])


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'check'))
    payload = sources(prepare=parser.parse_args().action == 'prepare')
    print(f'Verified {len(payload)} DALI files at {COMMIT}')
