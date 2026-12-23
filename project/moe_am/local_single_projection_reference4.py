"""Generate 4-thread CPU projection bit references from frozen native traces.

The reference is newly replayed, not a previously captured live projection.
Requires the existing guarded CPU pipeline and fixed-image contract receipt.
"""
from __future__ import annotations
import hashlib
import os
from pathlib import Path

from .common import atomic_json, check_lease, read_json, sha_file
from .five_core_prepare import REVISION, TIMING_IDS
from .history_evaluation import _normalized_projected
from .local_single_benchmark import _commit, _receipt, _stage_receipt
from .local_single_cpu_core import CpuGateBank
from .local_single_pipeline import budget, validate_config, verify
from .local_single_thread_audit import inspect_threads, inspect_new_thread

STAGE = 'projection_reference4'
PRIOR = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json')
LAYERS = tuple(range(2, 27))
IDS = tuple(TIMING_IDS[:2])


class _Capture:
    def __init__(self, gate):
        self.gate, self.raw = gate, None
    def project(self, layer, values):
        self.raw = self.gate.project(layer, values)
        return self.raw


def project_reference(gate, layer, rows, experts):
    """Run exactly the original normalizer and retain its raw FP32 input."""
    import torch
    values = torch.stack([v.reshape(-1) for v in rows])
    proxy = _Capture(gate)
    normalized, valid, zero = _normalized_projected(proxy, layer, values, experts)
    if proxy.raw is None or proxy.raw.dtype != torch.float32 or proxy.raw.device.type != 'cpu':
        raise ValueError('Expected raw CPU FP32 projection')
    return (proxy.raw.detach().contiguous().clone(), torch.from_numpy(normalized.copy()),
            torch.from_numpy(valid.copy()), torch.from_numpy(zero.copy()))


def make_reference(gate, a, ffn, *, layers=LAYERS, steps=8, experts=64, lease_path=None):
    """Dict of tensors indexed [step, target-layer-offset, geometry-row, expert]."""
    import torch
    if a.ndim != 3 or ffn.ndim != 3 or a.shape[0] < steps or ffn.shape[0] < steps:
        raise ValueError('Trace too short or wrong rank')
    if not layers or min(layers) < 2 or max(layers)-1 >= a.shape[1] or max(layers)-2 >= ffn.shape[1]:
        raise ValueError('Missing source layer')
    if a.shape[-1] != ffn.shape[-1] or a.dtype != torch.bfloat16 or ffn.dtype != torch.bfloat16:
        raise ValueError('Expected matching native BF16 vectors')
    result = {}
    for name, count, rows in (('two', steps, 2), ('five', steps-1, 5)):
        result[name+'_raw'] = torch.empty((count, len(layers), rows, experts), dtype=torch.float32)
        result[name+'_normalized'] = torch.empty_like(result[name+'_raw'])
        result[name+'_valid'] = torch.empty((count, len(layers), rows), dtype=torch.bool)
        result[name+'_zero'] = torch.empty_like(result[name+'_valid'])
    for step in range(steps):
        if lease_path: check_lease(lease_path)
        for pos, layer in enumerate(layers):
            attention, m = a[step, layer-1], ffn[step, layer-2]
            geometries = [('two', step, [attention, m])]
            if step >= 1:
                dummy = torch.zeros_like(attention)
                geometries.append(('five', step-1, [dummy, dummy, attention, m, dummy]))
            for name, i, rows in geometries:
                for suffix, value in zip(('raw', 'normalized', 'valid', 'zero'),
                                         project_reference(gate, layer, rows, experts)):
                    result[name+'_'+suffix][i, pos].copy_(value)
    return result


def checked_model(model, manifest):
    root = Path(model).resolve(); proof = manifest['model_proof']; receipt = root/'.moe_am_verified.json'
    if (str(root) != str(Path(manifest['model_path']).resolve()) or
        manifest['model_revision'] != REVISION or sha_file(receipt) != proof['receipt_sha256']):
        raise ValueError('Model identity differs from frozen manifest')
    verified = read_json(receipt)
    if verified.get('revision') != REVISION or verified.get('repo') != 'deepseek-ai/DeepSeek-V2-Lite':
        raise ValueError('Model receipt differs')
    for name in ('config.json', 'model.safetensors.index.json'):
        if sha_file(root/name) != verified['files'][name]['sha256']:
            raise ValueError('Model metadata changed: '+name)
    index = read_json(root/'model.safetensors.index.json')['weight_map']
    names = {index[f'model.layers.{layer}.{tail}'] for layer in LAYERS
             for tail in ('post_attention_layernorm.weight', 'mlp.gate.weight')}
    shards = {}
    for name in sorted(names):
        if Path(name).name != name: raise ValueError('Unsafe shard path')
        path = root/name; stat = path.stat(); rec = verified['files'][name]
        if path.is_symlink() or (stat.st_size, stat.st_mtime_ns) != (rec['size'], rec['mtime_ns']):
            raise ValueError('Checkpoint shard identity differs: '+name)
        shards[name] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'verified_sha256': rec['sha256']}
    return {'verified_receipt_sha256': sha_file(receipt), 'weight_shards': shards,
            'config_sha256': sha_file(root/'config.json'),
            'index_sha256': sha_file(root/'model.safetensors.index.json')}


def run(job):
    # The CPU guard defaults to 2: request 4 numerical-library threads before
    # importing numerical packages; the guard's CPU cgroup remains unchanged.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '4'
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    root = Path(job['output_dir']); config = read_json(job['run_config_path'])
    if (job.get('stage') != STAGE or job.get('gpu') is not False or job.get('model_revision') != REVISION
        or config.get('identity') != job.get('identity') or torch.__version__ != '2.11.0+cu130'):
        raise ValueError('Expected fixed-image guarded CPU reference stage')
    verify(config, root); _, execution, _, _ = validate_config(config['config'])
    check_lease(job['lease_path']); budget(16 << 20, execution=execution)
    torch.set_num_threads(4)
    before = inspect_threads(4); fresh = inspect_new_thread(4)
    manifest = read_json(PRIOR)
    if sha_file(PRIOR) != config['inputs'].get(str(PRIOR)) or manifest.get('passed') is not True:
        raise ValueError('Frozen manifest missing or not bound')
    proof = checked_model(job['model_path'], manifest)
    gate = CpuGateBank.from_checkpoint(job['model_path'], layers=LAYERS)
    proof['loaded_gate_tensors'] = {
        str(layer): {'gamma_bf16_sha256': hashlib.sha256(gamma.view(torch.int16).numpy().tobytes()).hexdigest(),
                     'weight_fp32_sha256': hashlib.sha256(weight.numpy().tobytes()).hexdigest()}
        for layer, (gamma, weight) in gate.layers.items()}
    items = {str(item['id']): item for item in manifest['traces']}
    if len(items) != 50 or any(rid not in items for rid in IDS): raise ValueError('Trace manifest differs')
    base = root/STAGE; outputs = []; mapping = {}
    for rid in IDS:
        check_lease(job['lease_path']); item = items[rid]; trace = Path(item['trace_path'])
        if trace.is_symlink() or sha_file(trace) != item['trace_sha256']:
            raise ValueError('Trace SHA differs: '+rid)
        folder = base/'requests'/hashlib.sha256(rid.encode()).hexdigest()[:24]
        identity = hashlib.sha256((job['identity']+':'+STAGE+':'+rid).encode()).hexdigest()
        done = _receipt(folder/'complete.json', identity)
        if done is None:
            with safe_open(str(trace), framework='pt', device='cpu') as source:
                a, ffn = source.get_tensor('a'), source.get_tensor('ffn')
            tensors = make_reference(gate, a, ffn, lease_path=job['lease_path'])
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder/'reference.tmp.safetensors'
            save_file(tensors, str(tmp)); tmp.replace(folder/'reference.safetensors')
            atomic_json(folder/'metadata.json', {'request_id':rid, 'trace_path':str(trace),
                'trace_sha256':item['trace_sha256'], 'steps':8, 'layers':list(LAYERS),
                'five_step_offset':1, 'source':'4-thread replay of frozen trace, not prior saved projection'})
            done = _commit(folder, identity, {'request_id':rid}, ['reference.safetensors','metadata.json'])
        if done['request_id'] != rid: raise ValueError('Committed request identity differs')
        artifact = folder/'reference.safetensors'; meta = folder/'metadata.json'
        mapping[rid] = {'artifact':str(artifact), 'artifact_sha256':sha_file(artifact),
                        'metadata':str(meta), 'metadata_sha256':sha_file(meta),
                        'trace_path':str(trace), 'trace_sha256':item['trace_sha256']}
        outputs.extend([folder/'complete.json', artifact, meta])
    after = inspect_threads(4); after_fresh = inspect_new_thread(4)
    summary = {'passed':True, 'identity':job['identity'], 'source_manifest':str(PRIOR),
        'source_manifest_sha256':sha_file(PRIOR), 'model_revision':REVISION, 'model_proof':proof,
        'requests':mapping, 'events':400, 'two_row_events':400, 'five_row_events':350,
        'index':'two[step,layer-2,row,expert]; five[step-1,layer-2,row,expert]',
        'threads_before':before, 'fresh_thread_before':fresh, 'threads_after':after,
        'fresh_thread_after':after_fresh, 'note':'New original 4-thread trace replay; not live-captured projections.'}
    atomic_json(base/'manifest.json', summary); outputs.append(base/'manifest.json')
    return _stage_receipt(job, outputs, requests=2, events=400)


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--job', required=True); args=p.parse_args()
    run(read_json(args.job))
