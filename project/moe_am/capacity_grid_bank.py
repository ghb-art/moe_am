"""Extend the frozen 1,000-row bank by 24 ranked real build coordinates.

Only the extra rows are persisted. The original rank order defines prefixes;
canonical request/step order still resolves ties during prediction.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import hashlib
import os

from .common import atomic_json, check_lease, digest, read_json, sha_file
from .coarse1000_layer1_eval import REVISION

FIELDS = ('keys_a', 'keys_m', 'values_a', 'values_m', 'flags')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(row):
    return row['request_id'], row['decode_step']


def file_hash(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f'Missing or unsafe file {path}')
    return sha_file(path)


def _write_npz(path, arrays, budget):
    import numpy as np
    budget(sum(v.nbytes for v in arrays.values()) + 32768)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.partial')
    try:
        with partial.open('wb') as out:
            np.savez(out, **arrays)
            out.flush()
            os.fsync(out.fileno())
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _selection(directory, chain):
    from .coarse_frequency_eval import validate_selection
    doc = read_json(directory/'selection.json')
    require(doc.get('passed') is True and doc.get('base_count') == 1000 and doc.get('total_count') == 1024
            and doc.get('parent_selection_sha256') == chain['selection_sha256']
            and doc.get('build_manifest_sha256') == chain['sampled']['build_manifest_sha256']
            and doc.get('identity') == digest({k:v for k,v in doc.items() if k!='identity'}),
            'Extension selection does not bind the original train-only 1000-row bank')
    extra = sorted(doc['additions'], key=lambda r: r['selection_rank'])
    require([r['selection_rank'] for r in extra] == list(range(1000, 1024)),
            'Extended selection must contain exactly the next 24 ranks')
    old_doc = read_json(chain['selection_path'])
    require(not ({key(r) for r in old_doc['representatives']} & {key(r) for r in extra}),
            'Extension overlaps original representatives')
    data = dict(representatives=extra, selected_count=24, passed=True, model_revision=REVISION,
                source_manifest_sha256=chain['sampled']['build_manifest_sha256'])
    coords = validate_selection(data, chain['build'], source_sha=data['source_manifest_sha256'])
    require(file_hash(directory/'layer1_keys.npz') == doc['layer1_keys_sha256'],
            'Layer-one key supplement differs from selection')
    return extra, coords


def _keys(directory, extra):
    import numpy as np
    from .fine_sim_lru_state import _flags_valid, _key_valid
    with np.load(directory/'layer1_keys.npz', allow_pickle=False) as data:
        steps = data['decode_steps']
        require(steps.dtype == np.int64 and steps.shape == (24,)
                and list(zip(data['request_ids'].tolist(), steps.tolist())) == [key(r) for r in extra],
                'Saved layer-one key rows differ from selected ranks')
        a, e, flags = (data[k] for k in ('keys_a1', 'keys_e1', 'flags_1'))
    require(all(x.shape == (24, 64) and x.dtype == np.float32 and _key_valid(x).all() for x in (a,e))
            and flags.dtype == np.uint8 and flags.shape == (24,) and _flags_valid(flags).all(),
            'Invalid selected layer-one keys or status')
    return a, e, flags


def _validate_plan(plan, directory):
    require(plan['selection_sha256'] == file_hash(directory/'selection.json') and
            plan['layer1_keys_sha256'] == file_hash(directory/'layer1_keys.npz'),
            'Build selection or layer-one keys changed')
    return plan


def init_sources(root, *, guard, budget):
    """CPU inventory: split verified saved dense m0 values from missing values."""
    import torch
    from coarse1000_sampled_v1 import downstream
    from .coarse1000_layer1_worker import _source_coordinates
    from .paper1600_sealed_bank import sealed_identities
    directory = Path(root)/'extension'
    chain = sealed_identities(guard=guard)
    extra, coords = _selection(directory, chain)
    _keys(directory, extra)
    rows = {r['id']: r for r in chain['build']['traces']}
    receipts = {r['request_id']: r for r in chain['values_result']['receipts']}
    info = dict(model_revision=REVISION, selection_sha256=chain['selection_sha256'],
                baseline_sha256=chain['sampled']['baseline_sha256'])
    by_request = defaultdict(list)
    for rid, step in map(key, coords):
        by_request[rid].append(step)
    requests = []
    for rid, wanted in by_request.items():
        guard()
        row = rows[rid]
        steps, tokens = _source_coordinates(row, guard)
        require(steps.dtype == torch.int64 and steps.tolist() == list(range(row['n_decode']))
                and tokens.dtype == torch.int64 and tokens.shape == steps.shape, 'Invalid source positions')
        existing = receipts.get(rid)
        saved, source = [], None
        if existing is not None:
            require(row['trace_sha256'] == existing['source_trace_sha256'], 'Old m0 source differs')
            path, receipt_path = downstream._paths(downstream.DATA, rid)
            require(file_hash(receipt_path) == existing['receipt_sha256'], 'Old m0 receipt differs')
            ident = downstream.value_binding(info, row, chain['values_config']['identity'])
            tensor, receipt = downstream.read_value(row, ident, guard=guard)
            ids = tensor['decode_steps']
            require(ids.tolist() == existing['decode_steps'] and torch.equal(tokens[ids],tensor['input_token_ids'])
                    and tuple(tensor['dense_m0'].shape) == (len(ids),2048), 'Old m0 source coordinates differ')
            saved = sorted(set(wanted).intersection(ids.tolist()))
            if saved:
                source = dict(path=str(path), sha256=receipt['sha256'])
        requests.append(dict(request_id=rid, trace_sha256=row['trace_sha256'], wanted=wanted,
                             saved=saved, source=source, missing=sorted(set(wanted)-set(saved)),
                             token_ids=tokens[wanted].tolist()))
    plan = dict(passed=True, selection_sha256=file_hash(directory/'selection.json'),
                original_sha256=chain['selection_sha256'], layer1_keys_sha256=file_hash(directory/'layer1_keys.npz'),
                model_revision=REVISION, requests=requests, missing_requests=sum(bool(r['missing']) for r in requests),
                missing_positions=sum(len(r['missing']) for r in requests))
    guard(); budget(64 << 10)
    atomic_json(directory/'missing.json', plan)
    return plan


def _stem(request_id):
    return hashlib.sha256(request_id.encode()).hexdigest()[:24]


def _checked_recovery(directory, item, plan_sha):
    import numpy as np
    from .fine_sim_lru_state import _raw_finite
    path = directory/'native'/(_stem(item['request_id'])+'.npz')
    side = path.with_suffix('.json')
    record = read_json(side)
    require(record == dict(request_id=item['request_id'], missing_sha256=plan_sha,
                           trace_sha256=item['trace_sha256'], payload_sha256=file_hash(path)),
            'Recovered dense m0 provenance differs')
    with np.load(path, allow_pickle=False) as f:
        steps, ids, values = f['decode_steps'], f['input_token_ids'], f['dense_m0']
    wanted = item['missing']
    tokens = dict(zip(item['wanted'], item['token_ids']))
    require(steps.dtype == ids.dtype == np.int64 and steps.tolist() == wanted and
            ids.tolist() == [tokens[u] for u in wanted] and values.shape == (len(wanted),2048)
            and values.dtype == np.uint16 and _raw_finite(values).all(), 'Invalid recovered m0')
    return values, file_hash(side)


def recover_values(root, *, lease, guard, budget):
    """Admitted GPU worker, replaying only missing requests through layer1 attention."""
    import torch
    from . import coarse_1000_layer1 as study, coarse1000_layer1_worker as old
    from .coarse1000_layer1_supplement import replay_request
    from .history_capture_v2 import decoder_spec, load_native, runtime_precision, validate_architecture
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .wildchat_collect import _memory_guard
    require(bool(lease), 'Native replay requires a live GPU guard')
    guard(); check_lease(lease)
    directory = Path(root)/'extension'
    plan = _validate_plan(read_json(directory/'missing.json'), directory)
    plan_sha = file_hash(directory/'missing.json')
    build, _ = old.manifests()
    rows = {r['id']: r for r in build['traces']}
    pending = []
    receipts = {}
    for item in plan['requests']:
        if item['missing']:
            rid = item['request_id']
            if (directory/'native'/(_stem(rid)+'.json')).exists():
                _, receipts[rid] = _checked_recovery(directory, item, plan_sha)
            else:
                pending.append(item)
    proof = None
    sampling = None
    if pending:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('highest')
        expected = read_json(old.SOURCE/'collection/build/identity.json')['binding']
        require(runtime_precision() == expected['precision'], 'Previous native precision differs')
        memory = _memory_guard(lease, directory)
        try:
            model, _, _, proof = load_native(dict(model_key='deepseek', model_path=str(study.MODEL),
                                                  revision=REVISION, lease_path=lease,
                                                  gpu_memory_gib=34, cpu_memory_gib=48))
            spec, modules = decoder_spec(model, 'deepseek')
            validate_architecture(model, spec, modules)
            require(spec['source_sha256'] == expected['model_source_sha256'], 'Native decoder changed')
            gate = CpuGammaGate(CpuGateBank.from_checkpoint(study.MODEL, layers=(1,2)))
            for item in pending:
                guard(); memory()
                rid, wanted = item['request_id'], item['missing']
                row = rows[rid]
                require(row['trace_sha256'] == item['trace_sha256'], 'Build trace changed')
                trace, meta = old.source_request(row, 'build', guard)
                out = replay_request(model, trace, meta, gate, source_schema='wildchat_build', lease=lease)
                path = directory/'native'/(_stem(rid)+'.npz')
                payload = {k: out[k][wanted].numpy() for k in ('decode_steps','input_token_ids')}
                payload['dense_m0'] = out['dense_m0'][wanted].contiguous().view(torch.uint16).numpy()
                _write_npz(path, payload, budget)
                atomic_json(path.with_suffix('.json'), dict(request_id=rid, missing_sha256=plan_sha,
                            trace_sha256=row['trace_sha256'], payload_sha256=file_hash(path)))
                _, receipts[rid] = _checked_recovery(directory, item, plan_sha)
                del trace, meta, out, payload
            torch.cuda.synchronize()
            memory()
        finally:
            sampling = memory.stop()
    guard(); check_lease(lease); budget(64 << 10)
    result = dict(passed=True, missing_sha256=plan_sha, receipts=receipts,
                  official_model=proof, sampled_memory=sampling)
    atomic_json(directory/'native.json', result)
    return result


def export_bank(root, *, guard, budget):
    """CPU export: native paired values, original layer keys, true BF16 m0 only."""
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from .coarse1000_layer1_eval import _load_legacy_rows, assemble_bank, TARGETS
    from .paper1600_sealed_bank import sealed_identities
    directory = Path(root)/'extension'
    plan = _validate_plan(read_json(directory/'missing.json'), directory)
    plan_sha = file_hash(directory/'missing.json')
    chain = sealed_identities(guard=guard)
    require(chain['selection_sha256'] == plan['original_sha256'], 'Frozen 1000-row parent changed')
    extra, coords = _selection(directory, chain)
    a, e, flags = _keys(directory, extra)
    rank = {key(r): i for i,r in enumerate(extra)}
    ordered = [rank[key(r)] for r in coords]
    dense = {}
    if plan['missing_requests']:
        native = read_json(directory/'native.json')
        require(native.get('passed') and native['missing_sha256'] == plan_sha, 'Native recovery incomplete')
    for item in plan['requests']:
        guard(); rid = item['request_id']
        if item['saved']:
            src = item['source']
            require(file_hash(src['path']) == src['sha256'], 'Previous dense m0 bytes changed')
            data = load_file(src['path'], device='cpu')
            index = {t:i for i,t in enumerate(data['decode_steps'].tolist())}
            for u in item['saved']:
                dense[rid,u] = data['dense_m0'][index[u]].view(torch.uint16).numpy().copy()
        if item['missing']:
            recovered, receipt = _checked_recovery(directory, item, plan_sha)
            require(receipt == native['receipts'][rid], 'Recovery receipt changed')
            dense.update({(rid,u): recovered[i] for i,u in enumerate(item['missing'])})
    require(set(dense) == set(rank), 'Extension dense m0 rows differ from the selected coordinates')
    values = np.stack([dense[key(r)] for r in coords])
    from .fine_sim_lru_state import _raw_finite
    require(_raw_finite(values).all(), 'Non-finite recovered m0')
    verified, old = _load_legacy_rows(coords, guard=guard)
    require(coords == verified, 'Canonical row order differs')
    supp = dict(coordinates=coords, attention_values_axis=TARGETS, legacy_ffn_values_axis=TARGETS,
                target_key_axis=TARGETS, keys_a1=a[ordered], keys_e1=e[ordered],
                flags_1=flags[ordered], dense_m0=values)
    arrays, meta = assemble_bank(old, supp, coords)
    path = directory/'extra24.npz'
    _write_npz(path, arrays, budget)
    guard(); budget(64 << 10)
    record = dict(passed=True, model_revision=REVISION, original_sha256=plan['original_sha256'],
                  missing_sha256=plan_sha, selection_sha256=plan['selection_sha256'],
                  layer1_keys_sha256=plan['layer1_keys_sha256'], arrays_sha256=file_hash(path),
                  native_sha256=file_hash(directory/'native.json') if plan['missing_requests'] else None,
                  coordinates=coords, numeric_payload_bytes=meta['numeric_payload_bytes'])
    atomic_json(directory/'bank.json', record)
    return record


def extension_bindings(root):
    directory = Path(root)/'extension'
    record = read_json(directory/'bank.json')
    require(record['passed'] and record['model_revision'] == REVISION and len(record['coordinates']) == 24,
            'Incomplete bank extension')
    refs = dict(missing_sha256='missing.json', selection_sha256='selection.json',
                layer1_keys_sha256='layer1_keys.npz', arrays_sha256='extra24.npz')
    if record['native_sha256'] is not None:
        refs['native_sha256'] = 'native.json'
    for field, name in refs.items():
        require(file_hash(directory/name) == record[field], 'Extension file changed: ' + name)
    return {**{k:record[k] for k in refs}, 'original_sha256':record['original_sha256'],
            'bank_sha256':file_hash(directory/'bank.json')}


def merge_rows(arrays, coords, additions, extra_coords):
    """Merge into canonical tie order, allocating each destination array once."""
    import numpy as np
    require(set(arrays) == set(additions) == set(FIELDS), 'Incompatible bank fields')
    rows = list(coords) + list(extra_coords)
    order = sorted(range(len(rows)), key=lambda i: key(rows[i]))
    require(len({key(r) for r in rows}) == len(rows), 'Duplicate bank coordinates')
    dest = np.empty(len(rows), dtype=np.intp)
    dest[order] = np.arange(len(rows), dtype=np.intp)
    result = {}
    for field in FIELDS:
        x, y = arrays[field], additions[field]
        axis = 0 if field.startswith('values_') else 1
        require(x.dtype == y.dtype and x.ndim == y.ndim, 'Extension dtype/axes changed')
        x = x.swapaxes(0,axis)
        y = y.swapaxes(0,axis)
        require(len(x)==len(coords) and len(y)==len(extra_coords) and x.shape[1:]==y.shape[1:],
                'Extension geometry differs')
        shape = list(arrays[field].shape)
        shape[axis] = len(rows)
        backing = np.empty(shape, dtype=x.dtype)
        view = backing.swapaxes(0,axis)
        view[dest[:len(coords)]] = x
        view[dest[len(coords):]] = y
        result[field] = backing
    return result, [rows[i] for i in order]


def prefix_bank(root, arrays, coords, ranked, coarse, *, guard):
    from .history_bank_capacity import prefix
    require(len(coords)==1000, 'Grid requires the sealed 1,000-row parent bank')
    guard()
    if coarse in (128,256,384,512,640,768,896,1000):
        return prefix(arrays, coords, ranked, coarse)
    require(coarse == 1024, 'Unsupported coarse capacity')
    import numpy as np
    from .paper1600_sealed_bank import SAMPLED
    directory = Path(root)/'extension'
    proof = extension_bindings(root)
    require(proof['original_sha256'] == file_hash(SAMPLED/'selection/selection.json'),
            'Extension belongs to a different parent bank')
    record = read_json(directory/'bank.json')
    with np.load(directory/'extra24.npz', allow_pickle=False) as data:
        return merge_rows(arrays, coords, data, record['coordinates'])
