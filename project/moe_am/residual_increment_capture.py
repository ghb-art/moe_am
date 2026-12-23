"""Receipt-bound native a0 supplementation from saved prompt and decode IDs."""
from collections import Counter, defaultdict
import gzip
from pathlib import Path
import tempfile
from unittest.mock import patch

from .common import atomic_json, check_lease, read_json, sha_file
from .residual_increment_study import ROOT, TEST, budget
from . import coarse1000_layer1_worker as source


def test_rows():
    from random import Random
    from .coarse1000_layer1_eval_worker import CATEGORIES
    data = read_json(TEST)
    rows = data['traces']
    if (data['model_revision'] != source.REVISION or not data['passed'] or
            Counter(r['category'] for r in rows) != Counter({c:25 for c in CATEGORIES})):
        raise ValueError('Expected the sealed WildChat 200')
    build, dev = source.manifests()
    for k in ('id', 'document_group'):
        if {r[k] for r in rows} & {r[k] for m in (build, dev) for r in m['traces']}:
            raise ValueError(f'Overlapping held-out {k}')
    rng = Random(17)
    buckets = []
    for cat in CATEGORIES:
        group = sorted((r for r in rows if r['category'] == cat), key=lambda r:r['id'])
        rng.shuffle(group)
        buckets.append(group)
    return [r for group in zip(*buckets, strict=True) for r in group]


def test_trace(row, guard):
    from safetensors.torch import load
    guard()
    path = Path(row['trace_path'])
    meta = Path(row['metadata_path'])
    allowed = TEST.parents[2] / 'native_capture/test/collection/validation'
    for item, expected in ((path, row['trace_sha256']), (meta, row['metadata_sha256'])):
        if not item.resolve().is_relative_to(allowed) or sha_file(item) != expected:
            raise ValueError('Confirmation trace identity differs')
    metadata = read_json(meta)
    if (metadata['id'] != row['id'] or metadata['document_group'] != row['document_group']
            or metadata['n_decode'] != row['n_decode'] or not metadata['passed']):
        raise ValueError('Confirmation metadata differs')
    with gzip.open(path, 'rb') as handle:
        payload = handle.read((32 << 20) + 1)
    if len(payload) > 32 << 20:
        raise ValueError('Unexpected confirmation trace size')
    return load(payload), metadata


def sidecar(kind, row, steps, *, recovered=None):
    from coarse1000_lru256_v1.runner import stem
    from safetensors.torch import load_file, save_file
    import torch
    folder = ROOT / 'a0' / kind
    path = folder / (stem(row) + '.safetensors')
    receipt = path.with_suffix('.json')
    identity = dict(id=row['id'], source_sha256=row['trace_sha256'], steps=steps,
                    revision=source.REVISION)
    if not receipt.exists():
        if recovered is None:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, suffix='.partial') as tmp:
            save_file(recovered, tmp.name)
            Path(tmp.name).replace(path)
            Path(tmp.name).touch()
        atomic_json(receipt, {**identity, 'sha256': sha_file(path)})
    info = read_json(receipt)
    if info != {**identity, 'sha256':sha_file(path)}:
        raise ValueError('a0 sidecar identity differs')
    data = load_file(str(path))
    if (data['decode_steps'].tolist() != steps or data['attention_a0'].dtype != torch.bfloat16
            or data['attention_a0'].shape != (len(steps), 2048)):
        raise ValueError('a0 sidecar geometry differs')
    return data


def capture(lease):
    import torch
    from coarse1000_lru256_v1.runner import expected_a0, read_a0, request_rows
    from coarse1000_sampled_v1 import downstream
    from .coarse1000_layer1_supplement import replay_request, _bits_equal
    from .paper1600_sealed_bank import load_banks
    guard = lambda:check_lease(lease)
    def action(model, gate, memory):
        expected = expected_a0()
        for row in request_rows()[:2]:
            trace, meta = source.source_request(row, 'validation', guard)
            recovered = replay_request(model, trace, meta, gate, source_schema='wildchat_validation', lease=lease)
            if not _bits_equal(recovered['attention_a0'], read_a0(row, expected[row['id']])):
                raise ValueError('Native a0 smoke differs')
        arrays, coords, audit = banks['candidate']
        found = defaultdict(list)
        for i, coord in enumerate(coords):
            found[coord['request_id']].append((coord['decode_step'],i))
        build_jobs = [(r, sorted(found[r['id']])) for r in build['traces'] if r['id'] in found]
        test_jobs = [(r, [(i,None) for i in range(r['n_decode'])]) for r in test_rows()]
        for kind, jobs in (('build',build_jobs), ('test',test_jobs)):
            for n, (row, selected) in enumerate(jobs, 1):
                guard(); memory()
                steps = [i for i,_ in selected]
                if sidecar(kind,row,steps) is None:
                    if kind=='build':
                        trace,meta = source.source_request(row,'build',guard)
                    else:
                        trace,meta = test_trace(row,guard)
                    out = replay_request(model,trace,meta,gate,
                        source_schema='wildchat_build' if kind=='build' else 'wildchat_validation',lease=lease)
                    if kind=='build':
                        indexes = [i for _,i in selected]
                        for name, expected in (
                            ('dense_m0',torch.from_numpy(arrays['values_m'][indexes,0]).view(torch.bfloat16)),
                            ('keys_a1',torch.from_numpy(arrays['keys_a'][0,indexes])),
                            ('keys_e1',torch.from_numpy(arrays['keys_m'][0,indexes]))):
                            if not _bits_equal(out[name][steps],expected):
                                raise ValueError(f'Coarse {name} differs for {row["id"]}')
                    sidecar(kind,row,steps,recovered={k:out[k][steps].contiguous() for k in
                        ('attention_a0','residual_z1','decode_steps','input_token_ids')
                        if kind=='build' or k!='residual_z1'})
                if n%8==0 or n==len(jobs):
                    atomic_json(ROOT/'capture.progress.json',dict(kind=kind,completed=n,total=len(jobs)))
                    print(kind,n,len(jobs),flush=True)
        return dict(build_requests=len(build_jobs),coarse_rows=len(coords),test_requests=len(test_jobs),
                    selection_sha256=audit['selection_sha256'])
    with load_banks(guard=guard,budget=budget) as (banks, build, _, _, _):
        with patch.object(downstream,'ROOT',ROOT):
            result = downstream.native_worker(lease,action,budget=budget)
    atomic_json(ROOT/'capture.json',result)
