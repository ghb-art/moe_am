"""Independent WildChat trajectories shared by ProMoE training and DALI calibration."""

import gc
from hashlib import sha256
from math import isfinite
from pathlib import Path

from . import aligned_promoe as promoe
from . import aligned_promoe_native as native
from . import aligned_promoe_train as trainer
from . import wc_promoe_train as released
from .aligned_promoe import environment as environment, mounts as mounts
from .aligned_promoe_runtime_cache import slot_counts
from .common import atomic_json, digest, read_json, sha_file
from .wc_data import MANIFEST, load


INDEX = {
    'deepseek': 'd2cdb2f325f6682cf3ad1ad2526a9f979d857390b579380c0331d975136e0acf',
    'qwen': '41b9356101ebf8e7519e150dc811f80c4226e727301fbb032b890f006ed0be83',
}
# SHA256 over the ordered list of 50 model-specific token ID digests.
INPUTS = {
    'deepseek': '211b7f1ca49827952da9df3be066b7ee06199f1dcb45ea207a28592bce27e4fd',
    'qwen': '8dc0a374a0d56803fc61a47f6a0d3de0052758c1da606e502debd80c6cddde8f',
}
MAX_BYTES = 380 << 20
SPLIT = 45
MAXIMUM = 65
runtime_identity = native.runtime_identity


def identity(family):
    rows = load('calibration')
    n, experts, k, _, revision = trainer.SPECS[family]
    mapping = trainer.layer_mapping(n, family)
    ids = [r['id'] for r in rows]
    return dict(format_version=2, family=family, revision=revision, model_index_sha256=INDEX[family],
                runtime=runtime_identity(family),
                dataset='wildchat', dataset_manifest=MANIFEST, calibration_sha256=digest(rows),
                model_inputs_sha256=INPUTS[family], train=ids[:SPLIT], validation=ids[SPLIT:],
                max_new_tokens=MAXIMUM, generation='greedy, natural EOS', layers=n, experts=experts, top_k=k,
                upstream=trainer.SOURCE, mapping={str(i):list(span) for i,span in mapping.items()},
                trainer_sha256=sha_file(released.__file__), capture_sha256=sha_file(Path(__file__).with_name('wc_promoe_capture.py')),
                adapter_sha256=sha_file(__file__), epochs=2000, seed_base=1729,
                training_recipe=released.recipe(family), optimizer='Adam lr=0.0005', training_device='cuda:0',
                target='L1 on per-token normalized native gate logits',
                dali='all 50 requests, adjacent normalized gate inputs, skip first decode in each request',
                dali_shape=[n-1, 2048] if family == 'deepseek' else [n-1, 1, 2048])


def examples(traces, source, target):
    """Align before concatenating variable-length requests, including zero-length decode."""
    import torch
    xs, ys, scores = [], [], []
    for x, y, logits in traces:
        if source == x.shape[1]:
            x, y, logits = x[:-1], y[1:], logits[1:]
        xs.append(x[:, source-1])
        ys.append(y[:, target])
        scores.append(logits[:, target])
    if not sum(map(len, xs)):
        raise ValueError('Empty predictor split')
    return torch.cat(xs).float().contiguous(), torch.cat(ys).contiguous(), torch.cat(scores).float().contiguous()


def _trace_sha(*tensors):
    import torch
    h = sha256()
    for tensor in tensors:
        h.update(tensor.contiguous().view(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def _capture(context, meta):
    import torch
    from .wc_promoe_capture import collector

    family = context.family
    layout = promoe.LAYOUTS[family]
    engine, tokenizer, positions = collector(context, layout, slot_counts(layout.slots, meta['layers']))
    inputs = [promoe.prompt_ids(family, row, tokenizer) for row in context.history]
    if digest([digest(ids) for ids in inputs]) != INPUTS[family]:
        raise ValueError('WildChat calibration tokenizer changed')
    traces, records = [], []
    total = torch.zeros((meta['layers']-1, 2048), dtype=torch.float64)
    count = 0
    with engine:
        for row, ids in zip(context.history, inputs, strict=True):
            context.guard()
            if not ids or len(ids) + MAXIMUM > positions:
                raise ValueError('WildChat calibration prompt out of bounds')
            x, y, logits, delta, tokens, stop = engine.generate(ids, MAXIMUM)
            traces.append((x, y, logits))
            total.add_(delta)
            count += max(0, len(x)-1)
            records.append(dict(id=row['id'], model_input_sha256=digest(ids), generated_sha256=digest(tokens),
                                trace_sha256=_trace_sha(x, y, logits, delta), decode_steps=len(x), stop_reason=stop))
            print('WildChat calibration', family, len(records), len(x), stop, flush=True)
    if not count or not total.isfinite().all():
        raise ValueError('Empty or invalid DALI calibration')
    meta.update(records=records, trace_digest=digest(records), dali_tokens=count)
    return traces, (total / count).to(torch.bfloat16).reshape(meta['dali_shape'])


def _fit(context, meta, traces, residual, *, lib=None):
    import torch
    from safetensors.torch import save_file

    folder = Path(context.output)
    heads = folder/'sep'
    heads.mkdir(parents=True, exist_ok=False)
    fit = released.bind(meta['training_recipe'], meta['epochs'], meta['training_device'], context.guard)
    results = {}
    mapping = (native.training_mapping(lib, context.family) if lib is not None else
               trainer.layer_mapping(meta['layers'], context.family))
    for source, span in mapping.items():
        for target in range(*span):
            context.guard()
            train = examples(traces[:SPLIT], source, target)
            valid = examples(traces[SPLIT:], source, target)
            model, metrics = released.fit_head(fit, train, valid, source, target, meta['seed_base']+target)
            name = f'{source}-{target}'
            path = heads/f'{name}.pt'
            model.save(str(path))
            # Check the serialized head on the held-out actual decode features.
            with torch.no_grad():
                reloaded = torch.jit.load(str(path), map_location='cpu').eval()
                values = valid[0]
                torch.testing.assert_close(reloaded(values), model(values), rtol=0, atol=0)
            del reloaded, model, train, valid
            results[name] = metrics
            print('WildChat predictor', context.family, name, metrics['hits'], metrics['total'], flush=True)
    if lib is not None:
        _check_native_export(lib, folder, context.family, traces[SPLIT:], context.guard)
    save_file({'residual': residual.contiguous()}, str(folder/'dali.safetensors'))
    recall = sum(h['hits'] for h in results.values()) / sum(h['total'] for h in results.values())
    files = {str(p.relative_to(folder)):sha_file(p) for p in [*heads.iterdir(), folder/'dali.safetensors']}
    meta.update(heads=results, files=files, validation_recall=recall)
    context.guard()
    atomic_json(folder/'manifest.json', meta)


def _check_native_export(lib, folder, family, validation, guard):
    """Verify the original C++ loader, BF16 conversion and ranking on held-out decode outputs."""
    import torch

    heads = native.Heads(lib, folder, family)
    try:
        features = next(x for x, _, _ in validation if len(x) >= 2)
        with torch.inference_mode():
            for source, (start, stop) in heads.mapping.items():
                if start == stop:
                    continue
                state = features[0, source-1].reshape(1, 2048).contiguous()
                for target in range(start, stop):
                    guard()
                    ref = torch.jit.load(str(folder/'sep'/f'{source}-{target}.pt'), map_location='cpu').eval()
                    expected = ref(state.float()).sort(-1, descending=True).indices[0, :heads.k].tolist()
                    if heads.predict(source, target, state) != expected:
                        raise ValueError(f'C++ ProMoE validation failed for head {source}-{target}')
                    del ref
    finally:
        heads.close()


def collect(context):
    import torch
    from . import wc_run

    family = context.family
    context.guard()
    folder = Path(context.output)
    if (context.history != load('calibration') or context.rows != load('d3')
            or context.budget_bytes != promoe.LAYOUTS[family].budget or context.max_new_tokens != MAXIMUM
            or sha_file(context.model_path/'model.safetensors.index.json') != INDEX[family]):
        raise ValueError('WildChat calibration split, model or generation settings changed')
    if any((folder/item).exists() for item in ('manifest.json','sep','dali.safetensors')):
        raise FileExistsError('Cannot overwrite calibration assets')
    wc_run.budget(MAX_BYTES)
    meta = identity(family)
    lib = native.library(context.guard)
    traces, residual = _capture(context, meta)
    # Break model / expert wrapper reference cycles before the CPU optimizer starts.
    gc.collect()
    torch.cuda.empty_cache()
    context.guard()
    wc_run.budget(MAX_BYTES)
    with torch.inference_mode(False), torch.enable_grad():
        _fit(context, meta, traces, residual, lib=lib)
    info = verify(family, folder)
    context.guard()
    return dict(family=family, dataset='wildchat', calibration_requests=len(info['records']),
                calibration_sha256=info['calibration_sha256'], predictors_sha256=digest(info),
                predictor_heads=len(info['heads']), validation_recall=info['validation_recall'],
                decode_steps=sum(r['decode_steps'] for r in info['records']), dali_tokens=info['dali_tokens'],
                dali_sha256=info['files']['dali.safetensors'])


def verify(family, folder):
    """Host-side validation of both artifacts, with no torch or checkpoint load."""
    folder = Path(folder)
    info = read_json(folder/'manifest.json')
    fixed = identity(family)
    if any(info.get(k) != v for k,v in fixed.items()):
        raise ValueError('WildChat calibration identity changed')
    records = info['records']
    if ([r['id'] for r in records] != fixed['train']+fixed['validation']
            or digest([r['model_input_sha256'] for r in records]) != INPUTS[family]
            or any(not 0 <= r['decode_steps'] < MAXIMUM or r['stop_reason'] not in ('length', 'eos')
                   or (r['stop_reason'] == 'length' and r['decode_steps'] != MAXIMUM-1) for r in records)
            or info['trace_digest'] != digest(records)
            or info['dali_tokens'] != sum(max(0,r['decode_steps']-1) for r in records) or not info['dali_tokens']):
        raise ValueError('Invalid WildChat calibration records')
    names = {f'{i}-{j}' for i,span in fixed['mapping'].items() for j in range(*span)}
    heads = info['heads']
    if set(heads) != names or {p.name for p in (folder/'sep').iterdir()} != {name+'.pt' for name in names}:
        raise ValueError('Missing or extra SepPredictor head')
    for name, metrics in heads.items():
        shift = int(name.split('-')[0]) == fixed['layers']
        sizes = [sum(max(0,r['decode_steps']-shift) for r in part)
                 for part in (records[:SPLIT], records[SPLIT:])]
        hidden = fixed['training_recipe']['hidden_size']
        if (metrics['hidden'] != hidden or metrics['parameters'] != (2048+1)*hidden+(hidden+1)*fixed['experts']
                or not 2*fixed['training_recipe']['threshold_window'] < metrics['epochs'] <= fixed['epochs']
                or not all(isfinite(metrics[key]) and metrics[key] >= 0 for key in ('last_train_loss','last_validation_loss'))
                or sizes != [metrics['train_examples'],metrics['validation_examples']] or min(sizes) < 1
                or metrics['total'] != sizes[1]*fixed['top_k'] or not 0 <= metrics['hits'] <= metrics['total']):
            raise ValueError('Predictor alignment or held-out metrics changed')
    recall = sum(h['hits'] for h in heads.values()) / sum(h['total'] for h in heads.values())
    expected = {f'sep/{name}.pt' for name in names} | {'dali.safetensors'}
    if (recall != info['validation_recall'] or set(info['files']) != expected
            or sum((folder/name).stat().st_size for name in expected | {'manifest.json'}) >= MAX_BYTES
            or any(sha_file(folder/name) != info['files'][name] for name in expected)):
        raise ValueError('Unverified WildChat weights, calibration or scores')
    return info


def checked(context):
    folder = Path(context.options['asset_dir'])
    meta = verify(context.family, folder)
    if context.options.get('predictors_sha256', digest(meta)) != digest(meta):
        raise ValueError('WildChat assets changed after preflight')
    cohort = {r['id']:r for r in load('d3')}
    if not context.rows or any(cohort.get(row['id']) != row for row in context.rows):
        raise ValueError('Expected held-out WildChat evaluation requests')
    if sha_file(context.model_path/'model.safetensors.index.json') != INDEX[context.family]:
        raise ValueError('Checkpoint changed since WildChat calibration')
    return folder, meta


def load_predictors(directory, family):
    import torch
    mapping = trainer.layer_mapping(trainer.SPECS[family][0], family)
    models = {(i,j): torch.jit.load(str(Path(directory)/'sep'/f'{i}-{j}.pt'), map_location='cpu').eval()
              for i,span in mapping.items() for j in range(*span)}
    return models, mapping


def run(context):
    from .wc_promoe_capture import evaluator

    folder, meta = checked(context)
    result = promoe.run(context, wildchat=folder, evaluator=evaluator)
    result.update(runtime=runtime_identity(context.family),
                  calibration_sha256=meta['calibration_sha256'], predictors_sha256=digest(meta),
                  train_requests=SPLIT, validation_requests=len(meta['validation']))
    return result
