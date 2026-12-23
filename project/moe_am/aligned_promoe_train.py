"""Offline reconstruction of ProMoE's two-layer predictors for the public SepPredictor ABI."""
from argparse import ArgumentParser
from pathlib import Path

from .common import atomic_json, digest, read_json, sha_file

SOURCE = '022f8b22dc11c5fdfbbcee831f6628c14bccf6dd'
BASE = Path('/opt/moe/data/results')
WEIGHTS = Path('/dev/shm/moe-aligned-promoe-sep-v2')
SPECS = {
    'deepseek': (26, 64, 6, 1, '604d5664dddd88a0433dbae533b7fe9472482de0'),
    'qwen': (40, 256, 8, 0, '995ad96eacd98c81ed38be0c5b274b04031597b0'),
}


def layer_mapping(n, family):
    """Match build_predict_layer_mapping and utils.cpp's architecture-specific first window."""
    if family not in SPECS or n < 1:
        raise ValueError('Unknown MoE geometry')
    first = min(n, 3 if family == 'deepseek' else 1)
    ranges = {0: (0, 0), n: (0, first)}
    start = first
    for source in range(1, n):
        stop = min(n, source+3)
        ranges[source] = start, stop
        start = stop
    return dict(sorted(ranges.items()))


def traces(family, evaluation):
    n, experts, k, dense, revision = SPECS[family]
    deep = family == 'deepseek'
    root = BASE / ('deepseek_history_prediction_v2' if deep else 'qwen36_local_prediction_v1')
    records = []
    for path in root.glob('trace_metadata/gsm8k_*.json' if deep else 'requests/*/metadata.json'):
        row = read_json(path)
        if deep:
            actual = row['identity']['binding']['model_revision']
            trace, proof = root / row['trace_path'], row
            valid = row['residual_checks_passed'] is not False and row['actual_cuda']
        else:
            actual = row['model_revision']
            trace, proof = path.with_name('trace.safetensors'), read_json(path.with_name('complete.json'))
            valid = not row['smoke'] and sha_file(path) == proof['metadata_sha256']
        if not (valid and row['id'].startswith('gsm8k:test:') and proof['id'] == row['id']
                and row['n_decode'] == 64 and row['hook_generation_equal'] is not False and actual == revision
                and proof['passed'] and sha_file(trace) == proof['trace_sha256']):
            raise ValueError(f'Unverified trace: {path}')
        records.append(dict(id=row['id'], document_group=row['document_group'], path=str(trace),
                            sha256=proof['trace_sha256']))
    for key in ('id', 'document_group'):
        values = {r[key] for r in records}
        if len(records) != 50 or len(values) != 50 or values.intersection(r[key] for r in evaluation):
            raise ValueError('Expected 50 unique independent calibration requests')
    return sorted(records, key=lambda r: digest(r['id']))


def features(family, records):
    import torch
    from safetensors import safe_open
    n, experts, k, dense, _ = SPECS[family]
    x = torch.empty((len(records), 64, n, 2048), dtype=torch.bfloat16)
    y = torch.empty((len(records), 64, n, k), dtype=torch.long)
    for i, row in enumerate(records):
        with safe_open(row['path'], 'pt', device='cpu') as f:
            z, m, ids = [f.get_tensor(name) for name in ('router_residual', 'ffn', 'expert_ids')]
            if (z.shape != x[i].shape or m.shape != (64, n+dense, 2048) or ids.shape != y[i].shape
                    or ids.min() < 0 or ids.max() >= experts or (ids.sort().values.diff() == 0).any()):
                raise ValueError('Unexpected trace layout/routing')
            # The public hook uses the transformer layer output, not the gate logits.
            x[i].copy_(z + m[:, dense:])
            y[i].copy_(ids)
            if not torch.isfinite(x[i]).all():
                raise ValueError('Nonfinite layer output')
    return x, y


def examples(x, y, source, interval):
    start, stop = interval
    hidden = x[:, :, source-1]
    target = y[:, :, start:stop]
    if source == x.shape[2]:
        # Shift within each request BEFORE flattening. Never cross request boundaries.
        hidden, target = hidden[:, :-1], target[:, 1:]
    return hidden.flatten(0, 1).float().contiguous(), target.flatten(0, 1).contiguous()


def fit_head(train, valid, experts, epochs, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    inputs, selected = train
    width, outputs = inputs.size(-1), selected.size(1)*experts
    hidden = max(16, round(2_000_000 / (width + outputs) / 16)*16)
    net = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, outputs))
    targets = torch.zeros(len(inputs), selected.size(1), experts).scatter_(2, selected, 1.)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((experts-selected.size(-1))/selected.size(-1)))
    for _ in range(epochs):
        for indices in torch.randperm(len(inputs)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(inputs[indices]), targets[indices].flatten(1))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite predictor loss')
            loss.backward()
            opt.step()
    script = torch.jit.script(net.eval())
    with torch.inference_mode():
        values, labels = valid
        scores = script(values).reshape(len(values), -1, experts)
        if not torch.isfinite(scores).all():
            raise ValueError('Invalid predictor outputs')
        picks = scores.topk(labels.size(-1)).indices
        hits = int((picks.unsqueeze(-1) == labels.unsqueeze(-2)).any(-1).sum())
    return script, dict(hidden=hidden, parameters=sum(p.numel() for p in net.parameters()),
                        train_examples=len(inputs), validation_examples=len(values),
                        hits=hits, total=labels.numel())


def train(family, output, epochs=5):
    from .wildchat1600_queue import cohort
    if epochs < 1:
        raise ValueError('At least one epoch required')
    rows, stream = cohort()
    records = traces(family, rows)
    n, experts, k, _, revision = SPECS[family]
    x, y = features(family, records)
    folder = Path(output) / 'sep'
    folder.mkdir(parents=True, exist_ok=False)
    ranges = layer_mapping(n, family)
    results = {}
    for source, interval in ranges.items():
        for target in range(*interval):
            one = (target, target+1)
            training = examples(x[:45], y[:45], source, one)
            valid = examples(x[45:], y[45:], source, one)
            model, metrics = fit_head(training, valid, experts, epochs, 1729+target)
            name = f'{source}-{target}'
            model.save(str(folder / f'{name}.pt'))
            results[name] = metrics
            print(family, name, metrics['hits'], metrics['total'], flush=True)
    info = dict(family=family, revision=revision, upstream=SOURCE, epochs=epochs,
                trainer=sha_file(Path(__file__)), mapping=ranges, source_order_sha256=stream['order_sha256'],
                train=[r['id'] for r in records[:45]], validation=[r['id'] for r in records[45:]],
                trace_digest=digest(records), target='weighted BCE over routed expert IDs',
                optimizer='AdamW lr=0.001', seed_base=1729, heads=results,
                validation_recall=sum(m['hits'] for m in results.values())/sum(m['total'] for m in results.values()),
                files={p.name:sha_file(p) for p in folder.iterdir()})
    atomic_json(folder.parent/'manifest.json', info)
    print(family, 'validation recall', info['validation_recall'], flush=True)


def verify(directory, family):
    directory = Path(directory)
    info, folder = read_json(directory/'manifest.json'), directory/'sep'
    n, _, _, _, revision = SPECS[family]
    mapping = layer_mapping(n, family)
    expected = {f'{i}-{j}.pt' for i, interval in mapping.items() for j in range(*interval)}
    ids = info['train']+info['validation']
    if (info['family'] != family or info['revision'] != revision or info['upstream'] != SOURCE
            or len(info['train']) != 45 or len(ids) != 50 or len(set(ids)) != 50
            or any(not s.startswith('gsm8k:test:') for s in ids) or info['epochs'] < 1
            or expected != set(info['files']) or expected != {p.name for p in folder.iterdir()}
            or info['trainer'] != sha_file(Path(__file__)) or info['mapping'] != {str(i):list(r) for i,r in mapping.items()}
            or any(sha_file(folder/name) != h for name,h in info['files'].items())):
        raise ValueError('Unverified ProMoE weights, split, or target ranges')
    return info


def load_predictors(directory, family):
    import torch
    verify(directory, family)
    mapping = layer_mapping(SPECS[family][0], family)
    models = {(i,j): torch.jit.load(str(Path(directory)/'sep'/f'{i}-{j}.pt'), map_location='cpu').eval()
              for i, interval in mapping.items() for j in range(*interval)}
    return models, mapping


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('family', choices=SPECS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()
    train(args.family, args.output or WEIGHTS/args.family, args.epochs)
