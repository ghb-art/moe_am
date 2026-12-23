"""CPU-only check of all exported SepPredictor heads on held-out requests."""
import json
from . import aligned_promoe_train as training
from .common import digest, sha_file
from .wildchat1600_queue import cohort


def verify_residuals(records, dense):
    """Check the feature used by the output hook against the next layer's trace."""
    from safetensors import safe_open
    import torch
    count = 0
    for row in records:
        with safe_open(row['path'], 'pt', device='cpu') as trace:
            z, mlp, attention = (trace.get_tensor(k) for k in ('router_residual','ffn','a'))
            reconstructed = (z[:, :-1] + mlp[:, dense:-1]) + attention[:, dense+1:]
            if not torch.equal(reconstructed, z[:, 1:]):
                raise ValueError('Inconsistent FFN offset or residual trace')
            count += reconstructed.numel()
    return count


def replay(family, rows):
    import torch
    location = training.WEIGHTS/family
    manifest = training.verify(location, family)
    records = training.traces(family, rows)
    if (digest(records) != manifest['trace_digest']
            or [r['id'] for r in records] != manifest['train']+manifest['validation']):
        raise ValueError('Training traces or split changed')
    n, experts, k, dense, revision = training.SPECS[family]
    residual_values = verify_residuals(records, dense)
    x, y = training.features(family, records[45:])
    heads, mapping = training.load_predictors(location, family)
    seen = set()
    hits = total = online_hits = 0
    from .aligned_promoe_runtime import predict_one
    with torch.inference_mode():
        for (src, dst), head in heads.items():
            if dst in seen or dst not in range(*mapping[src]):
                raise ValueError('Repeated or unexpected target')
            seen.add(dst)
            # Independent reconstruction with one request at a time, no flattened shifts.
            correct = count = 0
            for hidden, labels in zip(x,y,strict=True):
                features, target = hidden[:,src-1], labels[:,dst]
                if src == n:
                    features, target = features[:-1], target[1:]
                values = head(features.float())
                if values.shape != (len(features), experts) or not torch.isfinite(values).all():
                    raise ValueError('Expected one score per expert')
                pred = values.topk(k).indices
                correct += int((target.unsqueeze(-1) == pred.unsqueeze(-2)).any(-1).sum())
                count += target.numel()
                # The online scheduler issues batch-one jobs and uses descending sort.
                for token, truth in zip(features, target, strict=True):
                    selected = predict_one(head, token.reshape(1,-1).float(), experts, k)
                    online_hits += len(set(selected).intersection(truth.tolist()))
            entry = manifest['heads'][f'{src}-{dst}']
            if (correct, count) != (entry['hits'], entry['total']):
                raise ValueError(f'TorchScript replay mismatch {src}-{dst} {correct} vs {entry["hits"]}')
            hits += correct
            total += count
    if seen != set(range(n)):
        raise ValueError('Incomplete prediction coverage')
    return dict(model=family, revision=revision, trained_heads=len(heads), top_k=k,
                train_requests=len(manifest['train']), validation_requests=len(manifest['validation']),
                epochs=manifest['epochs'], hits=online_hits, total=total, recall=online_hits/total,
                batched_hits=hits, residual_values=residual_values,
                split_digest=digest(manifest['train']+manifest['validation']), traces=manifest['trace_digest'],
                weights_manifest_sha256=sha_file(location/'manifest.json'))


if __name__ == '__main__':
    rows = cohort()[0]
    result = [replay(f, rows) for f in training.SPECS]
    if len({r['split_digest'] for r in result}) != 1:
        raise ValueError('The two models must use the same held-out requests')
    print(json.dumps(result, indent=2))
