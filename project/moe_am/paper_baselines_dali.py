"""DALI Eq. (10–11) for next-layer prediction with native Gate inputs."""

from dataclasses import dataclass
from pathlib import Path

from .common import digest, read_json, sha_file


CALIBRATION_ROOT = Path('/opt/moe/data/results/deepseek_dali_accuracy_v1')
MODEL_REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'


@dataclass(frozen=True)
class DaliCalibration:
    mean: object
    token_count: int
    provenance: dict

    @classmethod
    def from_batches(cls, batches, *, provenance):
        """Stream independent native BF16 normalized states, shaped [token, layer, hidden]."""
        import torch

        total = None
        count = 0
        for batch in batches:
            if (batch.ndim != 3 or batch.shape[1] < 2 or batch.shape[2] == 0
                    or batch.dtype != torch.bfloat16 or batch.device.type != 'cpu'
                    or not bool(batch.isfinite().all())):
                raise ValueError('Expected finite CPU BF16 adjacent-layer calibration states')
            states = batch.float()
            delta = states[:, 1:] - states[:, :-1]
            subtotal = delta.sum(dim=0, dtype=torch.float64)
            if total is None:
                total = subtotal
            else:
                if total.shape != subtotal.shape:
                    raise ValueError('Calibration batches use different layer or hidden dimensions')
                total += subtotal
            count += batch.shape[0]
        if count == 0:
            raise ValueError('DALI calibration requires at least one token')
        return cls((total / count).bfloat16(), count, dict(provenance))


def load_existing_calibration(root=CALIBRATION_ROOT):
    """Reuse the sealed DeepSeek-v2-Lite Base calibration on independent GSM8K."""
    import torch
    from safetensors.torch import load_file

    root = Path(root).resolve()
    config = read_json(root / 'run_config.json')
    protocol = config['protocol']
    config_id = digest({key: val for key, val in config.items() if key not in ('identity', 'created_at')})
    if (config['identity'] != config_id or protocol['revision'] != MODEL_REVISION
            or protocol['schema'] != 'dali-gate-input-v1'
            or protocol['source'] != 'post_attention_layernorm(z)'
            or protocol['sum'] != 'FP32 differences, FP64 token-weighted sum, BF16 residual and BF16 addition'
            or protocol['targets'] != list(range(1, 27))):
        raise ValueError('DALI calibration model or protocol identity differs')
    receipt_path = root / 'calibrate/complete.json'
    receipt = read_json(receipt_path)
    if (receipt.get('passed') is not True or receipt['stage'] != 'calibrate'
            or receipt['identity'] != config_id):
        raise ValueError('DALI calibration has no matching completion receipt')

    outputs = receipt['outputs']
    for name, expected_hash in outputs.items():
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root) or sha_file(path) != expected_hash:
            raise ValueError(f'DALI calibration receipt hash differs for {name}')
    requests = sorted(name for name in outputs if name.startswith('calibrate/requests/')
                      and name.endswith('/complete.json'))
    if len(requests) != protocol['requests']:
        raise ValueError('DALI calibration request count differs')

    total = torch.zeros((26, 2048), dtype=torch.float64)
    token_count = 0
    request_ids = set()
    for name in requests:
        record = read_json(root / name)
        request_id = record['request_id']
        tensor_name = str(Path(name).with_name('sum.safetensors'))
        count = record['count']
        if (record.get('passed') is not True or record['identity'] != config_id
                or not request_id.startswith('gsm8k:') or request_id in request_ids
                or count != protocol['decode_steps'] - 1
                or outputs.get(tensor_name) != record['sum_sha256']):
            raise ValueError(f'DALI calibration request receipt differs for {name}')
        payload = load_file(root / tensor_name, device='cpu')
        summary = payload['sum']
        if (summary.dtype != total.dtype or summary.shape != total.shape
                or not bool(summary.isfinite().all())):
            raise ValueError(f'Invalid DALI calibration tensor for {name}')
        total += summary
        request_ids.add(request_id)
        token_count += count

    if token_count <= 0:
        raise ValueError('DALI calibration contained no eligible tokens')
    return DaliCalibration((total / token_count).bfloat16(), token_count, {
        'dataset': 'GSM8K', 'model_revision': MODEL_REVISION,
        'decode_scope': 'decode >=1', 'identity': config_id,
        'requests': sorted(request_ids), 'receipt_sha256': sha_file(receipt_path),
    })


class DaliPredictor:
    """CPU prediction from observed source Norm and fixed offline residuals."""

    def __init__(self, gate_matrices, calibration, *, top_k=6):
        import torch

        self.matrices = dict(gate_matrices)
        self.calibration = calibration
        self.top_k = top_k
        mean = calibration.mean
        if (mean.ndim != 2 or mean.dtype != torch.bfloat16 or mean.device.type != 'cpu'
                or not bool(mean.isfinite().all()) or calibration.token_count <= 0
                or not self.matrices or type(top_k) is not int or not 1 <= top_k <= 6):
            raise ValueError('DALI requires finite CPU BF16 residuals and 1–6 prefetched experts')
        for target, matrix in self.matrices.items():
            if (type(target) is not int or not 1 <= target <= mean.shape[0]
                    or matrix.device.type != 'cpu' or matrix.dtype != torch.float32
                    or matrix.shape != (64, mean.shape[1]) or not bool(matrix.isfinite().all())):
                raise ValueError('DALI requires a finite CPU FP32 Gate matrix for each physical target')

    def _forecast(self, target, normalized):
        import torch
        import torch.nn.functional as F

        weight = self.matrices[target]
        if (normalized.dtype != torch.bfloat16 or normalized.device.type != 'cpu'
                or normalized.numel() != weight.shape[1]):
            raise ValueError('DALI requires one genuine normalized CPU BF16 source input')
        with torch.inference_mode():
            corrected = normalized.reshape(-1) + self.calibration.mean[target - 1]
            logits = F.linear(corrected.reshape(1, 1, -1).float(), weight)
            if not bool(logits.isfinite().all()):
                raise ValueError('Nonfinite DALI target logits')
            return corrected, logits.softmax(dim=-1, dtype=torch.float32).reshape(-1)

    def predict_scores(self, target, normalized):
        return self._forecast(target, normalized)[1]

    def predict(self, target, normalized):
        import torch

        corrected, scores = self._forecast(target, normalized)
        # At batch=1 all selected experts have one token. Break this workload
        # tie by Gate probability, then by the lowest ID among native Top-6.
        routed = scores.topk(6, sorted=False).indices.sort().values
        ranked = torch.argsort(scores[routed], descending=True, stable=True)
        ids = routed[ranked[:self.top_k]].tolist()
        return {'ids': ids, 'candidate': None, 'fallback_reason': None, 'state': corrected}


def build_existing_dali(gate_matrices, calibration_root=CALIBRATION_ROOT, *, top_k=6):
    return DaliPredictor(gate_matrices, load_existing_calibration(calibration_root), top_k=top_k)
