"""Bind the authors' split-head trainer to native WildChat traces, without its missing utils.py."""

import ast
from functools import partial
from hashlib import sha256
import math
from textwrap import dedent, indent
from types import SimpleNamespace

from .aligned_promoe_native_source import SOURCE_DIR


COMMIT = 'a3643fc81fc321289f71bff22023cb76dc83654e'
SCRIPT = SOURCE_DIR.parent.parent/'train_predict_model.py'
SCRIPT_HASH = '0cd4746cedd620f0974767c0de8162db0732212644f48f225ccdd72496b7c4dd'
# Architecture read from the released DeepSeek-V2-Lite-Chat-example/1-3.pt archive.
# None of its parameters enter the WildChat models.
EXAMPLE_HASH = '021165135314c4ac659d9a96c2a6a218a34e1255348580331acd1c5d581b2ad5'


def source():
    data = SCRIPT.read_bytes()
    if sha256(data).hexdigest() != SCRIPT_HASH:
        raise ValueError('ProMoE trainer source changed')
    return data.decode()


def recipe(family):
    if family not in ('deepseek', 'qwen'):
        raise ValueError('Unexpected ProMoE checkpoint')
    source()
    return dict(commit=COMMIT, script_sha256=SCRIPT_HASH, architecture_example_sha256=EXAMPLE_HASH,
                model_type='split', n_layer=2, hidden_size=1024,
                dropout=.5, negative_slope=.01, batch_size=8192, threshold_window=20, threshold=.0005,
                predict_output='gate', input_norm_method='std', loss_func='l1', lr=.0005,
                print_loss=False, missing_utils='local batch adapter, network, model context, gate z-score')


def _network(inputs, hidden, outputs, n_layer, dropout):
    from torch import nn
    if n_layer != 2:
        raise ValueError('Unsupported ProMoE predictor depth')
    return nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU(.01), nn.Dropout(dropout),
                         nn.Linear(hidden, outputs))


def normalize(logits):
    """Per-token z-score over all gate logits, implementing the documented std option."""
    import torch
    std, mean = torch.std_mean(logits, dim=-1, keepdim=True)
    return (logits-mean) / std.clamp_min(1e-8)


class _Dataset:
    def __init__(self, data):
        self.features, _, logits = data
        self.labels = normalize(logits)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index], index

    def __getitems__(self, indices):
        # The released loader has an identity collate function.
        return self[indices]

    def to(self, device):
        self.features, self.labels = self.features.to(device), self.labels.to(device)


class _Context:
    def __init__(self, model, loss, optimizer, lr, *, device, guard):
        self.model = model.to(device)
        self.loss = loss()
        self.optimizer = optimizer(self.model.parameters(), lr=lr)
        self.guard = guard

    def model_forward_with_loss(self, inputs, labels):
        pred = self.model(inputs)
        return pred, self.loss(pred, labels).item()

    def model_forward_with_loss_and_optimize(self, inputs, labels):
        self.guard()
        self.optimizer.zero_grad(set_to_none=True)
        pred = self.model(inputs)
        loss = self.loss(pred, labels)
        if not loss.isfinite():
            raise ValueError('Invalid prediction loss')
        loss.backward()
        self.optimizer.step()
        return pred.detach(), loss.item()


def bind(config, max_epochs, device, guard):
    """Execute the released train_loop and split model/optimizer/loader construction."""
    import torch
    from torch.utils.data import DataLoader

    text = source()
    tree = ast.parse(text)
    loop, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train_loop']
    utilities = SimpleNamespace(SimpleNN=_network, ModelContext=partial(_Context, device=device, guard=guard))
    env = dict(utils=utilities, DataLoader=DataLoader, torch=torch, math=math, device=device,
               tqdm=lambda loader, **_: loader)
    exec(compile(ast.Module(body=[loop], type_ignores=[]), str(SCRIPT), 'exec'), env)
    env['train_loop'] = partial(env['train_loop'], max_epochs=max_epochs)
    start = text.index('  if train_config.loss_func', text.index('def train_single_target_layer_model('))
    end = text.index('  # Save logs', start)
    setup = indent(dedent(text[start:end]), '    ')
    code = ('def fit(train_dataset, test_dataset, train_config, input_layer, target_layer):\n' +
            setup + '    return net.model, train_loss_list, test_loss_list\n')
    exec(compile(code, str(SCRIPT), 'exec'), env)
    return partial(env['fit'], train_config=SimpleNamespace(**config))


def fit_head(fit, train, valid, src, dst, seed):
    import torch
    torch.manual_seed(seed)
    model, training, validation = fit(_Dataset(train), _Dataset(valid), input_layer=src, target_layer=dst)
    if not training or len(training) != len(validation) or not all(map(math.isfinite, training+validation)):
        raise ValueError('Invalid ProMoE train/validation history')
    script = torch.jit.script(model.eval().cpu())
    with torch.inference_mode():
        inputs, labels, _ = valid
        scores = script(inputs)
        if not scores.isfinite().all():
            raise ValueError('Invalid trained predictor scores')
        top = scores.sort(-1, descending=True).indices[:, :labels.shape[-1]]
        hits = int((top.unsqueeze(-1) == labels.unsqueeze(1)).any(-1).sum())
    return script, dict(hidden=model[0].out_features, parameters=sum(p.numel() for p in model.parameters()),
                        train_examples=len(train[0]), validation_examples=len(valid[0]),
                        epochs=len(training), last_train_loss=training[-1], last_validation_loss=validation[-1],
                        hits=hits, total=labels.numel())
