"""Native one-request capture for causal local and Fate CPU reference replay.

The underlying observer supplies the real decode a/m, router residual and
native Top-6. This adapter additionally captures the original embedding, z0,
and *actual native* source post-attention Norm outputs for targets 1..26.
No model, device or GPU allocation occurs on module import.
"""
from __future__ import annotations


def observer_class():
    import torch
    from .adapters import hidden_input, tensor_output
    from .history_capture_v2 import HistoryObserver, assemble

    class PaperObserver(HistoryObserver):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.paper_current = {}
            self.paper_values = {}

        def __enter__(self):
            super().__enter__()
            try:
                decoder = getattr(self.model, 'model', None)
                embedding = getattr(decoder, 'embed_tokens', None)
                if embedding is None:
                    raise RuntimeError('DeepSeek text embedding module is absent')
                self.handles.append(embedding.register_forward_hook(self._paper_output('embedding')))
                self.handles.append(self.modules[0][3].register_forward_pre_hook(
                    self._paper_norm_pre, with_kwargs=True))
                for source in range(26):
                    self.handles.append(self.modules[source][3].register_forward_hook(
                        self._paper_output(f'norm.{source}')))
            except BaseException:
                super().__exit__(None, None, None)
                raise
            return self

        def _root_pre(self, module, args, kwargs):
            super()._root_pre(module, args, kwargs)
            self.paper_current = {}

        def _put(self, name, value):
            if self.phase != 'decode': return
            if (name in self.paper_current or not isinstance(value, torch.Tensor)
                    or tuple(value.shape) != (1, 1, self.spec['hidden_size'])
                    or value.dtype != torch.bfloat16):
                raise RuntimeError('Unexpected or duplicate native decode field: ' + name)
            self.paper_current[name] = value.detach().reshape(-1).to('cpu', copy=True)

        def _paper_output(self, name):
            def hook(module, args, output):
                self._put(name, tensor_output(output))
            return hook

        def _paper_norm_pre(self, module, args, kwargs):
            self._put('z0', hidden_input(args, kwargs))

        def _root_post(self, module, args, kwargs, output):
            if self.phase == 'decode':
                required = {'embedding', 'z0'} | {f'norm.{i}' for i in range(26)}
                if set(self.paper_current) != required:
                    raise RuntimeError('Native source Norm / first-layer observations are incomplete')
                for name, value in self.paper_current.items():
                    self.paper_values.setdefault(name, []).append(value)
                self.paper_current = {}
            return super()._root_post(module, args, kwargs, output)

        def paper_assemble(self, generated):
            native = assemble(self, self.spec, generated, self.prompt_length)
            n, h = len(self.input_token_ids), self.spec['hidden_size']
            def stacked(name):
                values = self.paper_values.get(name, [])
                if len(values) != n:
                    raise RuntimeError('Incomplete native input: ' + name)
                return torch.stack(values) if n else torch.empty((0, h), dtype=torch.bfloat16)
            embedding, z0 = stacked('embedding'), stacked('z0')
            a0, m0 = native['a'][:, 0], native['ffn'][:, 0]
            a1, z1 = native['a'][:, 1], native['router_residual'][:, 0]
            if not torch.equal((embedding + a0).view(torch.uint16), z0.view(torch.uint16)):
                raise RuntimeError('Native BF16 first attention residual replay differs')
            if not torch.equal(((z0 + m0) + a1).view(torch.uint16), z1.view(torch.uint16)):
                raise RuntimeError('Native BF16 first dense residual replay differs')
            source_norm = torch.stack([stacked(f'norm.{i}') for i in range(26)], dim=1)
            supplement = dict(embedding=embedding, attention_a0=a0, dense_m0=m0,
                residual_z0=z0, attention_a1=a1, residual_z1=z1,
                decode_steps=native['decode_steps'], input_token_ids=native['input_token_ids'])
            # The legacy evaluator names only MoE output axes; dense m0 is an
            # explicit separate field. Keep all original BF16 bit patterns.
            trace = dict(a=native['a'][:, 1:], ffn=native['ffn'][:, 1:],
                dense_m0=m0, router_residual=native['router_residual'],
                expert_ids=native['expert_ids'], decode_steps=native['decode_steps'],
                input_token_ids=native['input_token_ids'])
            return native, trace, supplement, source_norm

    return PaperObserver
