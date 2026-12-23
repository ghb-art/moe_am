"""Run the public DALI Eq. 13 calibration on independent WildChat prompts."""
from contextlib import ExitStack
from hashlib import sha256
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .aligned_dali_source import _select
from .common import digest
from .wc_data import load
from .wc_dali_build import attention_source, calibration_source

BATCH, WIDTH = 16, 64


def checked(context):
    cohort = {r['id']: r for r in load('d3')}
    rows = load('calibration')
    if (not context.rows or any(cohort.get(r['id']) != r for r in context.rows)
            or len(rows) != 50 or any(r['id'] in cohort for r in rows)
            or digest(rows) != context.options['calibration_sha256']):
        raise ValueError('Expected an independent WildChat DALI calibration split')
    return rows


def upstream(runtime, prompts, *, cpu_test=False):
    import torch
    path = calibration_source()
    text = path.read_text()
    if cpu_test:
        text = text.replace('"cuda"', '"cpu"').replace('torch.cuda.synchronize()', 'pass')
    scope = dict(__name__=__name__, torch=torch, os=os, F=torch.nn.functional,
                 load_wikitext_texts=lambda **kw: prompts, get_runtime=lambda: runtime)
    _select(scope, path.parent, {path.name: text}, path.name, ('calibrate_residual_vectors',),
            edits=(('from ktransformers.dali.runtime import get_runtime', ''),
                   ('Wikitext sequences;', 'WildChat sequences;')))
    return scope['calibrate_residual_vectors']


def prefill_only(attention):
    # The injected FlashInfer decode wrapper expects a paged KV cache even
    # during prefill. Author calibration explicitly calls with use_cache=False.
    # Bind the public non-paged prefill branch only for these forwards.
    path = attention_source()
    scope = dict(vars(attention))
    scope.setdefault('flash_attn_func', None)
    _select(scope, path.parent, {path.name: path.read_text()}, path.name, ('KDeepseekV2Attention',),
            methods=('forward_linux_triton',))
    return patch.object(attention.KDeepseekV2Attention, 'forward',
                        scope['KDeepseekV2Attention'].forward_linux_triton)


class Body:
    # The lm_head is not needed for the gate inputs. Do not run generation or
    # use a KV cache here. Calling the decoder also keeps token timing untouched.
    def __init__(self, model, guard, deep):
        self.model = model.model if deep else model.model.language_model
        self.config = model.config if deep else model.config.get_text_config()
        self.deep = deep
        self.guard = guard

    def __call__(self, **kwargs):
        self.guard()
        if not self.deep:
            # Qwen constructs 3-D rotary positions from the text indices.
            kwargs.pop('cache_position')
            kwargs['position_ids'] = kwargs['position_ids'].long()
        self.model(**kwargs)
        self.guard()


def calibrate(context, tokenizer, pipeline, rows, *, cpu_test=False):
    import torch
    api = pipeline.api
    body = Body(pipeline.model, context.guard, bool(pipeline.offset))
    fit = upstream(api.rt, [r['prompt'] for r in rows], cpu_test=cpu_test)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory()))
        if tokenizer.pad_token is None:
            stack.enter_context(patch.object(tokenizer, 'pad_token', tokenizer.eos_token))
        stack.enter_context(patch.object(api.prefetch, 'use_prefetch', False))
        stack.enter_context(patch.object(api.cache, 'enable_update', False))
        stack.enter_context(patch.multiple(api.rt.config, use_prefetch=False, enable_cache_update=False))
        if body.deep and not cpu_test:
            from ktransformers.operators import attention
            stack.enter_context(prefill_only(attention))
        stack.enter_context(pipeline.request(0))
        metrics = fit(body, tokenizer, str(tmp), num_sequences=len(rows), seq_len=WIDTH, batch_size=BATCH)
        n = len(pipeline.operators)-1
        if (metrics['num_res_vecs'] != n or metrics['total_tokens'] != WIDTH*len(rows)
                or not all(math.isfinite(v) for v in metrics.values()) or pipeline.layer):
            raise ValueError('Incomplete public DALI calibration')
        values = torch.stack([torch.load(tmp/f'layer-{i}.pt', map_location='cpu', weights_only=True)
                              for i in range(n)])
        if (values.dtype != torch.float32 or tuple(values.shape) != (n, body.config.hidden_size)
                or not torch.isfinite(values).all()):
            raise ValueError('Invalid public DALI residuals')
        signature = sha256(values.contiguous().view(torch.uint8).numpy()).hexdigest()
    api.prefetch.res_vec_list = list(values.to(api.prefetch.device, torch.bfloat16).unbind(0))
    pipeline.profile['calibration'] = dict(metrics, residual_sha256=signature,
                                          batch_size=BATCH, seq_len=WIDTH, requests=len(rows))
    return metrics['total_tokens']
