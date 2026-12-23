"""Pinned DALI scheduling and timing with independent WildChat calibration only."""

from . import aligned_dali as dali
from .wc_dali_build import ROOT as NATIVE_ROOT
from .wc_dali_quant import banks as _banks
from .wc_dali_native import PublicPipeline, load_backbone
from .aligned_dali import mounts as mounts, verify as verify
from .common import digest
from .wc_dali_calibration import checked, calibrate


BACKBONE = {
    'deepseek': 'Q4_K_M matrix policy, INT4 Marlin via KTransformers',
    'qwen': 'Q8_0 / INT8 Marlin full attention and lm_head, native BF16 DeltaNet',
}


def environment(family):
    env = dali.environment(family)
    env['PYTHONPATH'] = str(NATIVE_ROOT) + ':' + env['PYTHONPATH']
    if family == 'qwen':
        env['PYTORCH_ALLOC_CONF'] += ',pinned_use_cuda_host_register:True,pinned_num_register_threads:2'
    return env


def _factory(family, residual):
    from paper80_v2.resident import _derive

    def pipeline(context, cfg, *args):
        return PublicPipeline(*args, family=family, model_path=context.model_path,
                              budget=context.budget_bytes, allocator=cfg['allocator_bytes'])

    bind = ('pipeline = Pipeline(model,', 'pipeline = public(context, cfg, model,')
    if family == 'deepseek':
        return _derive(dali._deepseek, (bind,
            ('author.load_model(cfg, chat)', 'load_backbone(author, cfg, chat, context.guard)'),
            ('    from .paper_baselines_dali import load_existing_calibration\n', ''),
            ("calibration = load_existing_calibration()\n    residual = calibration.mean[1:].to('cuda', torch.bfloat16)",
             'residual, samples = wildchat(torch)'),
            ('return pipeline, measure, calibration.token_count',
             'return pipeline, measure, fit(context, tokenizer, pipeline, samples)'),
        ), wildchat=residual, fit=calibrate, public=pipeline, load_backbone=load_backbone)
    if family == 'qwen':
        return _derive(dali._qwen, (bind,
            ('from .dali_release_runtime import load_qwen_release, qwen_banks, qwen_delta', ''),
            ('release = load_qwen_release()', 'release = None'),
            ('qwen_delta(torch, model, modules, context.guard)', 'wildchat(torch)'),
            ('return pipeline, measure, samples',
             'return pipeline, measure, fit(context, tokenizer, pipeline, samples)'),
        ), wildchat=residual, fit=calibrate, qwen_banks=_banks, public=pipeline)
    raise ValueError('Invalid DALI model')


def run(context):
    from paper80_v2.resident import _derive

    rows = checked(context)

    def residual(torch):
        # Temporary zeros used solely to allocate the prefetcher. Calibration
        # runs with prefetch disabled, then installs the measured vectors.
        n = 25 if context.family == 'deepseek' else 39
        return torch.zeros(n, 2048, device='cuda', dtype=torch.bfloat16), rows

    runner = _derive(dali.run, (
        ("calibration='v4 GSM8K adjacent norm deltas'", "calibration='WildChat adjacent norm deltas'"),
    ), _deepseek=_factory('deepseek', residual), _qwen=_factory('qwen', residual))
    result = runner(context)
    result.update(calibration_sha256=digest(rows), calibration_requests=len(rows),
                  dali_sha256=result['profile']['calibration']['residual_sha256'])
    cpu, gpu = ('Q4_K_M per-matrix', 4) if context.family == 'deepseek' else ('Q8_0', 8)
    result.update(slots=result['profile']['cache_plan']['slots'],
                  weights=f'Routed GGML {cpu} CPU / INT{gpu} Marlin GPU',
                  backbone=BACKBONE[context.family],
                  scheduler='greedy_assign_dali_cpu', cache_seed=1234, cpu_workers=3,
                  host_copy='single DMA fused gate_up/down', group_size=64)
    return result
