"""Opt-in exact CPU history reuse and score-preserving route delivery.

Import starts no model, native build, Torch or GPU work.  The original
single-event query, whole-history search, BF16 synthesis and Top-6 selection
are retained.  Only a separate six-expert schedule is sorted by the six
values already computed by that same unsorted Top-k invocation.
"""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType
import importlib.util
import inspect
import math
import os
import textwrap

NAME = 'moe_wildchat_ready_scored_route_v1'
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_wildchat_ready_v1/scored_route_build')
REFERENCE_SHA256 = '6898a2e3d830db17142bfe75b9f68c4af9b73d0922cc69137811e83b1dafccb1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scheduling_order(ids, scores):
    """Sort only the already chosen six; never choose another expert."""
    ids, scores = tuple(ids), tuple(scores)
    require(len(ids) == len(scores) == 6 and len(set(ids)) == 6
            and all(type(expert) is int and 0 <= expert < 64 for expert in ids),
            'Expected six unique original predicted expert IDs')
    require(all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in scores),
            'Expected six finite nonnegative probabilities from the same Top-k')
    return [expert for expert, _ in sorted(zip(ids, scores), key=lambda item: (-item[1], item[0]))]


def verify_source():
    """Check that the new route has only argument/field plumbing plus scores."""
    from .common import sha_file
    original = Path(__file__).with_name('history_bitwidth_kernel.cpp')
    require(sha_file(original) == REFERENCE_SHA256, 'Retained gamma-only route changed')
    text = original.read_text()
    start = text.index('        c10::InferenceMode inference;cpu_bf16(z,"residual");')
    end = text.index('\n    }', start)
    retained = text[start:end]
    wanted = retained.replace('        const auto& layer=layers_.at(id);\n', '')
    wanted = wanted.replace('layer.gamma', 'gamma_').replace('layer.weight', 'weight_')
    before = 'return {state,std::get<1>(selected).reshape({6}),finite};'
    after = 'return {state,std::get<1>(selected).reshape({6}),finite,std::get<0>(selected).reshape({6})};'
    require(wanted.count(before) == 1, 'Original route return shape changed')
    wanted = wanted.replace(before, after)
    source = Path(__file__).with_suffix('.cpp').read_text()
    first = source.index('        c10::InferenceMode inference;cpu_bf16(z,"residual");')
    last = source.index('\n    }', first)
    require(source[first:last] == wanted, 'Scored route changed arithmetic or validation')
    return dict(reference_sha256=REFERENCE_SHA256, source_sha256=sha_file(Path(__file__).with_suffix('.cpp')),
                same_route_arithmetic=True, same_unsorted_topk=True, added_only_selected_values=True)


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension, BuildExtension
    from .common import atomic_json, now, sha_file
    proof = verify_source()
    require(not torch.cuda.is_initialized(), 'Scored route build must be CPU-only')
    directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
    previous, source = Path.cwd(), Path(__file__).with_suffix('.cpp')
    try:
        os.chdir(directory)
        setup(name=NAME, packages=[], py_modules=[], ext_modules=[CppExtension(NAME, [str(source)],
            extra_compile_args=['-O2', '-g0', '-ffp-contract=off'])],
            cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext', '--build-lib', str(directory), '--build-temp', str(directory/'objects')])
    finally:
        os.chdir(previous)
    artifacts = list(directory.glob(NAME+'*.so'))
    require(len(artifacts) == 1 and not torch.cuda.is_initialized(), 'Expected one CPU-only scored route')
    receipt = dict(passed=True, torch=torch.__version__, cuda_initialized=False,
        extension=str(artifacts[0]), extension_sha256=sha_file(artifacts[0]), **proof, at=now())
    atomic_json(directory/'build.json', receipt)
    return receipt


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    proof = verify_source(); directory = Path(directory).resolve()
    receipt = read_json(directory/'build.json'); artifact = Path(receipt['extension']).resolve()
    require(receipt.get('passed') is True and receipt.get('torch') == torch.__version__
        and receipt.get('cuda_initialized') is False and artifact.parent == directory
        and receipt.get('source_sha256') == proof['source_sha256']
        and receipt.get('reference_sha256') == REFERENCE_SHA256
        and receipt.get('extension_sha256') == sha_file(artifact), 'Scored CPU route build identity changed')
    spec = importlib.util.spec_from_file_location(NAME, artifact)
    native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
    return native


class _ScoredMatcher:
    """Borrow the original matcher and weights; add no history/weight storage."""
    def __init__(self, matcher, gate, module, targets):
        self.inner = matcher
        self.routes = {layer: module.ScoredRoute(*gate.layers[layer]) for layer in targets}
        self.last_scores = None
        self.route_calls = 0

    def match(self, *args, **kwargs):
        return self.inner.match(*args, **kwargs)

    def route(self, layer, z, m, a, compose):
        state, ids, finite, scores = self.routes[layer].route(z, m, a, compose)
        self.route_calls += 1; self.last_scores = scores
        return state, ids, finite

    def __getattr__(self, name):
        return getattr(self.inner, name)


def predictor_type(scored_module, metrics=None):
    """Construct once per worker, then use the unchanged parent prediction."""
    from .fine_sim_lru_replay import CausalLocalPredictor, LAYERS

    class ScoredPredictor(CausalLocalPredictor):
        def __init__(self, state, gate, module, provider):
            super().__init__(state, gate, module, provider)
            self._scored = _ScoredMatcher(self.native, gate, scored_module, LAYERS)
            self.native = self._scored
            if metrics is not None:
                metrics['predictor_instances'] += 1

        def predict(self, *args, **kwargs):
            self._scored.last_scores = None
            before = self._scored.route_calls
            try:
                value = super().predict(*args, **kwargs)
                require(self._scored.route_calls == before+1 and self._scored.last_scores is not None,
                        'Every prediction must obtain scores from its one original route')
                scores = self._scored.last_scores.tolist()
                schedule = scheduling_order(value['ids'], scores)
                if metrics is not None:
                    metrics['scored_calls'] += 1
                return dict(value, prediction_scores=scores, schedule_ids=schedule,
                            schedule_score_source='same_native_unsorted_topk_values')
            finally:
                if metrics is not None:
                    metrics['route_calls'] += self._scored.route_calls-before
                self._scored.last_scores = None

    return ScoredPredictor


def _reset_with_exact_mask_reuse(original):
    """The retained reset method, changing only its state-class import."""
    before = 'from .fine_sim_lru_state import FineState'
    after = 'from .prefetch_net_match import OptimizedFineState as FineState'
    text = textwrap.dedent(inspect.getsource(original))
    require(text.count(before) == 1, 'Original stream reset class import changed')
    changed = text.replace(before, after)
    require(changed.replace(after, before) == text, 'Stream reset differs beyond its state class')
    namespace = {}
    exec(compile(changed, '<wildchat_ready_exact_state_import>', 'exec'), original.__globals__, namespace)
    result = namespace[original.__name__]
    # Use the original global namespace, avoiding new copy/reference tables.
    return FunctionType(result.__code__, original.__globals__, original.__name__, original.__defaults__, original.__closure__)


def _sink_with_scores(metrics):
    """Same real CpuSinkRequest delivery, extending only its metadata."""
    def first(self, layer, z):
        result = self.inner.first(layer, z)
        require(result.get('schedule_score_source') == 'same_native_unsorted_topk_values',
                'Background delivery needs scores from this one original route')
        metadata = dict(request_id=self.request_id, decode_step=self.step, target_layer=layer,
                        prediction_scores=result['prediction_scores'], schedule_ids=result['schedule_ids'],
                        schedule_score_source=result['schedule_score_source'])
        self.sink(metadata, result['ids'])
        metrics['sink_deliveries'] += 1
        if self.audit_callback is not None:
            self.audit_callback(self.step, layer, 'first', result)
        return result
    return first


@contextmanager
def installed(scored_module, enabled=True):
    """Enter before creating histories; drain all requests before leaving."""
    require(type(enabled) is bool, 'Expected explicit CPU optimization selection')
    if not enabled:
        yield dict(enabled=False)
        return
    from . import fifo_capacity_core as core
    from . import wildchat_oneahead_replay as history
    from .gamma_async_trial import CpuSinkRequest
    from .prefetch_net_match import OptimizedFineState
    original_reset, original_factory = history.StreamHistory.reset_stream, core._predictor
    original_sink = CpuSinkRequest.first
    require(not getattr(original_reset, '_wildchat_ready_cpu', False), 'CPU optimization scope cannot nest')
    replacement = _reset_with_exact_mask_reuse(original_reset)
    replacement._wildchat_ready_cpu = True
    metrics = dict(enabled=True, identity_mask_capacity_bytes=1088,
        original_query_match_and_route_preserved=True, score_source='same_unsorted_topk',
        historical_values_or_keys_copied=False, CPU_weight_storage_copied=False,
        predictor_instances=0, route_calls=0, scored_calls=0, sink_deliveries=0,
        identity_stats_source='Current history.state.identity_cache_stats(); no retained state copies')
    kind = predictor_type(scored_module, metrics)

    def factory(state, context):
        require(isinstance(state, OptimizedFineState), 'Current StreamHistory must use its exact reusable identity masks')
        return kind(state, *context)

    history.StreamHistory.reset_stream, core._predictor = replacement, factory
    CpuSinkRequest.first = _sink_with_scores(metrics)
    try:
        yield metrics
    finally:
        CpuSinkRequest.first = original_sink
        history.StreamHistory.reset_stream, core._predictor = original_reset, original_factory
