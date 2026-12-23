"""Guarded serial real-forward and 80k causal replay validation.

Adds no methods to the frozen workers.  The caller must use the existing GPU
priority controller and bind all scientific source SHA256 values in run_config.
Each method gets its own resume directory; no receipt is issued on differences.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import os
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import budget

ROOT = Path('/opt/moe/data/results/local_single_incremental_serial_v2')
STAGE = 'incremental_serial_validate'
METHODS = ('incremental', 'fused_stage')
SOURCES = frozenset((
    'moe_am/local_single_incremental_serial_validate_v2.py',
    'moe_am/local_single_incremental.py', 'moe_am/local_single_fused_stage.py',
    'moe_am/local_single_final_adapter.py', 'moe_am/local_single_final_kernel.py',
    'moe_am/local_single_fused_adapter.py', 'moe_am/local_single_fused.py',
    'moe_am/local_single_device.py', 'moe_am/local_single_adapter.py',
    'moe_am/local_single_reference.py', 'moe_am/local_single_benchmark.py',
    'moe_am/five_core_live.py', 'moe_am/five_core_evaluation.py',
    'moe_am/five_core_methods.py', 'moe_am/local_single_pipeline.py'))


def validate_job(job):
    root = Path(job.get('output_dir', ''))
    if (job.get('stage') != STAGE or job.get('gpu') is not True or
            not job.get('lease_path') or root.resolve() != ROOT.resolve() or root.is_symlink()):
        raise ValueError('Expected the dedicated guarded incremental serial GPU stage')
    check_lease(job.get('lease_path'))
    budget(64 << 20)
    config = read_json(job['run_config_path'])
    if config.get('identity') != job.get('identity'):
        raise ValueError('Configuration identity mismatch')
    absent = SOURCES - set(config.get('sources', {}))
    if absent:
        raise ValueError('Frozen source inventory missing: ' + ', '.join(sorted(absent)))
    if importlib.util.find_spec('triton') is None:
        raise RuntimeError('Triton is required; no silent fallback')
    return config


@contextlib.contextmanager
def bridge(core, method):
    """Process-local factory only; original globals always restored on error."""
    if method not in METHODS:
        raise ValueError('Unknown validation method')
    from .local_single_final_adapter import FinalHistory
    from .local_single_incremental import IncrementalHistory
    from .local_single_fused_stage import FusedStageHistory
    original = core.METHODS, core._history, core._stage_receipt, core.run_trial
    captured = []
    cache_audits = {}

    def factory(records, gate, requested, lease):
        if requested == 'pure':
            return None
        if requested not in (method, 'device'):
            raise ValueError('Unexpected validation factory request')
        history = FinalHistory(records, gate, layers=core.LAYERS, capacity=64,
                               lease_path=lease, backend='triton')
        return IncrementalHistory(history) if method == 'incremental' else FusedStageHistory(history)

    def collect_receipt(job, outputs, **fields):
        captured.append((list(outputs), fields))
        return dict(fields)

    def audited_trial(*args, **kwargs):
        # Diagnostics only: hash actual full native cache after each root
        # forward. Nothing is inserted into the formal performance path.
        from .five_core_evaluation import _tensor_sha
        model, predictor, row = args[0], args[4], args[5]
        rid = str(row['id'])
        observed = []
        def cache_hook(module, positional, keyword, output):
            cache = getattr(output, 'past_key_values', None)
            layers = getattr(cache, 'layers', None)
            if cache is None or layers is None or len(layers) != 27:
                raise RuntimeError('Native cache geometry differs')
            vectors = []
            for layer in layers:
                keys, values = getattr(layer, 'keys', None), getattr(layer, 'values', None)
                if keys is None or values is None:
                    raise RuntimeError('Native KV cache incomplete')
                vectors.append({'key_shape': list(keys.shape), 'key_dtype': str(keys.dtype),
                    'key_sha256': _tensor_sha(keys), 'value_shape': list(values.shape),
                    'value_dtype': str(values.dtype), 'value_sha256': _tensor_sha(values)})
            observed.append({'length': int(cache.get_seq_length()), 'layers': vectors})
        hook = model.register_forward_hook(cache_hook, with_kwargs=True)
        try:
            result = original[3](*args, **kwargs)
        finally:
            hook.remove()
        if len(observed) != 9 or any(observed[i]['length'] != observed[0]['length'] + i
                                    for i in range(len(observed))):
            raise RuntimeError('Native prefill/decode cache length audit failed')
        if predictor is None:
            if rid in cache_audits:
                raise RuntimeError('Duplicate baseline cache audit')
            cache_audits[rid] = observed
        elif cache_audits.get(rid) != observed:
            raise RuntimeError('Native KV cache differs from pure model')
        return result

    core.METHODS = ('pure', method)
    core.run_trial = audited_trial
    core._history = factory
    core._stage_receipt = collect_receipt
    try:
        yield captured, cache_audits
    finally:
        core.METHODS, core._history, core._stage_receipt, core.run_trial = original


def _check_smoke(report, method):
    rows = [r for r in report.get('rows', []) if r.get('method') == method]
    pure = [r for r in report.get('rows', []) if r.get('method') == 'pure']
    if (report.get('native_token_and_branch_checks_passed') is not True or
            report.get('prediction_differences') or len(rows) != 2 or len(pure) != 2 or
            len({r['request_id'] for r in rows}) != 2 or
            any(r.get('token_ids_equal') is not True for r in rows + pure) or
            any(r.get('event_counts', {}).get('events') != 200 or
                r.get('event_counts', {}).get('mismatches') != 0 for r in rows)):
        raise ValueError('Real-forward smoke coverage or exact behavior failed: ' + method)
    return {'requests': 2, 'events': 400, 'mismatches': 0}


def _check_accuracy(report, method):
    if (report.get('requests') != 50 or report.get('events_including_first_decode') != 80000 or
            report.get('mismatch_events_including_first_decode') != 0 or
            report.get('exact_event_equivalence') is not True):
        raise ValueError('Full causal replay coverage or exact behavior failed: ' + method)
    return {'requests': 50, 'events': 80000, 'mismatches': 0}


def run(job):
    from . import local_single_benchmark as core
    validate_job(job)
    root = ROOT
    cache = root / 'triton_cache'
    if cache.is_symlink():
        raise ValueError('Private Triton cache cannot be a symlink')
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(cache)
    # _inputs verifies the frozen root source/input identity, runtime and all
    # 50 immutable trace hashes; stage is mapped only for its stage allowlist.
    context = core._inputs(dict(job, stage='smoke'))
    outputs, smoke, accuracy = [], {}, {}
    for method in METHODS:
        check_lease(job['lease_path'])
        method_root = root / 'validation' / method
        method_job = dict(job, output_dir=str(method_root))
        with bridge(core, method) as (captured, cache_audits):
            core.smoke(method_job, context)
            if len(captured) != 1:
                raise RuntimeError('Smoke result inventory missing')
            outputs.extend(captured.pop()[0])
            smoke[method] = _check_smoke(read_json(method_root / 'smoke' / 'smoke.json'), method)
            if len(cache_audits) != 2:
                raise RuntimeError('Native cache audit request coverage incomplete')
            cache_path = method_root / 'smoke' / 'native_cache_audit.json'
            atomic_json(cache_path, {'requests': cache_audits, 'scope': 'pure vs prediction prefill and eight decode forwards'})
            outputs.append(cache_path)
            core.accuracy(method_job, context)
            if len(captured) != 1:
                raise RuntimeError('Replay result inventory missing')
            outputs.extend(captured.pop()[0])
            accuracy[method] = _check_accuracy(read_json(method_root / 'accuracy' / 'summary.json'), method)
    check_lease(job['lease_path'])
    budget(1 << 20)
    inventory = {}
    for path in outputs:
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing or unsafe validated output: ' + str(path))
        inventory[str(path.relative_to(root))] = sha_file(path)
    result = {'passed': True, 'stage': STAGE, 'identity': job['identity'],
              'smoke': {**smoke, 'native_checks_passed': True, 'native_kv_cache_bitwise_equal': True}, 'accuracy': accuracy,
              'outputs': inventory, 'completed_at': now(),
              'scope': 'E0 one prediction; real-forward smoke plus 50-request causal trace replay',
              'note': '80k comparison uses immutable LocalFirst reference; smoke verifies native forward.'}
    atomic_json(root / 'receipts' / (STAGE + '.json'), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    job = read_json(args.job)
    try:
        run(job)
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
