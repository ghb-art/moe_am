"""Fresh strict CPU replay for borrowed inputs over the existing50 trajectories.

This adapter reuses the original paired Python/native replay, but the native
factory is the borrowed-input variant. Stronger receipt checks include exact
selected scores and Top-6 order. No model generation, D2H or GPU work is done;
real transport and buffer lifetime still require a separate model smoke.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import json
import math
from pathlib import Path
import time
import traceback
import unittest

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_cpu_borrow_v4/replay')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_borrow_v4')
PARENT = Path('/opt/moe/data/results/deepseek_cpu_cache_v3')
FILES = ('cpu_borrow_replay.py', 'cpu_borrowed_inputs.py', 'cpu_native_replay.py',
         'cpu_native_core.py', 'cpu_native_kernel.cpp', 'cpu_prefetch_core.py',
         'cpu_fused_accounting.py')
TESTS = ('tests.test_cpu_borrow_replay', 'tests.test_cpu_borrowed_inputs',
         'tests.test_cpu_fused_accounting')
LAYERS, STEPS = tuple(range(2, 27)), 64


def source_path(name):
    if name.startswith('tests.'):
        return Path('/opt/moe/project')/(name.replace('.', '/')+'.py')
    return Path(__file__).with_name(name)


def sources():
    return {name: sha_file(source_path(name)) for name in (*FILES, *TESTS)}


def evidence():
    from .cpu_native_live import native_evidence
    config_path, summary_path = PARENT/'run_config.json', PARENT/'report/summary.json'
    config, summary = read_json(config_path), read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('complete') is not True
            or summary.get('trials') != 60 or summary.get('release_groups') != 12
            or summary.get('identity') != config.get('identity')
            or summary.get('config_sha256') != sha_file(config_path)
            or summary.get('native_generation_and_routing_equal') is not True
            or summary.get('cpu_prediction_candidate_fallback_and_ids_equal') is not True):
        raise ValueError('The complete verified v3 campaign is required before borrowed replay')
    for name, expected in config['sources'].items():
        if sha_file(source_path(name)) != expected:
            raise ValueError('Frozen v3 source changed: '+name)
    return {'parent_identity': config['identity'], 'parent_config_sha256': sha_file(config_path),
            'parent_summary_sha256': sha_file(summary_path), 'native': native_evidence(),
            'sources': sources(), 'method': 'original Python CPU reference versus borrowed native CPU',
            'actual_new_replay_required': True, 'gpu_d2h_validated': False}


def event_differences(row, reference):
    """Check saved actual paired outputs, without importing numerical libraries."""
    different = list(row['differences'])
    for name in ('request_id', 'decode_step', 'target_layer'):
        if row.get(name) != reference.get(name):
            different.append('reference_'+name)
    for name in ('candidate', 'fallback_reason', 'raw_candidates', 'valid_candidates'):
        if row.get(name) != reference.get(name):
            different.append('sealed_'+name)
    if (row['state_sha256'] != row['reference_state_sha256']
            or row['reference_state_sha256'] != reference['state_sha256']):
        different.append('bf16_state')
    if row['query_keys_sha256'] != row['reference_query_keys_sha256']:
        different.append('query_keys_sha256')
    error = row['max_query_abs_error']
    if isinstance(error, bool) or not isinstance(error, (int, float)) or not math.isfinite(error) or error != 0:
        different.append('query_keys_exact')
    for name in ('query_valid', 'query_zero'):
        if row[name] != row['reference_'+name]:
            different.append(name)
    score = row['selected_score_abs_error']
    # A winning row necessarily has a finite score; fallback has none. This
    # also rejects the old helper's ambiguous one-None/one-number error field.
    if row['candidate'] is None:
        if score is not None:
            different.append('selected_score')
    elif isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or score != 0:
        different.append('selected_score')
    if (row['top6_order_differs'] is not False or row['predicted_ids'] != row['reference_ids']
            or row['reference_ids'] != reference['predicted_ids']):
        different.append('top6_order')
    if row['truth_ids'] != reference['truth_ids']:
        different.append('native_labels')
    return sorted(set(different))


def audit_rows(rows, reference, rid):
    expected = {(step, layer) for step in range(STEPS) for layer in LAYERS}
    indexed = {(row['decode_step'], row['target_layer']): row for row in rows}
    if (len(rows) != 1600 or set(indexed) != expected or set(reference) != expected
            or any(row['request_id'] != rid for row in rows)):
        raise ValueError('Borrowed replay must preserve the complete1600-event request grid')
    failures = []
    for key, row in indexed.items():
        differences = event_differences(row, reference[key])
        if differences:
            failures.append({'decode_step': key[0], 'target_layer': key[1], 'differences': differences})
    return {'events': len(rows), 'mismatch_events': len(failures),
            'first_mismatch': failures[0] if failures else None,
            'checked': ['query_keys', 'query_valid', 'query_zero', 'selected_score', 'candidate',
                        'fallback_reason', 'raw_candidates', 'valid_candidates', 'bf16_state',
                        'top6_order', 'native_labels'],
            'gpu_d2h_validated': False}


def _rows(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


@contextmanager
def namespace(binding):
    """Reuse existing replay/guard with new source-bound output and strict seals."""
    from . import cpu_native_replay as replay, cpu_fast_pipeline as budget
    from . import gamma_async_accuracy as input_source
    from .cpu_borrowed_inputs import installed

    previous = (replay.OUTPUT, replay.atomic_json, replay._reference, replay._resume,
                input_source._prior, budget.ROOT, budget.EXECUTION)
    old_write, old_reference, old_resume, old_prior = previous[1:5]
    frozen = sources()
    references = {}

    def unchanged():
        if sources() != frozen:
            raise ValueError('Borrowed replay source changed after configuration')

    def reference(rid, key, summary):
        result = old_reference(rid, key, summary)
        references.clear()
        references[rid] = result[0]
        return result

    def prior():
        manifest, evaluation, cpu_events, old_binding = old_prior()
        return manifest, evaluation, cpu_events, {**old_binding, 'borrowed_input_adapter': binding}

    def request_audit(path, rid):
        rows = _rows(path)
        if rid not in references:
            from .gamma_async_accuracy import request_key
            summary = read_json(replay.REFERENCE/'summary.json')
            reference(rid, request_key(rid), summary)
        return audit_rows(rows, references[rid], rid)

    def resume(folder, identity, rid, reference_sha):
        unchanged()
        rows = old_resume(folder, identity, rid, reference_sha)
        if rows is not None:
            receipt = read_json(folder/'complete.json')
            audit = audit_rows(rows, references[rid], rid)
            if receipt.get('passed') is not True or receipt.get('borrowed_exact_audit') != audit or audit['mismatch_events']:
                raise ValueError('Borrowed replay resume lacks a complete fresh exact receipt')
        return rows

    def write(path, value):
        path = Path(path)
        if path.name == 'complete.json' and path.parent.parent == ROOT/'requests':
            unchanged()
            value = dict(value)
            audit = request_audit(path.parent/'events.jsonl.gz', value['request_id'])
            value['borrowed_exact_audit'] = audit
            value['passed'] = value.get('passed') is True and audit['mismatch_events'] == 0
            old_write(path, value)
            if not value['passed']:
                raise ValueError('Borrowed CPU replay differs; failed request evidence retained')
            return
        if path == ROOT/'summary.json':
            unchanged()
            value = dict(value)
            if (value.get('passed') is not True or value.get('requests') != 50 or value.get('events') != 80000
                    or value.get('mismatch_events') != 0 or value.get('max_query_abs_error') != 0
                    or value.get('max_selected_score_abs_error') != 0 or value.get('top6_order_differences') != 0
                    or any(value.get('differences', {}).values()) or len(value.get('request_receipts', {})) != 50):
                raise ValueError('All50 borrowed requests/80000 events must reproduce exactly')
            for rid, expected in value['request_receipts'].items():
                from .gamma_async_accuracy import request_key
                marker = ROOT/'requests'/request_key(rid)/'complete.json'
                receipt = read_json(marker)
                audit = request_audit(marker.parent/'events.jsonl.gz', rid)
                if (sha_file(marker) != expected or receipt.get('passed') is not True
                        or receipt.get('identity') != value['identity']
                        or receipt.get('borrowed_exact_audit') != audit or audit['mismatch_events']
                        or sha_file(marker.parent/'events.jsonl.gz') != receipt.get('events_sha256')):
                    raise ValueError('A fresh borrowed request receipt failed final revalidation')
            value.update(adapter='borrowed_cpu_inputs', gpu_d2h_validated=False,
                         borrowed_exact_audit={'requests': 50, 'events': 80000, 'mismatch_events': 0,
                             'top6_order_differences': 0, 'selected_score_differences': 0},
                         binding_sha256=digest(binding),
                         limitations=['CPU replay only; real D2H and GPU buffer reuse require separate model smoke.',
                                      'Native/original replay CPU-call diagnostics are not real decode or prefetch latency.'])
        old_write(path, value)

    replay.OUTPUT, replay.atomic_json, replay._reference, replay._resume = ROOT, write, reference, resume
    input_source._prior = prior
    budget.ROOT, budget.EXECUTION = ROOT.parent, EXECUTION
    try:
        with installed():
            yield replay
    finally:
        (replay.OUTPUT, replay.atomic_json, replay._reference, replay._resume,
         input_source._prior, budget.ROOT, budget.EXECUTION) = previous


def worker(build_dir, lease_path):
    binding = verified_binding()
    try:
        with namespace(binding) as replay:
            from .cpu_native_core import NativeCpuHistory, NativeCpuRequest
            from .cpu_borrowed_inputs import BorrowedNativeCpuHistory, BorrowedNativeCpuRequest
            if NativeCpuHistory is not BorrowedNativeCpuHistory or NativeCpuRequest is not BorrowedNativeCpuRequest:
                raise RuntimeError('Both actual replay factories must use borrowed CPU inputs')
            return replay.run(build_dir, lease_path)
    except BaseException as error:
        if not (ROOT/'failure.json').exists():
            atomic_json(ROOT/'failure.json', {'passed': False, 'exception': repr(error),
                'traceback': traceback.format_exc(), 'gpu_d2h_validated': False, 'at': now()})
        raise


@contextmanager
def budget_scope():
    from . import cpu_fast_pipeline as budget
    previous = budget.ROOT, budget.EXECUTION
    budget.ROOT, budget.EXECUTION = ROOT.parent, EXECUTION
    try:
        yield budget
    finally:
        budget.ROOT, budget.EXECUTION = previous


def launch_cpu(argv, *, label):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with budget_scope() as budget:
        budget.space(32 << 20)
        with budget.guarded() as guard, guard.GammaBudgetMonitor(output=ROOT.parent, execution=EXECUTION) as monitor:
            configure(monitor, ROOT.parent, MODEL)
            while True:
                try:
                    return run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                        'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                        'python3', '-m', 'moe_am.cpu_borrow_replay', *argv,
                        '--lease', str(monitor.path)], label=label)
                except BusinessBusy:
                    monitor.rearm()


def prepare_worker():
    from .cpu_native_replay import _environment
    _environment()
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Pinned CPU-only borrowed contracts required')
    before, parent = sources(), evidence()
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or sources() != before or evidence() != parent):
        raise ValueError('Borrowed fixed-image CPU contracts failed or changed')
    atomic_json(ROOT.parent/'prepare.json', {'passed': True, 'sources': before,
        'parent_evidence': parent, 'tests': result.testsRun,
        'wall_seconds': time.monotonic()-started, 'cuda_initialized': False, 'at': now()})


def prepare():
    before, parent = sources(), evidence()
    attempt = launch_cpu(['prepare_worker'], label='cpu-borrow-component-contracts')
    proof = read_json(ROOT.parent/'prepare.json')
    if (not proof.get('passed') or proof.get('sources') != before
            or proof.get('parent_evidence') != parent or before != sources() or parent != evidence()):
        raise ValueError('Borrowed component proof changed')
    atomic_json(ROOT.parent/'tests.json', {'passed': True, 'sources': before,
        'parent_evidence': parent, 'tests': proof['tests'], 'attempt': str(attempt),
        'log_sha256': sha_file(attempt/'worker.log'), 'cuda_initialized': False, 'at': now()})


def verified_binding():
    parent = evidence()
    path = ROOT.parent/'tests.json'
    proof = read_json(path)
    if (proof.get('passed') is not True or proof.get('sources') != sources()
            or proof.get('parent_evidence') != parent or proof.get('cuda_initialized') is not False):
        raise ValueError('Current borrowed/fused/replay fixed-image component contracts required')
    return {**parent, 'component_contract_receipt_sha256': sha_file(path)}


def exact_summary(binding):
    summary = read_json(ROOT/'summary.json')
    if (summary.get('passed') is not True or summary.get('binding_sha256') != digest(binding)
            or summary.get('borrowed_exact_audit') != {'requests': 50, 'events': 80000,
                'mismatch_events': 0, 'top6_order_differences': 0, 'selected_score_differences': 0}
            or len(summary.get('request_receipts', {})) != 50):
        raise ValueError('Fresh borrowed CPU replay is incomplete or its sources changed')
    return summary


def completed(binding):
    """Reuse only this adapter's already-sealed full replay, never an old pass."""
    path = ROOT/'release_complete.json'
    if not path.exists():
        return False
    seal = read_json(path)
    summary = exact_summary(binding)
    if (seal.get('passed') is not True or seal.get('binding_sha256') != digest(binding)
            or seal.get('report_sha256') != sha_file(ROOT/'summary.json')):
        raise ValueError('Completed borrowed replay release seal differs')
    attempt = Path(seal['attempt'])
    outer, released = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
    if (outer.get('passed') is not True or outer.get('exit_code') != 0
            or outer.get('GPU') is not False or released.get('released') is not True):
        raise ValueError('Borrowed CPU-only container exit/release proof differs')
    from .gamma_async_accuracy import request_key
    for rid, expected in summary['request_receipts'].items():
        marker = ROOT/'requests'/request_key(rid)/'complete.json'
        receipt = read_json(marker)
        if (sha_file(marker) != expected or receipt.get('passed') is not True
                or receipt.get('identity') != summary['identity']
                or receipt.get('request_id') != rid
                or receipt.get('borrowed_exact_audit', {}).get('mismatch_events') != 0
                or sha_file(marker.parent/'events.jsonl.gz') != receipt.get('events_sha256')):
            raise ValueError('Completed borrowed request evidence changed')
    return True


def run():
    from .cpu_native_core import DEFAULT_BUILD
    parent = evidence()
    path = ROOT.parent/'tests.json'
    proof = read_json(path) if path.exists() else {}
    if (not proof.get('passed') or proof.get('sources') != sources()
            or proof.get('parent_evidence') != parent or proof.get('cuda_initialized') is not False):
        prepare()
    binding = verified_binding()
    if completed(binding):
        return {'passed': True, 'reused_current_borrowed_replay': True,
                'requests': 50, 'events': 80000, 'gpu_d2h_validated': False}
    attempt = launch_cpu(['worker', '--build-dir', str(DEFAULT_BUILD)],
                         label='cpu-borrow-80000-equivalence')
    exact_summary(binding)
    if verified_binding() != binding:
        raise ValueError('Fresh borrowed CPU replay is incomplete or its sources changed')
    atomic_json(ROOT/'release_complete.json', {'passed': True, 'attempt': str(attempt),
        'report_sha256': sha_file(ROOT/'summary.json'), 'binding_sha256': digest(binding),
        'gpu_d2h_validated': False, 'at': now()})


def status():
    receipts = [read_json(path) for path in ROOT.glob('requests/*/complete.json')]
    result = {'phase': 'not_started', 'requests': sum(row.get('passed') is True for row in receipts),
              'failed_request_receipts': sum(row.get('passed') is not True for row in receipts),
              'gpu_d2h_validated': False}
    if (ROOT/'summary.json').exists():
        summary = read_json(ROOT/'summary.json')
        result.update(phase='replayed' if summary.get('passed') else 'failed',
                      events=summary.get('events'), mismatch_events=summary.get('mismatch_events'))
    if (ROOT/'release_complete.json').exists():
        result['phase'] = 'complete'
    return result


if __name__ == '__main__':
    from .cpu_native_core import DEFAULT_BUILD
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'prepare_worker', 'run', 'worker', 'status'))
    parser.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD)
    parser.add_argument('--lease')
    args = parser.parse_args()
    result = worker(args.build_dir, args.lease) if args.command == 'worker' else globals()[args.command]()
    if result is not None:
        print(json.dumps(result, ensure_ascii=False), flush=True)
