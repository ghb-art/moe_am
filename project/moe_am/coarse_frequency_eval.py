"""Read-only trace-reference bank loader and held-out CPU replay adapter.

No selection, experiments, or tensor allocation are performed at import time.
Each replay uses one bank in a separate process; old scientific outputs remain
immutable.  The caller must provide the existing resource lease.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import shutil
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from . import coarse_maxdiv_eval as stats
from . import wildchat_oneahead_replay as replay

ROOT = Path('/opt/moe/data/results/deepseek_coarse_frequency_v1')
VALIDATION = ROOT / 'validation'
SOURCE_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
SOURCE_MANIFEST = SOURCE_ROOT / 'collection/build/trace_manifest_0800.json'
TRACE_ROOT = SOURCE_ROOT / 'collection/build/traces'
BASE_BANK = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1/bank')
ROW_BYTES = 225_817
MAX_ROWS = 2500
MAX_PAYLOAD = 600_000_000
FREE_RESERVE = 20 << 30
GLOBAL_LIMIT = 36 << 30


def _space_guard():
    """Check existing authorized global result and disk limits; do not delete."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    data = ROOT.parent
    if shutil.disk_usage(data).free < FREE_RESERVE:
        raise OSError('The 20 GiB disk reserve has been reached')
    if tree_bytes(data) + tree_bytes(Path('/opt/moe/data/execution')) > GLOBAL_LIMIT:
        raise OSError('The 36 GiB result and execution budget has been reached')


def _fast_guard(lease):
    """Check the live business lease on every source/processing callback."""
    check_lease(lease)


def _capacity_guard(lease):
    """Check both the lease and capacity at request/publication boundaries."""
    _fast_guard(lease)
    _space_guard()


def _publish_checked(path, writer, lease):
    """Check limits before and after each newly published artifact."""
    _capacity_guard(lease)
    writer(path)
    _capacity_guard(lease)


def validate_selection(selection, source, *, source_sha, trace_root=TRACE_ROOT):
    """Bind a variable-length coordinate index to the immutable source split."""
    if (selection.get('passed') is not True
            or selection.get('model_revision') != replay.MODEL_REVISION
            or selection.get('source_manifest_sha256') != source_sha
            or source.get('passed') is not True
            or source.get('model_revision') != replay.MODEL_REVISION
            or source.get('kind') != 'build'):
        raise ValueError('Selection/source split, model revision, or source SHA differs')
    items = source.get('traces')
    if not isinstance(items, list) or source.get('request_count') != len(items):
        raise ValueError('Invalid source manifest trace list')
    sources = {item['id']: item for item in items}
    if len(sources) != len(items):
        raise ValueError('Duplicate source request IDs')
    rows = selection.get('representatives')
    if (not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS
            or selection.get('selected_count') != len(rows)
            or len(rows) * ROW_BYTES > MAX_PAYLOAD):
        raise ValueError('Invalid selected count or authorized payload limit')
    root = Path(trace_root).resolve(strict=True)
    seen, result = set(), []
    fields = ('category', 'document_group', 'trace_path', 'trace_sha256')
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Invalid representative')
        rid, step = row.get('request_id'), row.get('decode_step')
        item = sources.get(rid)
        if (not isinstance(rid, str) or not rid or type(step) is not int or step < 1
                or item is None or step >= item['n_decode'] or (rid, step) in seen):
            raise ValueError('Invalid, duplicate, or out-of-range coordinate')
        if any(not row.get(name) or row[name] != item.get(name) for name in fields):
            raise ValueError('Representative provenance differs from source manifest')
        path = Path(row['trace_path'])
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError('Representative trace must be a regular source-archive file')
        seen.add((rid, step))
        result.append({name: row[name] for name in ('request_id', 'decode_step', *fields)})
    return sorted(result, key=lambda row: (row['request_id'], row['decode_step']))


def load_reference_bank(selection_path, source_manifest=SOURCE_MANIFEST, *, guard=lambda: None):
    """Load BF16 bit-pattern values and FP32 keys from hashed source traces."""
    from .wildchat_bank import _selected_arrays
    from .fine_sim_lru_replay import as_numpy_bank
    from .coarse_2500_bank import _check_arrays
    guard()
    selection_path, source_manifest = Path(selection_path), Path(source_manifest)
    if selection_path.is_symlink() or source_manifest.is_symlink():
        raise ValueError('Selection and source manifest must not be symlinks')
    if source_manifest.resolve(strict=True) != SOURCE_MANIFEST.resolve(strict=True):
        raise ValueError('Only the existing 800-request build split is authorized')
    selection_sha, source_sha = sha_file(selection_path), sha_file(source_manifest)
    rows = validate_selection(read_json(selection_path), read_json(source_manifest), source_sha=source_sha)
    ordered, tensor_arrays = _selected_arrays(rows, guard=guard)
    if ordered != rows:
        raise ValueError('Unexpected canonical order while materializing')
    arrays = as_numpy_bank(tensor_arrays)
    payload = _check_arrays(arrays, len(rows))
    if payload != len(rows) * ROW_BYTES or payload > MAX_PAYLOAD:
        raise ValueError('Unexpected payload bytes')
    guard()
    return arrays, rows, {'records': len(rows), 'payload_bytes': payload,
                         'selection_path': str(selection_path.resolve()),
                         'selection_sha256': selection_sha, 'source_manifest_sha256': source_sha,
                         'source_trace_count': len({r['trace_path'] for r in rows}),
                         'self_contained': False}


class VariableStreamHistory(replay.StreamHistory):
    """The frozen causal implementation with only the coarse-size check changed."""
    def __init__(self, arrays, coordinates, context, *, arm, lease):
        from .fifo_capacity_core import _bank_arrays
        replay.require(arm in replay.ARMS, 'Unknown original FIFO mode')
        replay.require(1 <= len(coordinates) <= MAX_ROWS, 'Expected 1..2500 coarse rows')
        self.arrays, self.coordinates, self.context = _bank_arrays(arrays), tuple(coordinates), context
        self.arm, self.lease = arm, lease
        self.coarse_ids = frozenset(str(c['request_id']) for c in coordinates)
        self._request = None
        self.reset_stream()


def _destination(output):
    p = Path(output).resolve()
    if not p.is_relative_to(VALIDATION.resolve()) or p == VALIDATION.resolve():
        raise ValueError('Output must be a new subdirectory of the independent validation root')
    if p.exists():
        raise FileExistsError('Preserve existing validation output')
    return p


def run(bank, mode, output, lease, *, selection_path=None, source_manifest=SOURCE_MANIFEST):
    """Run one bank and mode on the same captured 80 requests, CPU only."""
    import torch
    from . import wildchat_oneahead_bench as experiment
    from .wildchat_oneahead_evaluate import _inputs
    from .coarse_replay import context
    from .prefetch_residual_native import load as load_residual
    from .wildchat_bank import memory_snapshot
    if bank not in ('baseline', 'candidate') or mode not in replay.ARMS:
        raise ValueError('Unknown bank or mode')
    output = _destination(output)
    if torch.__version__ != '2.11.0+cu130' or torch.get_num_threads() != 1 or torch.cuda.is_initialized():
        raise ValueError('Run the fixed one-thread CPU-only environment')
    guard = lambda: _fast_guard(lease)
    _capacity_guard(lease)
    started = time.monotonic()
    rows, inputs, _, manifest_path = _inputs(experiment)
    categories = tuple(experiment.CATEGORIES)
    if len(rows) != 80 or Counter(r['category'] for r in rows) != Counter({x: 10 for x in categories}):
        raise ValueError('The reviewed 80-request split changed')
    if bank == 'baseline':
        if selection_path is not None:
            raise ValueError('Baseline uses the sealed 2500-row bank')
        from .coarse_2500_adapter import load_bank
        arrays, coordinates, bank_audit = load_bank(BASE_BANK, guard=guard)
    else:
        if selection_path is None:
            raise ValueError('Candidate requires a selection index')
        arrays, coordinates, bank_audit = load_reference_bank(selection_path, source_manifest, guard=guard)
    _capacity_guard(lease)
    stats.validate_disjoint(coordinates, rows)
    ctx, residual = context(experiment.MODEL), load_residual()
    history = VariableStreamHistory(arrays, coordinates, ctx, arm=mode, lease=lease)
    history._wildchat_residual_module = residual
    audit_history = VariableStreamHistory(arrays, coordinates, ctx, arm='coarse_only', lease=lease)
    audit_history._wildchat_residual_module = residual
    audits = []
    for row in rows[:2]:
        guard()
        raw = replay.load_request(row, stats.CAPTURE/'collection')
        check = replay.audit_coarse_reference(audit_history, row, raw, max_steps=2, lease=lease)
        if not check['passed']:
            raise ValueError('Independent matching reference audit failed')
        audits.append({'request_id': row['id'], **check})
        del raw
    if not sum(a['audited_events'] for a in audits):
        raise ValueError('Reference audit did not cover any real prediction events')
    del audit_history
    history.reset_stream()
    output.mkdir(parents=True, exist_ok=False)
    layers, requests = [], []
    for row in rows:
        _capacity_guard(lease)
        data = replay.load_request(row, stats.CAPTURE/'collection')
        result = replay.replay(history, row, data, audit=False, lease=lease)
        one_layer, one_request = stats.summarize_events(result['events'], row, mode=mode, bank=bank)
        layers.extend(one_layer)
        requests.extend(one_request)
        del data, result
    _publish_checked(output/'by_request_layer.csv', lambda path: stats._write_csv(path, layers), lease)
    _publish_checked(output/'by_request.csv', lambda path: stats._write_csv(path, requests), lease)
    _publish_checked(output/'summary.csv',
                     lambda path: stats._write_csv(path, stats.summarize_requests(requests, categories)), lease)
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU replay unexpectedly initialized CUDA')
    receipt = dict(passed=True, bank=bank, mode=mode, coarse_records=len(coordinates),
        bank_audit=bank_audit, n_requests=80, ordered_ids=[r['id'] for r in rows],
        source_capture_sha256=sha_file(manifest_path), source_inputs_sha256=inputs['sha256'],
        source_review_sha256=inputs['review_sha256'], model_revision=replay.MODEL_REVISION,
        output_sha256={n:sha_file(output/n) for n in ('by_request_layer.csv','by_request.csv','summary.csv')},
        independent_coarse_reference_audits=audits, main_excludes_decode0=True,
        cpu_only=True, cuda_initialized=False, memory=memory_snapshot(),
        elapsed_seconds=time.monotonic()-started, at=now())
    _publish_checked(output/'complete.json', lambda path: atomic_json(path, receipt), lease)
    return receipt


def _read_completed(folder):
    folder = Path(folder).resolve(strict=True)
    if not folder.is_relative_to(VALIDATION.resolve()):
        raise ValueError('Comparison input outside independent root')
    complete = read_json(folder/'complete.json')
    if complete.get('passed') is not True or complete.get('n_requests') != 80:
        raise ValueError('Comparison requires a complete replay')
    for name, expected in complete['output_sha256'].items():
        if sha_file(folder/name) != expected:
            raise ValueError('Replay output changed: ' + name)
    with (folder/'by_request.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for name in ('n_events', 'valid_layers', 'similarity_events'):
            row[name] = int(row[name])
        for name in (*stats.METRICS, 'fine_selected_rate'):
            row[name] = None if row[name] == '' else float(row[name])
    return complete, rows


def compare(baseline_folder, candidate_folder, output, lease):
    """Publish category-stratified paired request-bootstrap effects."""
    from .wildchat_spec import CATEGORIES
    _capacity_guard(lease)
    old, a = _read_completed(baseline_folder)
    new, b = _read_completed(candidate_folder)
    if (old['bank'] != 'baseline' or new['bank'] != 'candidate'
            or old['coarse_records'] != 2500 or old['mode'] != new['mode']
            or old['ordered_ids'] != new['ordered_ids']
            or any(old[k] != new[k] for k in ('source_capture_sha256', 'source_inputs_sha256',
                                              'source_review_sha256', 'model_revision'))):
        raise ValueError('The compared streams differ in source, order, or mode')
    output = _destination(output)
    result = stats.compare_requests(a, b, tuple(CATEGORIES), draws=2000, seed=17)
    output.mkdir(parents=True, exist_ok=False)
    _publish_checked(output/'paired_comparison.csv', lambda path: stats._write_csv(path, result), lease)
    receipt = dict(passed=True, mode=old['mode'], baseline_records=old['coarse_records'],
        candidate_records=new['coarse_records'], bootstrap='2000 request-level, stratified by category',
        baseline_complete_sha256=sha_file(Path(baseline_folder)/'complete.json'),
        candidate_complete_sha256=sha_file(Path(candidate_folder)/'complete.json'),
        comparison_sha256=sha_file(output/'paired_comparison.csv'), rows=result, at=now())
    _publish_checked(output/'complete.json', lambda path: atomic_json(path, receipt), lease)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    execute = sub.add_parser('replay')
    execute.add_argument('--bank', choices=('baseline', 'candidate'), required=True)
    execute.add_argument('--mode', choices=replay.ARMS, required=True)
    execute.add_argument('--selection', type=Path)
    execute.add_argument('--source-manifest', type=Path, default=SOURCE_MANIFEST)
    execute.add_argument('--output', type=Path, required=True)
    execute.add_argument('--lease', type=Path, required=True)
    paired = sub.add_parser('compare')
    paired.add_argument('--baseline', type=Path, required=True)
    paired.add_argument('--candidate', type=Path, required=True)
    paired.add_argument('--output', type=Path, required=True)
    paired.add_argument('--lease', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'replay':
        result = run(args.bank, args.mode, args.output, args.lease,
                     selection_path=args.selection, source_manifest=args.source_manifest)
    else:
        result = compare(args.baseline, args.candidate, args.output, args.lease)
    print('passed:', result['passed'], flush=True)


if __name__ == '__main__':
    main()
