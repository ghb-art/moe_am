"""Lock the grid's retrieval weight from the sealed five-arm WildChat report."""
from __future__ import annotations

import csv
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .history_bank_review import completed_weight_report
from .wildchat_weight_completion import ALL, BLOCK, NEW, ROOT as UPSTREAM, TOTAL, name


def rule():
    return dict(attention_percent=list(ALL), source_requests=TOTAL, source_coarse=1000, source_fine=64,
                source_policy='lru', scope='main', span='layers2_26',
                metrics=['recall_desc', 'exact_desc', 'distance_to_50_asc', 'attention_percent_asc'],
                comparison_precision='unrounded CSV values', same_weight_for_all_capacities=True)


def _rank(rows):
    """Use the upstream class-equal scores. Require one paired observation per weight."""
    by_name = {name(k): k for k in ALL}
    scores = {}
    for row in rows:
        if (row['scope'], row['span']) != ('main', 'layers2_26'):
            continue
        method = row['method']
        if method not in by_name or method in scores:
            raise ValueError(f'Unexpected or duplicated main-panel weight {method}')
        n, valid, cats, events = (int(row[key]) for key in
                                  ('requests', 'valid_requests', 'categories_with_requests', 'events'))
        if n != TOTAL or cats != 8 or not 0 < valid <= n or not 25*valid <= events <= 25*63*valid or events%25:
            raise ValueError(f'Invalid main-panel coverage for {method}')
        recall, exact = float(row['recall']), float(row['exact'])
        if not 0 <= exact <= recall <= 1:
            raise ValueError(f'Invalid main-panel accuracy for {method}')
        scores[method] = dict(attention_percent=by_name[method], method=method, recall=recall, exact=exact,
                              requests=n, valid_requests=valid, categories=cats, events=events)
    if set(scores) != set(by_name):
        raise ValueError('Expected all five distinct weight results')
    if len({(r['events'],r['valid_requests']) for r in scores.values()}) != 1:
        raise ValueError('Five weights do not share the same event and request denominators')
    records = [scores[name(k)] for k in ALL]
    best = min(records, key=lambda r:(-r['recall'], -r['exact'], abs(r['attention_percent']-50), r['attention_percent']))
    return best['attention_percent'], records


def _decision(upstream):
    report_sha = completed_weight_report(upstream)
    if report_sha is None:
        return None
    report = read_json(upstream/'report.json')
    binding = read_json(upstream/'config.json')
    worker_path = upstream/'worker_complete.json'
    worker = read_json(worker_path)
    worker_sha = sha_file(worker_path)
    if (binding != report['binding'] or binding != worker['binding'] or binding['weights'] != list(NEW)
            or binding['original']['arms'] != ['50:50','40:60']
            or read_json(upstream/'gpu_owner.json')['worker_sha256'] != worker_sha
            or worker['stream']['completed'] != TOTAL or worker['stream']['blocks'] != TOTAL//BLOCK):
        raise ValueError('Five-weight report, worker and completed request stream disagree')
    with (upstream/'quality.csv').open(newline='', encoding='utf8') as src:
        percent, scores = _rank(csv.DictReader(src))
    return dict(rule=rule(), attention_percent=percent, moe_percent=100-percent,
                weight=[percent/100,(100-percent)/100], scores=scores, upstream_directory=str(upstream),
                report_sha256=report_sha, quality_sha256=report['files']['quality.csv'],
                upstream_config_sha256=sha_file(upstream/'config.json'), upstream_worker_sha256=worker_sha)


def lock_weight(root, *, upstream=UPSTREAM):
    """A single controller publishes the decision after the upstream report is sealed."""
    path = Path(root)/'weight_choice.json'
    decision = _decision(Path(upstream))
    if path.exists():
        if decision is None or read_json(path) != decision:
            raise ValueError('Previously locked retrieval weight contradicts the source report')
    elif decision is not None:
        atomic_json(path, decision)
    return decision


def read_weight(root, *, upstream=UPSTREAM):
    """Read and verify the controller's lock without publishing it from a worker."""
    path = Path(root)/'weight_choice.json'
    locked = read_json(path)
    if locked != _decision(Path(upstream)) or not isinstance(locked, dict):
        raise ValueError('Invalid retrieval weight lock')
    return locked
