"""Compare whole and 4 MiB speculative expert transfers on the sealed 6544 stream."""

import argparse
import json
from pathlib import Path

from paper80_v2.resident import _derive
from . import warm_block_grid as grid
from .cache_followup_live import require
from .cache_followup_queue import PROJECT, checked_outputs
from .common import read_json, sha_file


ENTRY = 'moe_am.warm_block_chunk'
UNIT = 'moe-wildchat-6544-chunk4m-v1'
ROOT = grid.ROOT.with_name('deepseek_wildchat_lru24g_block_6544_chunk4m_v1')
EXECUTION = grid.EXECUTION.with_name(ROOT.name)
OUTPUT = ROOT / 'grid'
CODES = ('whole', 'chunk4m', 'whole_diag', 'chunk4m_diag')
reference = grid.reference
publish = _derive(grid.publish, (), ROOT=ROOT)
budget = _derive(grid.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
read_cell = _derive(grid.read_cell, (), OUTPUT=OUTPUT)


def baseline_config():
    path = grid.ROOT / 'config.json'
    cfg = read_json(path)
    receipt = read_json(grid.ROOT / 'complete.json')
    require(receipt['passed'] and receipt['config_sha256'] == sha_file(path)
            and cfg == grid.configuration(), '6544 reference/configuration changed')
    checked_outputs(grid.ROOT / 'report', receipt['files'])
    return cfg


def sealed_rows(cfg=None):
    path = grid.OUTPUT / '6544' / 'complete.json'
    if cfg is not None:
        require(cfg['baseline_cell_sha256'] == sha_file(path), '6544 reference cell changed')
    _, rows = grid.read_cell('6544', read_json(grid.ROOT / 'config.json'))
    return rows


def configuration():
    cfg = baseline_config()
    sealed_rows()
    files = sorted((PROJECT / 'moe_am').glob('warm_block_chunk*.py'))
    tests = sorted((PROJECT / 'tests').glob('test_warm_block_chunk*.py'))
    sources = {str(path.relative_to(PROJECT)): sha_file(path) for path in files + tests}
    return dict(cfg, plans={code: [6, 5, 4, 4] for code in CODES},
                run_order=['chunk4m', 'whole', 'whole_diag', 'chunk4m_diag'],
                arms={code: code for code in CODES},
                sources={**cfg['sources'], **sources}, chunk_bytes=4 << 20,
                baseline_cell_sha256=sha_file(grid.OUTPUT / '6544' / 'complete.json'),
                scope='Current whole versus Gate-aware chunked future prefetch. Same 80 requests per '
                      'arm, one timed pass each, separate 80-request diagnostic passes.',
                timed_arms=list(CODES[:2]), diagnostic_arms=list(CODES[2:]))


def report(cfg):
    from .warm_block_chunk_report import report as build_report
    reference_rows = sealed_rows(cfg)
    fields = (*grid.rolling.NATIVE, 'prediction_sha256')
    for code in CODES:
        _, rows = read_cell(code, cfg)
        require(all(all(a[key] == b[key] for key in fields)
                    for a, b in zip(reference_rows, rows, strict=True)),
                f'{code}: native output, order or prediction differs from sealed 6544')
    return build_report(cfg)


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else
            ENTRY if arg == 'moe_am.warm_block_grid' else arg for arg in grid.launch_command()]


run = _derive(grid.run, (
    ('moe_am.warm_block_grid_live', ENTRY),
    ('tests.test_warm_block_grid', 'tests.test_warm_block_chunk'),
    ('python3 -B -m moe_am.warm_block_grid status', f'python3 -B -m {ENTRY} status'),
), ROOT=ROOT, EXECUTION=EXECUTION, OUTPUT=OUTPUT, configuration=configuration, report=report,
    publish=publish, budget=budget, launch_command=launch_command)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        from .warm_block_chunk_live import worker
        if args.job is None:
            parser.error('worker requires --job')
        worker(args.job)
    else:
        path = ROOT / 'status.json'
        status = read_json(path) if path.exists() else {'phase': 'not_started'}
        if (OUTPUT / 'progress.json').exists():
            status['progress'] = read_json(OUTPUT / 'progress.json')
        print(json.dumps(status, indent=2, ensure_ascii=False))
