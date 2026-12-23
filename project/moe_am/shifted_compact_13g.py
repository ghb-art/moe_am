"""Compare exact compact history with the 13 GB shifted eight-group default."""

import argparse
import fcntl
from functools import lru_cache, partial
from pathlib import Path
import shlex
import shutil
from statistics import fmean
from subprocess import run as process_run
from time import sleep

from paper80_v2.resident import _derive

from . import deepseek_shifted_handoff as handoff
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .paper_wildchat_supervisor import budget as stream_budget


ROOT = handoff.ROOT.with_name('deepseek_group_history_compact_13g_80_v2')
EXECUTION = handoff.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-shifted-compact-13g-80-v2'
ENTRY = 'moe_am.shifted_compact_13g'
LEGACY = 'full_branch'
COMPACT = 'first_layer_fallback'
FORMATS = (LEGACY, COMPACT)
SOURCES = (*handoff.SOURCES, Path(__file__),
           Path(__file__).with_name('shifted_compact_history.py'))
TEST = Path(__file__).parents[1] / 'tests/test_shifted_compact_history.py'
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
publish = handoff.prior.frozen.rebind(handoff.prior.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    old_path = handoff.ROOT / 'config.json'
    old = read_json(old_path)
    checked_outputs(Path(__file__).parent, old['sources'])
    repeat = old['cases']['24g_80']
    layout = old['cases']['13g_1600']
    case = {**repeat, **{k: layout[k] for k in ('layer_slots', 'expert_slots',
                                                'gpu_sample_bytes', 'allocator_bytes')}}
    if case['expert_slots'] != 256 or len(case['ids']) != 80:
        raise ValueError('Expected the fixed 80 requests and the 13 GB layout')
    return dict(old, cases={fmt: case for fmt in FORMATS}, order=list(FORMATS),
                methods=[handoff.DEFAULT_PREFETCH], reference_config_sha256=sha_file(old_path),
                test_sha256=sha_file(TEST), sources={**old['sources'],
                         **{path.name: sha_file(path) for path in SOURCES}})


def summarize_case(row, result, method, predictor, index, smoke):
    from .shifted_compact_history import retained_digest

    item = handoff.summarize(row, result, method)
    item['retained_history_sha256'] = retained_digest(predictor.state)
    if not smoke:
        previous = read_json(handoff.prior.ROOT / 'timing/0' / method / f'{index:03d}.json')
        verify_native(item, previous)
        for field in ('forecast_order_sha256', 'layers', 'input_d2h_bytes'):
            if item[field] != previous[field]:
                raise ValueError(f'Prediction or input changed for {row["id"]}: {field}')
    return item


@lru_cache(maxsize=1)
def worker_entry():
    return _derive(handoff.worker, (
        ('    input_loader = original_inputs if is_24g else main_inputs',
         '    input_loader = original_inputs'),
        ('    from .residual_history_early import fine_digest',
         '    from .shifted_compact_history import (fresh_predictor, load_banks, payload_sizes,\n'
         '                                          retained_digest as fine_digest)'),
        ('            banks = stack.enter_context(load(cfg[\'predictor\'], Path(MODEL_PATH), guard, budget,\n'
         "                                             rows, ('shifted',), check_rank=True))",
         '            source = load(cfg[\'predictor\'], Path(MODEL_PATH), guard, budget,\n'
         "                          rows, ('shifted',), check_rank=True)\n"
         '            banks = stack.enter_context(load_banks(source, case_name))'),
        ('                predictor = prior.trial.shifted.predictor_for(banks[\'shifted\'])',
         "                predictor = fresh_predictor(banks['shifted'])"),
        ('            setup_path = folder/',
         "            setup['history_payload'] = payload_sizes(fresh_predictor(banks['shifted']).state)\n"
         '            setup_path = folder/'),
        ('                item = summarize(row, result, method)',
         '                item = summarize_case(row, result, method, predictor, row_index[rid], smoke)'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, METHODS=(handoff.DEFAULT_PREFETCH,),
       summarize_case=summarize_case)


def read_measurement(fmt, cfg):
    reader = handoff.prior.frozen.rebind(handoff.compiled_rows, ROOT=ROOT)
    rows, receipt = reader(fmt, cfg['cases'][fmt], handoff.DEFAULT_PREFETCH)
    if receipt['peak_sample_bytes'] > cfg['cases'][fmt]['gpu_sample_bytes']:
        raise ValueError('The sampled GPU budget was exceeded')
    setup_name, = (key for key in receipt['files'] if key.endswith('/setup.json'))
    folder = ROOT / fmt / handoff.DEFAULT_PREFETCH
    setup = read_json(folder / setup_name)
    smokes = [read_json(folder / 'smoke' / f'{i:03d}.json')
              for i in range(len(cfg['cases'][fmt]['smoke_ids']))]
    return rows, smokes, setup['history_payload'], receipt['peak_sample_bytes']


def historical_reference():
    """The complete 1,600-request measurement has its own workload and order."""
    path = handoff.ROOT / '13g_1600/report/summary.json'
    if not path.is_file():
        return None
    result = read_json(path)
    if result['requests'] != 1600:
        raise ValueError('The historical report has a different workload')
    return dict(result['means'][handoff.DEFAULT_PREFETCH], recall=result['recall_at_6'],
                exact=result['exact_top6'], sha256=sha_file(path))


def report(cfg):
    from .paper1600_report import paired_system

    base, compact = [read_measurement(fmt, cfg) for fmt in FORMATS]
    for left, right in (*zip(base[1], compact[1], strict=True),
                        *zip(base[0], compact[0], strict=True)):
        verify_native(left, right)
        for field in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
            if left[field] != right[field]:
                raise ValueError(f'The storage change affected {field} for {left["id"]}')
    fields = ('decode_ms_per_token', 'request_ms', 'recall', 'exact',
              'decode_demand_copies', 'decode_prefetch_copies')
    means = {}
    for fmt, (items, _, payload, peak) in zip(FORMATS, (base, compact), strict=True):
        means[fmt] = {k: fmean(row[k] for row in items if row[k] is not None) for k in fields}
        means[fmt].update(payload=payload, peak_sample_bytes=peak)
    paired = {k: paired_system(base[0], compact[0], k, block_size=1)
              for k in ('decode_ms_per_token', 'request_ms')}
    decode = paired['decode_ms_per_token']
    # Use the same supported-improvement rule as the previous handoff study.
    selected = COMPACT if decode['ci_high'] < 0 else LEGACY
    historical = historical_reference()
    folder = ROOT / 'report'
    folder.mkdir(exist_ok=True)
    path = folder / 'summary.json'
    atomic_json(path, dict(means=means, paired=paired, matched_requests=len(base[0]),
                          historical_1600=historical, selected_format=selected,
                          forecast_and_retained_state_equal=True))
    handoff.write_csv(folder / 'timing_by_request.csv', [
        dict(id=row['id'], format=fmt, category=row['category'],
             decode_steps=row['decode_steps'], **{k: row[k] for k in fields})
        for fmt, rows in ((LEGACY, base[0]), (COMPACT, compact[0])) for row in rows
    ])
    lines = ['# 13 GB 新八组粗细库精简对照', '',
             '同序 80 题，旧库和新库各一轮。两组共用 256 槽、384＋LRU64、分组和预取配额。'
             '正式计时关闭逐层探针。预测排序、精简后共同数据和原生输出均逐题核对。', '',
             '| 设计 | Decode ms/Token | 完整请求秒 | Recall@6 | 完整 Top-6 | 历史数据 MB |',
             '|---|---:|---:|---:|---:|---:|']
    for fmt, label in zip(FORMATS, ('旧库', '精简库'), strict=True):
        row = means[fmt]
        mb = sum(row['payload'].values()) / 1e6
        lines.append(f"| {label} | {row['decode_ms_per_token']:.3f} | {row['request_ms']/1e3:.3f} "
                     f"| {row['recall']:.4f}% | {row['exact']:.4f}% | {mb:.3f} |")
    lines += ['', f"配对 decode 差值 {decode['difference']:+.3f} ms/Token，"
              f"95% 区间 [{decode['ci_low']:+.3f}, {decode['ci_high']:+.3f}]。",
              ('采用精简库。' if selected == COMPACT else '保留旧库。')]
    if historical:
        lines += ['', f"13 GB 全流 1,600 题的旧库成绩为 {historical['decode_ms_per_token']:.3f} ms/Token，"
                  f"Recall@6 {historical['recall']:.4f}%。实际选择依据同序 80 题的配对结果。"]
    (folder / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return selected, {str(p.relative_to(ROOT)): sha_file(p) for p in sorted(folder.iterdir())}


def selected_format(root=ROOT):
    """Return the format selected by the completed comparison, or the old format."""
    path = root / 'complete.json'
    if not path.is_file():
        return LEGACY
    receipt = read_json(path)
    if receipt['passed'] is not True or receipt['selected_format'] not in FORMATS:
        raise ValueError('Invalid grouped-history decision')
    summary = root / 'report/summary.json'
    if (sha_file(summary) != receipt['files']['report/summary.json']
            or read_json(summary)['selected_format'] != receipt['selected_format']):
        raise ValueError('The grouped-history decision report changed')
    return receipt['selected_format']


def cpu_check():
    import os
    import unittest
    import torch

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError('The history contracts require a CPU-only worker')
    cfg = read_json(ROOT / 'config.json')
    checked_outputs(Path(__file__).parent, cfg['sources'])
    if sha_file(TEST) != cfg['test_sha256']:
        raise ValueError('The history contracts changed')
    suite = unittest.TestLoader().discover(str(TEST.parent), pattern=TEST.name)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun or torch.cuda.is_initialized():
        raise RuntimeError('Compact history contracts did not complete on CPU')
    atomic_json(ROOT / 'cpu_check.json', dict(passed=True, tests=result.testsRun))


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == handoff.ENTRY else arg
            for arg in handoff.launch()]


def wait_for_previous_run():
    while True:
        state = process_run(['systemctl', 'show', '--value', '-p', 'ActiveState', handoff.UNIT],
                            check=True, capture_output=True, text=True, timeout=5).stdout.strip()
        if state in ('inactive', 'failed'):
            return
        if state not in ('active', 'activating', 'deactivating', 'reloading'):
            raise RuntimeError(f'Cannot identify the previous experiment state: {state}')
        sleep(30)


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, path = configuration(), ROOT / 'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('The compact-history comparison configuration changed')
        complete = ROOT / 'complete.json'
        if complete.is_file():
            checked_outputs(ROOT, read_json(complete)['files'])
            return
        budget(128 << 20)
        atomic_json(path, cfg)
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        for source in (*SOURCES, TEST):
            shutil.copyfile(source, snapshot / source.name)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        files = {}
        try:
            publish('cpu_contracts')
            cpu_proof = ROOT / 'cpu_check.json'
            run_stage('compact-history-cpu', cpu_proof, ['python3', '-B', '-m', ENTRY, 'cpu_check'])
            files[cpu_proof.name] = sha_file(cpu_proof)
            publish('waiting_for_1600', unit=handoff.UNIT)
            wait_for_previous_run()
            for fmt in FORMATS:
                label = 'compact-13g-' + fmt.replace('_', '-')
                publish('waiting_for_idle_gpu', history_format=fmt)
                method = handoff.DEFAULT_PREFETCH
                proof = ROOT / fmt / method / 'measurement.json'
                job = dict(stage=label, arm=method, policy='lru', round=0, trial=fmt, binding=digest(cfg))
                run_stage(label, proof, None, gpu=True, job=job)
                files[str(proof.relative_to(ROOT))] = sha_file(proof)
            selection, results = report(cfg)
            files.update(results)
            checked_outputs(ROOT, files)
            atomic_json(complete, dict(passed=True, config_sha256=sha_file(path),
                                      files=files, selected_format=selection))
            publish('complete', selected_format=selection)
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'cpu_check', 'status', 'default'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        worker_entry()(args.job)
    elif args.action == 'cpu_check':
        cpu_check()
    elif args.action == 'default':
        print(selected_format())
    else:
        for p in (ROOT / 'status.json', *sorted(ROOT.glob('*/*/progress.json'))):
            if p.is_file():
                print(p.read_text())
