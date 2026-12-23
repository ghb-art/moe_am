"""Select300 sealed Token rows with full lag1..32 support; SVG only."""
import argparse
from contextlib import contextmanager
import csv
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file, BusinessBusy

SOURCE = Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1/report_token_first1000_v1')
ROOT = SOURCE.parent/'report_token_complete300_v1'
EXECUTION = Path('/opt/moe/data/execution/deepseek_temporal_token_complete300_v1')
FONT = Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
COUNT = 300


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 8 << 20:
        raise RuntimeError('Complete300 Token outputs exceed8MiB')
    used = tree_bytes(Path('/opt/moe/data/results'))+tree_bytes(Path('/opt/moe/data/execution'))
    if used+additional > 32 << 30:
        raise RuntimeError('Existing32GiB result allowance reached')
    if shutil.disk_usage(SOURCE).free < (20 << 30)+additional:
        raise RuntimeError('Existing20GiB disk reserve reached')


def worker():
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize
    from .temporal_token_rows import save_csv
    ROOT.mkdir(parents=True, exist_ok=True)
    budget(4 << 20)
    source_pub = read_json(SOURCE/'publication.json')
    if not source_pub.get('passed') or not source_pub.get('no_token_averaging') or source_pub.get('layers_per_valid_cell') != 26:
        raise ValueError('Expected sealed Token-level26layer data')
    for name, expected in source_pub['outputs'].items():
        if sha_file(SOURCE/name) != expected:
            raise ValueError('Source output SHA changed: '+name)
    with (SOURCE/'token_index.csv').open() as stream:
        source_rows = list(csv.DictReader(stream))
    with np.load(SOURCE/'token_lags.npz', allow_pickle=False) as archive:
        values = archive['cosine']
        steps = archive['decode_steps']
        ids = archive['request_ids']
        lags = archive['lags']
    if values.shape != (1000, 2, 32) or lags.tolist() != list(range(1, 33)) or len(source_rows) != 1000:
        raise ValueError('Source Token array shape differs')
    keys = [(r['request_id'], int(r['decode_step'])) for r in source_rows]
    if keys != sorted(keys) or len(set(keys)) != 1000:
        raise ValueError('Original request/decode ordering differs')
    if ids.tolist() != [r['request_id'] for r in source_rows] or steps.tolist() != [int(r['decode_step']) for r in source_rows]:
        raise ValueError('Source array and index disagree')
    eligible = [i for i, t in enumerate(steps) if t >= 33 and np.isfinite(values[i]).all()]
    incomplete = [i for i, t in enumerate(steps) if t >= 33 and not np.isfinite(values[i]).all()]
    selected = eligible[:COUNT]
    if len(selected) != COUNT:
        raise ValueError('Fewer than300 full-supportToken rows; no padding')
    chosen = values[selected].copy()
    if not np.isfinite(chosen).all() or (chosen < 0).any() or (chosen > 1).any():
        raise ValueError('Full-support values do not fit the unchanged0..1 color range')
    if not np.array_equal(chosen, values[selected]):
        raise ValueError('Selecting rows changed source values')
    rows = []
    for j, i in enumerate(selected):
        old = source_rows[i]
        rows.append({'trajectory_id': f'T{j+1:04d}', 'row': j+1,
            'source_trajectory_id': old['trajectory_id'], 'source_row': int(old['row']),
            'request_id': old['request_id'], 'decode_step': int(old['decode_step']),
            'input_token_id': int(old['input_token_id']), 'origin': old['origin']})
    # Check every exported cell against the sealed scalar table, including
    # its full26layer support. This does not run a new cosine calculation.
    old_cells = {}
    chosen_old_ids = {r['source_trajectory_id'] for r in rows}
    with (SOURCE/'token_lags.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['trajectory_id'] in chosen_old_ids:
                old_cells[row['trajectory_id'], row['branch'], int(row['lag'])] = row
    for j, row in enumerate(rows):
        for bi, branch in enumerate(('attention', 'moe')):
            for ki, lag in enumerate(lags):
                old = old_cells[row['source_trajectory_id'], branch, int(lag)]
                if old['reason'] != 'valid' or int(old['valid_layers']) != 26 or float(old['mean_cosine']) != chosen[j, bi, ki]:
                    raise ValueError('Selected cell differs from its sealed source value/support')
    index_path = ROOT/'token_index.csv'
    save_csv(index_path, list(rows[0]), rows)
    cell_path = ROOT/'token_lags.csv'
    save_csv(cell_path, ['trajectory_id', 'source_trajectory_id', 'request_id', 'decode_step',
                         'branch', 'lag', 'mean_cosine', 'valid_layers'],
        ({'trajectory_id': r['trajectory_id'], 'source_trajectory_id': r['source_trajectory_id'],
          'request_id': r['request_id'], 'decode_step': r['decode_step'], 'branch': branch,
          'lag': int(lag), 'mean_cosine': float(chosen[j, bi, ki]), 'valid_layers': 26}
         for j, r in enumerate(rows) for bi, branch in enumerate(('attention', 'moe')) for ki, lag in enumerate(lags)))
    array_path = ROOT/'token_lags.npz'
    np.savez_compressed(array_path, cosine=chosen, lags=lags,
                        request_ids=ids[selected], decode_steps=steps[selected],
                        source_rows=np.asarray(selected)+1)
    font_manager.fontManager.addfont(str(FONT))
    font = font_manager.FontProperties(fname=str(FONT))
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                         'svg.fonttype': 'path'})
    cmap = plt.get_cmap('YlOrRd').copy()
    norm = Normalize(0., 1.)
    fig, axes = plt.subplots(1, 2, figsize=(19, 11), constrained_layout=True)
    for bi, (ax, name) in enumerate(zip(axes, ('注意力输出 a', '专家混合输出 m'))):
        image = ax.imshow(chosen[:, bi], aspect='auto', interpolation='nearest',
                          cmap=cmap, norm=norm, extent=(.5, 32.5, 300.5, .5))
        ax.set_xticks([1, 8, 16, 24, 32])
        ax.set_yticks([1, 50, 100, 150, 200, 250, 300],
                      ['T0001', 'T0050', 'T0100', 'T0150', 'T0200', 'T0250', 'T0300'])
        ax.set(title=name, xlabel='token间隔', ylabel='Token轨迹编号')
        ax.tick_params(axis='x', labelsize=9)
    bar = fig.colorbar(image, ax=list(axes), fraction=.025, pad=.02, ticks=np.linspace(0., 1., 6))
    bar.set_label('余弦相似度（每个Token对26层等权）', fontproperties=font)
    figure = ROOT/'token_lag_heatmaps_300.svg'
    partial = figure.with_suffix('.svg.partial')
    fig.savefig(partial, format='svg', bbox_inches='tight', dpi=180)
    plt.close(fig)
    partial.replace(figure)
    report = ROOT/'summary.md'
    requests = len(set(r['request_id'] for r in rows))
    report.write_text('\n'.join([
        '# 300条完整间隔Token轨迹', '',
        '直接复用已封存的1000Token逐格结果，不重读或重算原始向量，不运行模型。',
        '按原请求ID、decode步递增，筛选decode步≥33且a/m两路所有1–32间隔、全部26层都有效的前300行。',
        f'来源中有{len(eligible)}条完整候选；本次300条来自{requests}个请求。不以相似度大小筛选。',
        '每行一个真实Token，不对Token求平均；每格仍对26个物理MoE层的余弦等权。',
        f'共{chosen.size}个有效格，缺失0；选中值与原NPZ和CSV逐格完全一致。',
        f'首行：{rows[0]}；末行：{rows[-1]}。',
        '新增T编号与原T编号、请求ID、decode位置、输入Token ID的映射见token_index.csv。',
        '配色YlOrRd，a/m共用0–1线性色条；中文黑体；不加总标题；仅SVG。', '',
        '复现：`cd /opt/moe/project && python3 -m moe_am.temporal_complete300`', '']))
    if torch.cuda.is_initialized():
        raise ValueError('Offline figure rendering must not initialize CUDA')
    files = (figure, index_path, cell_path, array_path, report)
    atomic_json(ROOT/'publication.json', {'passed': True, 'at': now(),
        'source_sha256': sha_file(__file__), 'source_publication': str(SOURCE/'publication.json'),
        'source_publication_sha256': sha_file(SOURCE/'publication.json'),
        'source_input_sha256': {n: source_pub['outputs'][n] for n in ('token_index.csv', 'token_lags.csv', 'token_lags.npz')},
        'selection': 'first300 ridlex/decodeascending rows witht>=33 and fulla/m32lag26layer support',
        'rows': COUNT, 'requests': requests, 'eligible_source_rows': len(eligible),
        'incomplete_rows_t33_or_later': len(incomplete), 'first': rows[0], 'last': rows[-1],
        'valid_cells': int(chosen.size), 'missing_cells': 0, 'source_cell_equal': True,
        'actual_cosine_min': float(chosen.min()), 'actual_cosine_max': float(chosen.max()),
        'no_token_averaging': True, 'layers_per_cell': 26, 'lags': lags.tolist(),
        'colormap': 'YlOrRd', 'color_bounds': [0., 1.], 'font': font.get_name(),
        'font_sha256': sha_file(FONT), 'source_values_reused': True,
        'new_cosine_computation': False, 'new_collection': False, 'CUDA_initialized': False,
        'outputs': {p.name: sha_file(p) for p in files}})
    budget()


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    previous = base.ROOT, base.EXECUTION, base.space
    base.ROOT, base.EXECUTION, base.space = ROOT, EXECUTION, budget
    try:
        with base.guarded() as guard:
            yield guard
    finally:
        base.ROOT, base.EXECUTION, base.space = previous


def run():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .temporal_spec import MODEL
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    budget(4 << 20)
    source_hash = sha_file(__file__)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EXECUTION, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            monitor.extra_mounts.append((str(FONT), str(FONT), True))
            (EXECUTION/'mplconfig').mkdir(exist_ok=True)
            argv = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'OPENBLAS_NUM_THREADS=1', 'MPLCONFIGDIR='+str(EXECUTION/'mplconfig'),
                    'python3', '-m', 'moe_am.temporal_complete300', '--worker']
            while True:
                try:
                    attempt = run_cpu_container(monitor, argv, label='temporal-complete300')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if sha_file(__file__) != source_hash:
        raise ValueError('Complete300 code changed during execution')
    atomic_json(ROOT/'release.json', {'passed': True, 'at': now(), 'attempt': str(attempt),
        'publication_sha256': sha_file(ROOT/'publication.json'), 'source_sha256': source_hash})
    print(ROOT/'token_lag_heatmaps_300.svg', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    worker() if args.worker else run()
