"""Keep white0/red1 with calmer beige-brick midcolors and Chinese Heiti."""
import argparse
from contextlib import contextmanager
import csv
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file, BusinessBusy

SOURCE = Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1/report_linear_lags_v1')
ROOT = SOURCE.parent / 'report_linear_lags_beige_brick_v1'
EXECUTION = Path('/opt/moe/data/execution/deepseek_temporal_linear_lags_beige_brick_v1')
FONT = Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 8 << 20:
        raise RuntimeError('Color-only revision exceeds8MiB')
    if tree_bytes(Path('/opt/moe/data/results'))+tree_bytes(Path('/opt/moe/data/execution'))+additional > 32 << 30:
        raise RuntimeError('Existing32GiB result allowance reached')
    if shutil.disk_usage(SOURCE).free < (20 << 30)+additional:
        raise RuntimeError('Existing20GiB disk reserve reached')


def worker():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize, LinearSegmentedColormap, to_hex
    ROOT.mkdir(parents=True, exist_ok=True)
    budget(2 << 20)
    source_publication = read_json(SOURCE/'publication.json')
    table = SOURCE/'request_lags.csv'
    table_sha = sha_file(table)
    if not source_publication.get('passed') or table_sha != source_publication['outputs']['request_lags.csv']:
        raise ValueError('Sealed source values changed')
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    ids = sorted({r['request_id'] for r in rows})
    if len(ids) != 100 or len(rows) != 6400:
        raise ValueError('Expected100requests x2branches x32lags')
    index = {rid: i for i, rid in enumerate(ids)}
    means = np.full((100, 2, 32), np.nan)
    seen = set()
    for row in rows:
        key = index[row['request_id']], ('attention', 'moe').index(row['branch']), int(row['lag'])-1
        if key in seen or not 0 <= key[2] < 32:
            raise ValueError('Duplicate or unexpected source cell')
        seen.add(key)
        means[key] = float(row['mean_cosine'])
    if not np.isfinite(means).all() or means.min() < 0 or means.max() > 1:
        raise ValueError('Actual values do not fit the requested shared0..1 color range')
    font_manager.fontManager.addfont(str(FONT))
    font = font_manager.FontProperties(fname=str(FONT))
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                         'svg.fonttype': 'path'})
    anchors = [(0., '#ffffff'), (1./3., '#dfc3a1'),
               (2./3., '#f46d43'), (1., '#ff0000')]
    cmap = LinearSegmentedColormap.from_list(
        'white_beige_brick_red', anchors, N=1024, gamma=1.)
    cmap.set_bad('#d9d9d9')
    for value, color in anchors:
        if to_hex(cmap(value)) != color:
            raise ValueError('Requestedwhite/beige/brick/red color anchor differs')
    colors = cmap(np.linspace(0., 1., 1024))[:, :3]
    linear_rgb = np.where(colors <= .04045, colors/12.92, ((colors+.055)/1.055)**2.4)
    luminance = linear_rgb @ np.asarray([.2126, .7152, .0722])
    if (np.diff(luminance) > 1e-12).any():
        raise ValueError('Palette brightness reverses toward the high end')
    fig, axes = plt.subplots(1, 2, figsize=(19, 10), constrained_layout=True)
    for bi, (ax, label) in enumerate(zip(axes, ('注意力输出 a', '专家混合输出 m'))):
        image = ax.imshow(np.ma.masked_invalid(means[:, bi]), aspect='auto',
                          interpolation='nearest', cmap=cmap, norm=Normalize(0., 1.),
                          extent=(.5, 32.5, 100.5, .5))
        ax.set_xticks([1, 8, 16, 24, 32])
        ax.set_yticks([1, 20, 40, 60, 80, 100],
                      [ids[i] for i in (0, 19, 39, 59, 79, 99)])
        ax.set(title=label, xlabel='token间隔', ylabel='请求ID')
        ax.tick_params(axis='x', labelsize=9)
    bar = fig.colorbar(image, ax=list(axes), fraction=.025, pad=.02, ticks=np.linspace(0., 1., 6))
    bar.set_label('余弦相似度', fontproperties=font)
    path = ROOT/'request_lag_heatmaps.svg'
    partial = path.with_suffix('.svg.partial')
    fig.savefig(partial, format='svg', bbox_inches='tight')
    plt.close(fig)
    partial.replace(path)
    if sha_file(table) != table_sha:
        raise ValueError('Color-only rendering changed source values')
    atomic_json(ROOT/'publication.json', {'passed': True, 'at': now(),
        'scope': 'presentation only; no statistics or model execution',
        'source_table': str(table), 'source_table_sha256': table_sha,
        'source_publication_sha256': sha_file(SOURCE/'publication.json'),
        'source_sha256': sha_file(__file__), 'values_unchanged': True,
        'color_formula': 'white0, beige1/3, brickorange2/3, purered1; piecewise linear RGB; gamma1',
        'normalization': 'linear0..1', 'relative_luminance_monotone_decreasing': True,
        'color_samples': {str(v): to_hex(cmap(v)) for v in (0., .25, .5, .75, .9, 1.)},
        'font': {'requested': 'Chinese Heiti', 'actual': font.get_name(),
                 'path': str(FONT), 'sha256': sha_file(FONT), 'SVG_text': 'glyph outlines'},
        'x_ticks': [1, 8, 16, 24, 32],
        'y_ticks': [ids[i] for i in (0, 19, 39, 59, 79, 99)],
        'x_label': 'token间隔', 'y_label': '请求ID', 'figure_suptitle': None,
        'format': 'svg_only', 'outputs': {path.name: sha_file(path)}})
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
    budget(2 << 20)
    source_hash = sha_file(__file__)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EXECUTION, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            monitor.extra_mounts.append((str(FONT), str(FONT), True))
            (EXECUTION/'mplconfig').mkdir(exist_ok=True)
            argv = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'OPENBLAS_NUM_THREADS=1', 'MPLCONFIGDIR='+str(EXECUTION/'mplconfig'),
                    'python3', '-m', 'moe_am.temporal_muted_replot', '--worker']
            while True:
                try:
                    attempt = run_cpu_container(monitor, argv, label='temporal-muted-replot')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if sha_file(__file__) != source_hash:
        raise ValueError('Presentation code changed during rendering')
    atomic_json(ROOT/'release.json', {'passed': True, 'at': now(), 'attempt': str(attempt),
        'publication_sha256': sha_file(ROOT/'publication.json'), 'source_sha256': source_hash})
    print(ROOT/'request_lag_heatmaps.svg', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    worker() if args.worker else run()
