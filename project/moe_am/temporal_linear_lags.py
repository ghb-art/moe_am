"""SVG-only request heatmaps for every integer lag, from existing raw traces."""
import argparse
from contextlib import contextmanager
import csv
import math
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file, BusinessBusy

SOURCE = Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
ROOT = SOURCE / 'report_linear_lags_v1'
EXECUTION = Path('/opt/moe/data/execution/deepseek_temporal_linear_lags_v1')
FONT = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
LAGS = tuple(range(1, 33))
LAYERS = tuple(range(1, 27))
BRANCHES = ('attention', 'moe')


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if tree_bytes(ROOT) + tree_bytes(EXECUTION) + additional > 16 << 20:
        raise RuntimeError('Linear-lag outputs exceed16MiB')
    used = tree_bytes(Path('/opt/moe/data/results')) + tree_bytes(Path('/opt/moe/data/execution'))
    if used + additional > 32 << 30:
        raise RuntimeError('Existing32GiB result allowance reached')
    if shutil.disk_usage(SOURCE).free < (20 << 30) + additional:
        raise RuntimeError('Existing20GiB disk reserve reached')


def save_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(means):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize
    font_manager.fontManager.addfont(str(FONT))
    font = font_manager.FontProperties(fname=str(FONT))
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                         'svg.fonttype': 'path'})
    cmap = plt.get_cmap('RdYlBu_r').copy()
    cmap.set_bad('#d9d9d9')
    low = min(0., math.floor(float(np.nanmin(means)) * 10) / 10)
    norm = Normalize(vmin=low, vmax=1.)
    fig, axes = plt.subplots(1, 2, figsize=(19, 10), constrained_layout=True)
    for bi, (ax, label) in enumerate(zip(axes, ('Attention 输出 a', 'MoE 输出 m'))):
        image = ax.imshow(np.ma.masked_invalid(means[:, bi]), aspect='auto',
                          interpolation='nearest', cmap=cmap, norm=norm,
                          extent=(.5, 32.5, 100.5, .5))
        ax.set_xticks(LAGS)
        ax.set_yticks([1, 20, 40, 60, 80, 100],
                      ['R001', 'R020', 'R040', 'R060', 'R080', 'R100'])
        ax.set(title=label + ' · 原始共同位置', xlabel='Token 间隔 k（1–32，等距整数）',
               ylabel='请求（按原始 ID 排序）')
        ax.tick_params(axis='x', labelsize=9)
    bar = fig.colorbar(image, ax=list(axes), fraction=.025, pad=.02)
    bar.set_label('原始输出余弦相似度（请求内对1–26层等权）', fontproperties=font)
    fig.suptitle('DeepSeek-V2-Lite / GSM8K / 100 请求\n'
                 '全部间隔使用相同当前位置 t=33–63；灰色：无有效配对',
                 fontproperties=font, fontsize=15)
    path = ROOT / 'request_lag_heatmaps.svg'
    partial = path.with_suffix('.svg.partial')
    fig.savefig(partial, format='svg', bbox_inches='tight')
    plt.close(fig)
    partial.replace(path)
    return path, [low, 1.]


def worker():
    import numpy as np
    import torch
    from .temporal_stats import (validate_manifest, load_request, _fp32,
                                 temporal_pairs, available_mean)
    ROOT.mkdir(parents=True, exist_ok=True)
    budget(8 << 20)
    manifest_path = SOURCE / 'trace_manifest.json'
    seal = read_json(SOURCE / 'analysis_complete.json')
    if sha_file(manifest_path) != seal['manifest_sha256']:
        raise ValueError('Original source manifest changed')
    _, traces = validate_manifest(manifest_path)
    baseline = SOURCE / 'tables/request_curves.csv'
    if sha_file(baseline) != seal['outputs']['request_curves.csv']:
        raise ValueError('Original baseline statistics changed')
    with baseline.open() as stream:
        old = list(csv.DictReader(stream))
    means = np.full((100, 2, 26, 32), np.nan)
    counts = np.zeros((100, 2, 26), np.int64)
    scalar_error = 0.
    vector_invalid = {'zero_vectors': 0, 'nonfinite_vectors': 0}
    ids = []
    for ri, item in enumerate(traces):
        raw, steps, _ = load_request(item)
        ids.append(str(item['id']))
        for bi, field in enumerate(('a', 'ffn')):
            for li, layer in enumerate(LAYERS):
                vectors = _fp32(raw[field][:, layer])
                result = temporal_pairs(vectors, steps, LAGS)
                common = result['common']
                counts[ri, bi, li] = int(common.sum())
                if counts[ri, bi, li]:
                    means[ri, bi, li] = result['cosine'][:, common].mean(axis=1)
                for reason in vector_invalid:
                    vector_invalid[reason] += result[reason]
                if ri == 0 and layer in (2, 12, 25):
                    by_step = {int(t): j for j, t in enumerate(steps)}
                    for lag in (1, 3, 17, 32):
                        for t in (33, 48, 63):
                            if not common[t]:
                                continue
                            x = vectors[by_step[t]].tolist()
                            y = vectors[by_step[t-lag]].tolist()
                            exact = math.fsum(a*b for a, b in zip(x, y)) / math.sqrt(
                                math.fsum(a*a for a in x) * math.fsum(b*b for b in y))
                            scalar_error = max(scalar_error, abs(exact-result['cosine'][lag-1, t]))
        atomic_json(ROOT / 'progress.json', {'at': now(), 'requests': ri+1, 'total': 100})
        if (ri+1) % 10 == 0:
            budget()
            print(f'computed {ri+1}/100 existing requests', flush=True)
    request_means, valid_layers = available_mean(means, axis=2)
    index = {rid: i for i, rid in enumerate(ids)}
    old_error = 0.
    compared = 0
    for row in old:
        ri = index[row['request_id']]
        bi = BRANCHES.index(row['branch'])
        ki = int(row['lag'])-1
        value = (request_means[ri, bi, ki] if row['scope'] == 'all_layers'
                 else means[ri, bi, LAYERS.index(int(row['layer'])), ki])
        if row['mean_cosine']:
            old_error = max(old_error, abs(float(row['mean_cosine'])-value))
            compared += 1
        elif np.isfinite(value):
            raise ValueError('Old missing statistic became finite')
    if old_error > 1e-12 or scalar_error > 1e-12:
        raise ValueError('Original-lag or independent scalar cross-check failed')
    rows = [{'display_id': f'R{ri+1:03d}', 'request_id': rid,
             'branch': branch, 'lag': k, 'mean_cosine': float(request_means[ri, bi, k-1]),
             'valid_layers': int(valid_layers[ri, bi, k-1]),
             'common_current_positions_min': int(counts[ri, bi].min()),
             'common_current_positions_max': int(counts[ri, bi].max())}
            for ri, rid in enumerate(ids) for bi, branch in enumerate(BRANCHES) for k in LAGS]
    table = ROOT / 'request_lags.csv'
    save_csv(table, rows)
    array_path = ROOT / 'by_layer.npz'
    np.savez_compressed(array_path, request_ids=np.asarray(ids), mean_cosine=means,
                        common_positions=counts, lags=np.asarray(LAGS), layers=np.asarray(LAYERS))
    figure, bounds = draw(request_means)
    if torch.cuda.is_initialized():
        raise ValueError('This offline plotting job must not initialize CUDA')
    atomic_json(ROOT / 'publication.json', {'passed': True, 'at': now(),
        'source_manifest_sha256': sha_file(manifest_path), 'source_sha256': sha_file(__file__),
        'format': 'svg_only', 'requests': 100, 'layers': list(LAYERS), 'lags': list(LAGS),
        'common_current_positions': 't=33..63; endpoints exclude decode0; all32lags valid',
        'request_sort': 'lexicographic original request ID', 'color_bounds': bounds,
        'baseline_comparisons': compared, 'baseline_max_abs_error': old_error,
        'independent_scalar_max_abs_error': scalar_error, 'invalid_vectors': vector_invalid,
        'common_positions_min': int(counts.min()), 'common_positions_max': int(counts.max()),
        'valid_pairs': int(counts.sum()*32), 'new_generation': False, 'CUDA_initialized': False,
        'outputs': {p.name: sha_file(p) for p in (table, array_path, figure)}})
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
    budget(8 << 20)
    source_hash = sha_file(__file__)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EXECUTION, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            monitor.extra_mounts.append((str(FONT), str(FONT), True))
            (EXECUTION / 'mplconfig').mkdir(exist_ok=True)
            argv = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'OPENBLAS_NUM_THREADS=1', 'MPLCONFIGDIR='+str(EXECUTION/'mplconfig'),
                    'python3', '-m', 'moe_am.temporal_linear_lags', '--worker']
            while True:
                try:
                    attempt = run_cpu_container(monitor, argv, label='temporal-linear-lags')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if sha_file(__file__) != source_hash:
        raise ValueError('Rendering code changed during execution')
    atomic_json(ROOT / 'release.json', {'passed': True, 'at': now(),
        'attempt': str(attempt), 'publication_sha256': sha_file(ROOT/'publication.json'),
        'source_sha256': source_hash})
    print(ROOT / 'request_lag_heatmaps.svg', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    worker() if args.worker else run()
