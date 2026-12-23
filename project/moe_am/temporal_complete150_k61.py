"""150 complete real Token rows, integer lags1..61, without Token averaging."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file, BusinessBusy

SOURCE = Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
ROOT = SOURCE/'report_token_complete150_k61_v1'
EXECUTION = Path('/opt/moe/data/execution/deepseek_temporal_token_complete150_k61_v1')
FONT = Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
LAGS = tuple(range(1, 62))
COUNT = 150


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 8 << 20:
        raise RuntimeError('Complete150/k61 outputs exceed8MiB')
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
    from . import temporal_stats as stats
    from .temporal_token_rows import save_csv
    ROOT.mkdir(parents=True, exist_ok=True)
    budget(4 << 20)
    seal = read_json(SOURCE/'analysis_complete.json')
    manifest_path = SOURCE/'trace_manifest.json'
    if sha_file(manifest_path) != seal['manifest_sha256'] or sha_file(stats.__file__) != seal['analysis_source_sha256']:
        raise ValueError('Frozen original source identity changed')
    _, traces = stats.validate_manifest(manifest_path)
    rows, arrays, sources, skipped = [], [], [], []
    reference_error = scalar_error = 0.
    reference_checks = scalar_checks = 0
    reference_lags = (1, 11, 21, 31, 41, 51, 61)
    for ri, item in enumerate(traces):
        raw, steps, _ = stats.load_request(item)
        by_step = {int(t): i for i, t in enumerate(steps)}
        targets = [int(t) for t in steps if t >= 62]
        if not targets:
            continue
        sources.append({k: item[k] for k in ('id', 'trace_path', 'trace_sha256',
                                            'metadata_path', 'metadata_sha256')})
        input_ids, _ = stats._tensor(item['trace_path'], 'input_token_ids')
        per_layer = np.full((len(targets), 2, 26, 61), np.nan)
        for bi, field in enumerate(('a', 'ffn')):
            for li, layer in enumerate(range(1, 27)):
                x = stats._fp32(raw[field][:, layer])
                with np.errstate(invalid='ignore', over='ignore'):
                    norms = np.sqrt(np.einsum('ij,ij->i', x, x, dtype=np.float64, optimize=False))
                good = np.isfinite(x).all(axis=1) & np.isfinite(norms) & (norms > 0)
                for ci, t in enumerate(targets):
                    ti = by_step[t]
                    if not good[ti] or any(t-k < 1 or t-k not in by_step for k in LAGS):
                        continue
                    past = np.asarray([by_step[t-k] for k in LAGS])
                    valid = good[past]
                    with np.errstate(invalid='ignore', divide='ignore'):
                        dot = np.einsum('ij,j->i', x[past], x[ti], dtype=np.float64, optimize=False)
                        cos = dot/(norms[past]*norms[ti])
                    valid &= np.isfinite(cos)
                    per_layer[ci, bi, li, valid] = cos[valid]
                if ri in (0, 24, 49, 74) and layer in (2, 12, 25):
                    ref = stats.temporal_pairs(x, steps, reference_lags)
                    for ci, t in enumerate(targets):
                        for ki, k in enumerate(reference_lags):
                            actual = per_layer[ci, bi, li, k-1]
                            expected = ref['cosine'][ki, t]
                            if np.isfinite(actual) != np.isfinite(expected):
                                raise ValueError('Original cosine validity disagrees')
                            if np.isfinite(actual):
                                reference_error = max(reference_error, abs(actual-expected))
                                reference_checks += 1
                        if ri in (0, 74):
                            for k in (1, 31, 61):
                                actual = per_layer[ci, bi, li, k-1]
                                if not np.isfinite(actual):
                                    continue
                                a = x[by_step[t]].tolist()
                                b = x[by_step[t-k]].tolist()
                                exact = math.fsum(u*v for u, v in zip(a, b))/math.sqrt(
                                    math.fsum(u*u for u in a)*math.fsum(v*v for v in b))
                                scalar_error = max(scalar_error, abs(actual-exact))
                                scalar_checks += 1
        for ci, t in enumerate(targets):
            if not np.isfinite(per_layer[ci]).all():
                skipped.append({'request_id': item['id'], 'decode_step': t,
                                'reason': 'incomplete_or_invalid_all61lags26layers'})
                continue
            # Only the layer dimension is averaged. Each row is one realToken.
            value = per_layer[ci].mean(axis=1)
            if (value < -1-1e-12).any() or (value > 1+1e-12).any():
                raise ValueError('Cosine outside the mathematical range')
            rows.append({'trajectory_id': f'T{len(rows)+1:04d}', 'row': len(rows)+1,
                'request_id': item['id'], 'decode_step': t,
                'input_token_id': int(input_ids[by_step[t]]), 'origin': item['origin']})
            arrays.append(value)
            if len(rows) == COUNT:
                break
        if (ri+1) % 10 == 0:
            print(f'computed {len(rows)}/{COUNT}Tokenrows from{len(sources)}existing requests', flush=True)
            budget()
        atomic_json(ROOT/'progress.json', {'at': now(), 'rows': len(rows), 'requests_read': len(sources)})
        if len(rows) == COUNT:
            break
    if len(rows) != COUNT or reference_error > 1e-12 or scalar_error > 1e-12:
        raise ValueError('Count or independent numerical verification failed')
    values = np.stack(arrays)
    if values.shape != (150, 2, 61) or not np.isfinite(values).all():
        raise ValueError('The requested full rectangulargrid is incomplete')
    index_path = ROOT/'token_index.csv'
    save_csv(index_path, list(rows[0]), rows)
    skip_path = ROOT/'skipped_tokens.csv'
    save_csv(skip_path, ['request_id', 'decode_step', 'reason'], skipped)
    cell_path = ROOT/'token_lags.csv'
    save_csv(cell_path, ['trajectory_id', 'request_id', 'decode_step', 'branch',
                         'lag', 'mean_cosine', 'valid_layers'],
        ({'trajectory_id': r['trajectory_id'], 'request_id': r['request_id'],
          'decode_step': r['decode_step'], 'branch': branch, 'lag': k,
          'mean_cosine': float(values[i, bi, k-1]), 'valid_layers': 26}
         for i, r in enumerate(rows) for bi, branch in enumerate(('attention', 'moe')) for k in LAGS))
    array_path = ROOT/'token_lags.npz'
    np.savez_compressed(array_path, cosine=values, lags=np.asarray(LAGS),
                        request_ids=np.asarray([r['request_id'] for r in rows]),
                        decode_steps=np.asarray([r['decode_step'] for r in rows]))
    font_manager.fontManager.addfont(str(FONT))
    font = font_manager.FontProperties(fname=str(FONT))
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                         'svg.fonttype': 'path'})
    cmap = plt.get_cmap('YlOrRd').copy()
    cmap.set_under('#4d4d4d')
    norm = Normalize(0., 1.)
    negative = int((values < 0).sum())
    fig, axes = plt.subplots(1, 2, figsize=(19, 11), constrained_layout=True)
    for bi, (ax, name) in enumerate(zip(axes, ('注意力输出 a', '专家混合输出 m'))):
        image = ax.imshow(values[:, bi], aspect='auto', interpolation='nearest',
                          cmap=cmap, norm=norm, extent=(.5, 61.5, 150.5, .5))
        ax.set_xticks([1, 11, 21, 31, 41, 51, 61])
        ax.set_yticks([1, 30, 60, 90, 120, 150],
                      ['T0001', 'T0030', 'T0060', 'T0090', 'T0120', 'T0150'])
        ax.set(title=name, xlabel='token间隔', ylabel='Token轨迹编号')
        ax.tick_params(axis='x', labelsize=9)
    bar = fig.colorbar(image, ax=list(axes), fraction=.025, pad=.02,
                       ticks=np.linspace(0., 1., 6), extend='min' if negative else 'neither')
    bar.set_label('余弦相似度（每个Token对26层等权）', fontproperties=font)
    figure = ROOT/'token_lag_heatmaps_150_k61.svg'
    partial = figure.with_suffix('.svg.partial')
    fig.savefig(partial, format='svg', bbox_inches='tight', dpi=180)
    plt.close(fig)
    partial.replace(figure)
    report = ROOT/'summary.md'
    report.write_text('\n'.join([
        '# 150条完整Token轨迹：间隔1–61', '',
        '按请求ID、实际decode步递增，取最早150条a/m两路均具有全部61个间隔、全部26个MoE层合法配对的记录。',
        '沿原规则排除decode0作为两端，最大间隔61要求当前位置t≥62。每条64步请求提供t62/63两条记录。',
        f'本次来自{len(sources)}个请求，150行×2分支×61间隔={values.size}个有效格，缺失0；跳过异常{len(skipped)}行。',
        '从既有原生BF16 a/ffn补算，FP32恢复向量、FP64点积和范数；不运行模型或采集新轨迹，不做插值。',
        '每行一个真实Token，每格只对物理MoE层1–26等权，不对Token平均。选择不依赖相似度大小。',
        f'原冻结余弦例程核验{reference_checks}对，误差{reference_error:.3g}；独立math.fsum核验{scalar_checks}对，误差{scalar_error:.3g}。',
        '此图的请求数与当前位置范围不同于前300条图，不能把两图整体颜色差异全部归因于间隔扩大。',
        'YlOrRd、共享0–1线性色条、文泉驿正黑、无总标题、仅SVG；合法负余弦若出现则以深灰under色保留。', '',
        '复现：`cd /opt/moe/project && python3 -m moe_am.temporal_complete150_k61`', '']))
    if torch.cuda.is_initialized():
        raise ValueError('This offline analysis must not initialize CUDA')
    files = (figure, index_path, skip_path, cell_path, array_path, report)
    atomic_json(ROOT/'publication.json', {'passed': True, 'at': now(),
        'source_sha256': sha_file(__file__), 'source_manifest_sha256': sha_file(manifest_path),
        'frozen_cosine_source_sha256': sha_file(stats.__file__), 'sources': sources,
        'selection': 'ridlex/decodeascending first150full rows t>=62; no valuebasedselection',
        'rows': COUNT, 'requests': len(sources), 'skipped': skipped,
        'first': rows[0], 'last': rows[-1], 'valid_cells': int(values.size), 'missing_cells': 0,
        'layers_per_cell': 26, 'no_token_averaging': True, 'lags': list(LAGS),
        'x_ticks': [1, 11, 21, 31, 41, 51, 61], 'colormap': 'YlOrRd', 'color_bounds': [0., 1.],
        'actual_cosine_min': float(values.min()), 'actual_cosine_max': float(values.max()),
        'negative_cells': negative, 'font': font.get_name(), 'font_sha256': sha_file(FONT),
        'reference_checks': reference_checks, 'reference_max_abs_error': reference_error,
        'scalar_checks': scalar_checks, 'scalar_max_abs_error': scalar_error,
        'new_generation': False, 'CUDA_initialized': False,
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
                    'python3', '-m', 'moe_am.temporal_complete150_k61', '--worker']
            while True:
                try:
                    attempt = run_cpu_container(monitor, argv, label='temporal-complete150-k61')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if sha_file(__file__) != source_hash:
        raise ValueError('Analysis source changed during execution')
    atomic_json(ROOT/'release.json', {'passed': True, 'at': now(), 'attempt': str(attempt),
        'publication_sha256': sha_file(ROOT/'publication.json'), 'source_sha256': source_hash})
    print(ROOT/'token_lag_heatmaps_150_k61.svg', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    worker() if args.worker else run()
