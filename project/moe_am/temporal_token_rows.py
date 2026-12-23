"""First1000 usable real Token trajectories; no averaging over Token positions."""
import argparse
from contextlib import contextmanager
import csv
import math
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file, BusinessBusy

SOURCE = Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
ROOT = SOURCE/'report_token_first1000_v1'
EXECUTION = Path('/opt/moe/data/execution/deepseek_temporal_token_first1000_v1')
FONT = Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
BRANCHES = ('attention', 'moe')
LAYERS = tuple(range(1, 27))
LAGS = tuple(range(1, 33))
COUNT = 1000


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 16 << 20:
        raise RuntimeError('Token heatmap outputs exceed16MiB')
    used = tree_bytes(Path('/opt/moe/data/results'))+tree_bytes(Path('/opt/moe/data/execution'))
    if used+additional > 32 << 30:
        raise RuntimeError('Existing32GiB result allowance reached')
    if shutil.disk_usage(SOURCE).free < (20 << 30)+additional:
        raise RuntimeError('Existing20GiB disk reserve reached')


def save_csv(path, fields, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw(values):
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
    cmap = plt.get_cmap('YlOrRd').copy()
    cmap.set_bad('#d9d9d9')
    cmap.set_under('#4d4d4d')
    norm = Normalize(0., 1.)
    negatives = int((values[np.isfinite(values)] < 0).sum())
    fig, axes = plt.subplots(1, 2, figsize=(19, 18), constrained_layout=True)
    for bi, (ax, name) in enumerate(zip(axes, ('注意力输出 a', '专家混合输出 m'))):
        image = ax.imshow(np.ma.masked_invalid(values[:, bi]), aspect='auto',
                          interpolation='nearest', cmap=cmap, norm=norm,
                          extent=(.5, 32.5, COUNT+.5, .5))
        ax.set_xticks([1, 8, 16, 24, 32])
        ax.set_yticks([1, 200, 400, 600, 800, 1000],
                      ['T0001', 'T0200', 'T0400', 'T0600', 'T0800', 'T1000'])
        ax.set(title=name, xlabel='token间隔', ylabel='Token轨迹编号')
        ax.tick_params(axis='x', labelsize=9)
    bar = fig.colorbar(image, ax=list(axes), fraction=.025, pad=.02,
                       ticks=np.linspace(0., 1., 6), extend='min' if negatives else 'neither')
    bar.set_label('余弦相似度（每个Token对26层等权）', fontproperties=font)
    path = ROOT/'token_lag_heatmaps.svg'
    partial = path.with_suffix('.svg.partial')
    fig.savefig(partial, format='svg', bbox_inches='tight', dpi=180)
    plt.close(fig)
    partial.replace(path)
    return path, {'actual': font.get_name(), 'path': str(FONT),
                  'sha256': sha_file(FONT), 'SVG_text': 'glyph outlines'}


def worker():
    import numpy as np
    import torch
    from . import temporal_stats as stats
    ROOT.mkdir(parents=True, exist_ok=True)
    budget(12 << 20)
    seal = read_json(SOURCE/'analysis_complete.json')
    manifest_path = SOURCE/'trace_manifest.json'
    if sha_file(manifest_path) != seal['manifest_sha256']:
        raise ValueError('Original source manifest changed')
    if sha_file(stats.__file__) != seal['analysis_source_sha256']:
        raise ValueError('Frozen cosine implementation changed')
    _, traces = stats.validate_manifest(manifest_path)
    rows, skipped, arrays, sources = [], [], [], []
    scalar_error = 0.
    scalar_checks = 0
    anomalous_pair_cells = 0
    examined = 0
    for item in traces:
        raw, steps, _ = stats.load_request(item)
        token_ids, _ = stats._tensor(item['trace_path'], 'input_token_ids')
        vectors = [stats._fp32(raw[name][:, 1:27]) for name in ('a', 'ffn')]
        cube = np.full((2, 26, 32, 64), np.nan)
        reasons = np.zeros(cube.shape, np.uint8)
        current_bad = np.zeros((2, len(steps)), bool)
        for bi in range(2):
            for li in range(26):
                x = vectors[bi][:, li]
                result = stats.temporal_pairs(x, steps, LAGS)
                cube[bi, li] = result['cosine']
                reasons[bi, li] = result['reason']
                with np.errstate(over='ignore', invalid='ignore'):
                    norms = np.einsum('ij,ij->i', x, x, dtype=np.float64, optimize=False)
                current_bad[bi] |= ~np.isfinite(x).all(axis=1) | ~np.isfinite(norms) | (norms == 0)
        sources.append({k: item[k] for k in ('id', 'trace_path', 'trace_sha256',
                                            'metadata_path', 'metadata_sha256')})
        by_step = {int(t): i for i, t in enumerate(steps)}
        for ti, t in enumerate(steps):
            examined += 1
            base = {'request_id': str(item['id']), 'decode_step': int(t),
                    'input_token_id': int(token_ids[ti])}
            if t == 0:
                skipped.append(dict(base, reason='initial_decode_excluded'))
                continue
            if current_bad[:, ti].any():
                skipped.append(dict(base, reason='nonfinite_or_zero_current_vector'))
                continue
            valid = (reasons[:, :, :, t] == stats.VALID).all(axis=1)
            if not valid.any():
                skipped.append(dict(base, reason='no_valid_same_request_history'))
                continue
            value = np.full((2, 32), np.nan)
            for bi in range(2):
                for ki in range(32):
                    if valid[bi, ki]:
                        value[bi, ki] = cube[bi, :, ki, t].mean()
            if np.any(value[np.isfinite(value)] < -1-1e-12) or np.any(value[np.isfinite(value)] > 1+1e-12):
                raise ValueError('Valid cosine lies outside its mathematical range')
            bad_reasons = np.isin(reasons[:, :, :, t], [stats.NONFINITE_CURRENT,
                stats.NONFINITE_PAST, stats.ZERO_CURRENT, stats.ZERO_PAST, stats.NONFINITE_COSINE])
            anomalous_pair_cells += int(bad_reasons.any(axis=1).sum())
            row = dict(trajectory_id=f'T{len(rows)+1:04d}', row=len(rows)+1,
                       **base, origin=item['origin'])
            rows.append(row)
            arrays.append(value)
            if len(rows) in (1, 500, 1000):
                for bi in range(2):
                    for li in (1, 11, 24):
                        for lag in (1, 3, 17, 32):
                            if not valid[bi, lag-1]:
                                continue
                            u = by_step[int(t)-lag]
                            x = vectors[bi][ti, li].tolist()
                            y = vectors[bi][u, li].tolist()
                            exact = math.fsum(a*b for a, b in zip(x, y))/math.sqrt(
                                math.fsum(a*a for a in x)*math.fsum(b*b for b in y))
                            scalar_error = max(scalar_error, abs(exact-cube[bi, li, lag-1, t]))
                            scalar_checks += 1
            if len(rows) == COUNT:
                break
        atomic_json(ROOT/'progress.json', {'at': now(), 'usable_token_rows': len(rows),
                                          'requests_read': len(sources)})
        if len(rows) == COUNT:
            break
    if len(rows) != COUNT:
        raise ValueError('Fewer than1000 usable Token trajectories; no silent padding')
    if scalar_error > 1e-12:
        raise ValueError('Independent scalar cosine audit failed')
    values = np.stack(arrays)
    index_file = ROOT/'token_index.csv'
    save_csv(index_file, list(rows[0]), rows)
    skip_file = ROOT/'skipped_tokens.csv'
    save_csv(skip_file, ['request_id', 'decode_step', 'input_token_id', 'reason'], skipped)
    cell_file = ROOT/'token_lags.csv'
    save_csv(cell_file, ['trajectory_id', 'request_id', 'decode_step', 'branch',
                        'lag', 'mean_cosine', 'valid_layers', 'reason'],
        ({'trajectory_id': r['trajectory_id'], 'request_id': r['request_id'],
          'decode_step': r['decode_step'], 'branch': branch, 'lag': k,
          'mean_cosine': float(values[i, bi, k-1]) if np.isfinite(values[i, bi, k-1]) else '',
          'valid_layers': 26 if np.isfinite(values[i, bi, k-1]) else 0,
          'reason': 'valid' if np.isfinite(values[i, bi, k-1]) else 'missing_or_invalid_history'}
         for i, r in enumerate(rows) for bi, branch in enumerate(BRANCHES) for k in LAGS))
    array_file = ROOT/'token_lags.npz'
    np.savez_compressed(array_file, cosine=values, lags=np.asarray(LAGS),
                        request_ids=np.asarray([r['request_id'] for r in rows]),
                        decode_steps=np.asarray([r['decode_step'] for r in rows]))
    figure, font = draw(values)
    from collections import Counter
    skip_counts = dict(Counter(r['reason'] for r in skipped))
    valid_cells = int(np.isfinite(values).sum())
    report = ROOT/'summary.md'
    report.write_text('\n'.join([
        '# 前1000条有效Token级跨层轨迹', '',
        f'来自按请求ID排序的前{len(sources)}个请求，decode步递增。每行一个真实Token；a/m共用行索引。',
        '不对Token位置求平均；每格是该Token、该间隔在物理MoE层1–26上的26个余弦等权平均。',
        '原始BF16向量转FP32后，点积和范数用FP64归约；没有先平均向量。',
        '延续原研究两端排除decode0；decode1没有合法历史配对，单列后跳过。后续缺历史的格子留灰，不补0，不跨请求连接。',
        '仅跳过非有限/零范数等技术异常，不按相似度大小或图形外观筛选；不足26个合法层的格子不使用部分层均值。',
        f'原始遍历Token数：{examined}；保留：{COUNT}；跳过计数：{skip_counts}。',
        f'有效格：{valid_cells}；缺失格：{values.size-valid_cells}；涉及异常端点的格：{anomalous_pair_cells}。',
        f'独立标量校验：{scalar_checks}对，最大误差{scalar_error:.3g}。',
        '标准YlOrRd、共享0–1色条、中文黑体。若存在合法负余弦，保留原数值并用深灰under颜色显示，不当作异常删除。',
        '本图不是1000个独立请求；它是多个请求中的1000个Token，仅展示本批轨迹，不表示预测准确率或推理收益。', '',
        '复现：`cd /opt/moe/project && python3 -m moe_am.temporal_token_rows`', '']))
    if torch.cuda.is_initialized():
        raise ValueError('Offline Token plotting must not initialize CUDA')
    files = (figure, index_file, skip_file, cell_file, array_file, report)
    atomic_json(ROOT/'publication.json', {'passed': True, 'at': now(),
        'source_sha256': sha_file(__file__), 'source_manifest_sha256': sha_file(manifest_path),
        'cosine_implementation_sha256': sha_file(stats.__file__), 'sources': sources,
        'selection': 'requestIDlex, decode ascending; first1000usable; same rows for a/m',
        'rows': COUNT, 'requests': len(sources), 'tokens_examined': examined,
        'first': rows[0], 'last': rows[-1], 'skipped': skip_counts,
        'valid_cells': valid_cells, 'missing_cells': int(values.size-valid_cells),
        'anomalous_pair_cells': anomalous_pair_cells, 'layers_per_valid_cell': 26,
        'actual_cosine_min': float(np.nanmin(values)), 'actual_cosine_max': float(np.nanmax(values)),
        'negative_cells': int((values[np.isfinite(values)] < 0).sum()),
        'scalar_checks': scalar_checks, 'scalar_max_abs_error': scalar_error,
        'no_token_averaging': True, 'layer_aggregation': 'physicalMoE1..26 equal',
        'lags': list(LAGS), 'colormap': 'YlOrRd', 'color_bounds': [0., 1.],
        'font': font, 'new_collection': False, 'CUDA_initialized': False,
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
    budget(12 << 20)
    source_hash = sha_file(__file__)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EXECUTION, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            monitor.extra_mounts.append((str(FONT), str(FONT), True))
            (EXECUTION/'mplconfig').mkdir(exist_ok=True)
            argv = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'OPENBLAS_NUM_THREADS=1', 'MPLCONFIGDIR='+str(EXECUTION/'mplconfig'),
                    'python3', '-m', 'moe_am.temporal_token_rows', '--worker']
            while True:
                try:
                    attempt = run_cpu_container(monitor, argv, label='temporal-token-first1000')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if sha_file(__file__) != source_hash:
        raise ValueError('Token figure code changed during execution')
    atomic_json(ROOT/'release.json', {'passed': True, 'at': now(), 'attempt': str(attempt),
        'publication_sha256': sha_file(ROOT/'publication.json'), 'source_sha256': source_hash})
    print(ROOT/'token_lag_heatmaps.svg', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    worker() if args.worker else run()
