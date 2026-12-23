"""Heatmaps of audited adjacent-output statistics; no new model inference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .pipeline import validate_model_results
from .spec import MODELS

DATASETS = ('c4', 'gsm8k', 'mbpp')
MODEL_KEYS = ('deepseek', 'qwen35')
METRICS = ('cosine', 'normalized_l2')
FAMILY = ('dataset', 'model', 'branch', 'relation', 'src_type', 'dst_type')


def safe_output(run_root, output):
    run_root, output = Path(run_root).resolve(), Path(output).resolve()
    protected = [run_root / d / m for d in DATASETS for m in MODEL_KEYS]
    protected += [Path('/opt/moe/project/models').resolve()]
    protected += [Path(v['path']).resolve() for v in MODELS.values()]
    if output == run_root or run_root.is_relative_to(output):
        raise ValueError('Heatmap output cannot replace the run root or an ancestor')
    for source in protected:
        source = source.resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Heatmap output overlaps preserved source/model directories')
    if output.exists():
        marker = output / 'complete.json'
        if not marker.is_file():
            if any(output.iterdir()):
                raise ValueError('Use an empty or previously completed heatmap directory')
        else:
            previous = read_json(marker)
            if previous.get('artifact_type') != 'adjacent_output_heatmaps':
                raise ValueError('Existing directory belongs to a different artifact')
            allowed = set(previous.get('output_sha256', {})) | {'complete.json'}
            if any(Path(name).name != name for name in allowed):
                raise ValueError('Tracked heatmap artifact name is not a basename')
            if any(not p.is_file() or p.name not in allowed for p in output.iterdir()):
                raise ValueError('Untracked files exist in heatmap output')
    return run_root, output


def finite(value):
    if value in ('', None):
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Nonfinite completed statistical value')
    return value


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_cells(run_root, expected, lease_path):
    """Preserve frozen request order, original endpoints and five controls."""
    panels, pending, sources, request_rows, cells = [], [], {}, [], []
    shared = defaultdict(set)
    for dataset in DATASETS:
        for model in MODEL_KEYS:
            check_lease(lease_path)
            base = run_root / dataset / model
            markers = {k: base / k / 'complete.json' for k in ('smoke', 'collect', 'analysis')}
            if not all(p.is_file() for p in markers.values()):
                pending.append({'dataset': dataset, 'model': model})
                continue
            marker_sha = {k: sha_file(p) for k, p in markers.items()}
            values = validate_model_results(run_root, dataset, model, expected)
            analysis = base / 'analysis'
            input_hashes = read_json(analysis / 'input_sha256.json')
            receipts = sorted((base / 'collect' / 'requests').glob('*/complete.json'))
            if len(receipts) != expected:
                raise ValueError('Frozen request panel differs from configured request count')
            ids, receipt_hashes = [], {}
            decode_counts = {}
            for row_index, path in enumerate(receipts, 1):
                check_lease(lease_path)
                digest = sha_file(path)
                if input_hashes.get(str(path.resolve())) != digest:
                    raise ValueError('Request receipt differs from the audited analysis inputs')
                receipt_hashes[str(path)] = digest
                receipt = read_json(path)
                rid = str(receipt['id'])
                if rid in ids or not receipt.get('passed') or receipt.get('dataset') != dataset or receipt.get('model_key') != model:
                    raise ValueError('Invalid or duplicate committed request identity')
                ids.append(rid)
                decode_counts[rid] = int(receipt['n_decode'])
                request_rows.append(dict(dataset=dataset, model=model, request_row=row_index,
                                         request_id=rid, n_decode=decode_counts[rid],
                                         receipt_path=str(path)))
            id_set = set(ids)
            groups = defaultdict(dict)
            stat_path = analysis / 'request_statistics.csv'
            with stat_path.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['dataset'] != dataset or row['model'] != model or row['request_id'] not in id_set:
                        raise ValueError('Request statistics identity differs from frozen panel')
                    if row['aggregation'] != 'within_request':
                        raise ValueError('Expected within-request statistic rows')
                    family = tuple(row[k] for k in FAMILY)
                    src, dst = int(row['src_layer']), int(row['dst_layer'])
                    if row['relation'] == 'cross_layer' and dst != src + 1:
                        raise ValueError('Nonadjacent physical layers in completed statistics')
                    if row['relation'] == 'cross_token' and dst != src:
                        raise ValueError('Cross-token statistics must retain the same layer')
                    key = family + (src, dst, row['request_id'])
                    variant = row['pairing'], int(row['repeat'])
                    if variant in groups[key]:
                        raise ValueError('Duplicate request/layer/pairing cell')
                    groups[key][variant] = row
            family_layers = defaultdict(set)
            for key in groups:
                family_layers[key[:6]].add(key[6:8])
            for family, physical in sorted(family_layers.items()):
                for src, dst in sorted(physical):
                    for index, rid in enumerate(ids, 1):
                        variants = groups.get(family + (src, dst, rid), {})
                        original_all = variants.get(('original_all', -1))
                        original = variants.get(('original_comparable', -1))
                        controls = [variants.get(('shuffled', i)) for i in range(5)]
                        available = original is not None
                        if available != all(x is not None for x in controls) or (not available and any(x is not None for x in controls)):
                            raise ValueError('Original/five-control request sets are unequal')
                        allowed = {('original_all', -1)} | ({('original_comparable', -1)} | {('shuffled', i) for i in range(5)} if available else set())
                        if set(variants) - allowed:
                            raise ValueError('Unexpected pairing or repeat in source statistics')
                        if available and (original_all is None or any(int(c['count']) != int(original['count']) for c in controls)):
                            raise ValueError('Original/control effective pair counts differ')
                        if available and int(original['count']) != int(original_all['count']):
                            raise ValueError('Within-request comparable endpoints differ from original endpoints')
                        cell = dict(zip(FAMILY, family))
                        cell.update(src_layer=src, dst_layer=dst, request_row=index, request_id=rid,
                                    n_decode=decode_counts[rid], controls_available=available,
                                    effective_pair_count=int(original['count']) if available else 0,
                                    original_all_pair_count=int(original_all['count']) if original_all else 0,
                                    unavailable_reason='' if available else ('no_eligible_control' if original_all else 'missing_request_layer_cell'),
                                    controls_averaged_only_for_display=True)
                        for metric in METRICS:
                            orig = finite(original[metric + '_mean']) if available else None
                            shuffled = [finite(c[metric + '_mean']) for c in controls] if available else []
                            if available and (orig is None or any(x is None for x in shuffled) or int(original['count']) <= 0):
                                raise ValueError('Comparable mean is missing or has no effective pairs')
                            cell[metric + '_original'] = orig
                            for i in range(5):
                                cell[f'{metric}_shuffle_{i}'] = shuffled[i] if available else None
                            mean = sum(shuffled) / 5 if available else None
                            cell[metric + '_shuffle_mean'] = mean
                            cell[metric + '_difference'] = orig - mean if available else None
                        cells.append(cell)
            shared[dataset].add(values['collect']['requests_sha256'])
            panels.append(dict(dataset=dataset, model=model, request_count=expected,
                               n_decode_total=values['collect']['n_decode_total']))
            sources[dataset + '/' + model] = dict(
                completion_sha256=marker_sha,
                request_statistics_sha256=values['analysis']['output_sha256']['request_statistics.csv'],
                input_manifest_sha256=values['analysis']['output_sha256']['input_sha256.json'],
                request_receipt_sha256=receipt_hashes)
            if marker_sha != {k: sha_file(p) for k, p in markers.items()}:
                raise ValueError('Source completions changed while reading')
    if any(len(shas) > 1 for shas in shared.values()):
        raise ValueError('Models do not share the same task prompts')
    if not panels:
        raise ValueError('No complete audited panel is available for heatmaps')
    return panels, pending, sources, request_rows, cells


def color_scales(cells):
    scales = {}
    for metric in METRICS:
        values = [r[metric + '_' + variant] for r in cells for variant in ('original', 'shuffle_mean')
                  if r[metric + '_' + variant] is not None]
        deltas = [abs(r[metric + '_difference']) for r in cells if r[metric + '_difference'] is not None]
        if not values:
            raise ValueError('No comparable values available to determine heatmap scale')
        if metric == 'cosine':
            lo = min(-.1, math.floor((min(values) - .02) * 10) / 10)
            hi = max(1., max(values))
        else:
            lo, hi = min(0., min(values)), max(2., max(values))
        scales[metric] = {'min': lo, 'max': hi, 'difference_abs_max': max(max(deltas), 1e-6),
                          'same_scale_for_all_completed_panels': True,
                          'scale_rule': 'global observed cosine min padded downward; upper >=1' if metric == 'cosine' else 'normalized L2 [0,2], expanded if necessary'}
    return scales


def family_matrices(rows):
    import numpy as np
    physical = sorted({(r['src_layer'], r['dst_layer']) for r in rows})
    n = max(r['request_row'] for r in rows)
    columns = {pair: i for i, pair in enumerate(physical)}
    matrices = {metric: {variant: np.full((n, len(physical)), np.nan) for variant in ('original', 'shuffle_mean', 'difference')}
                for metric in METRICS}
    for r in rows:
        i, j = r['request_row'] - 1, columns[(r['src_layer'], r['dst_layer'])]
        for metric in METRICS:
            for variant in matrices[metric]:
                value = r[metric + '_' + variant]
                if value is not None:
                    matrices[metric][variant][i, j] = value
    return physical, matrices


def axis_labels(ax, physical, rows, relation):
    ncols = len(physical)
    indices = list(range(0, ncols, max(1, math.ceil(ncols / 12))))
    if indices[-1] != ncols - 1:
        indices.append(ncols - 1)
    labels = [f'{physical[j][0]}\u2192{physical[j][1]}' if relation == 'cross_layer' else str(physical[j][0]) for j in indices]
    ax.set_xticks(indices, labels, rotation=60 if relation == 'cross_layer' else 0,
                  ha='right' if relation == 'cross_layer' else 'center')
    y = list(range(0, rows, 8))
    if y[-1] != rows - 1:
        y.append(rows - 1)
    ax.set_yticks(y, [str(i + 1) for i in y])
    ax.set_xlabel('Physical source \u2192 target layer' if relation == 'cross_layer' else 'Physical layer')
    ax.set_ylabel('Request row (frozen order)')
    ax.tick_params(labelsize=8, length=2)


def plot_all(cells, scales, stage, lease_path):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11})
    red = plt.get_cmap('Reds_r').copy()
    red.set_bad('#d9d9d9')
    diverging = plt.get_cmap('RdBu_r').copy()
    diverging.set_bad('#d9d9d9')
    grouped = defaultdict(list)
    for cell in cells:
        grouped[tuple(cell[k] for k in FAMILY)].append(cell)
    figures, cached = [], {}
    for family, rows in sorted(grouped.items()):
        physical, matrices = family_matrices(rows)
        cached[family] = (physical, matrices)
        dataset, model, branch, relation, source_type, target_type = family
        for metric in METRICS:
            check_lease(lease_path)
            fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), layout='constrained')
            scale = scales[metric]
            norm = TwoSlopeNorm(vmin=-scale['difference_abs_max'], vcenter=0., vmax=scale['difference_abs_max'])
            for j, (variant, title) in enumerate([
                ('original', 'Original comparable'),
                ('shuffle_mean', 'Mean of 5 shuffles'),
                ('difference', 'Original minus shuffled mean'),
            ]):
                data = np.ma.masked_invalid(matrices[metric][variant])
                opts = dict(cmap=diverging, norm=norm) if j == 2 else dict(cmap=red, vmin=scale['min'], vmax=scale['max'])
                im = axes[j].imshow(data, interpolation='nearest', aspect='auto', origin='upper', **opts)
                axis_labels(axes[j], physical, data.shape[0], relation)
                axes[j].set_title(title)
                if j == 0:
                    raw_image = im
                if j == 2:
                    diff_image = im
            label = 'Cosine similarity' if metric == 'cosine' else 'Normalized L2 (lower is closer)'
            fig.colorbar(raw_image, ax=list(axes[:2]), shrink=.92, pad=.025, label=label)
            fig.colorbar(diff_image, ax=axes[2], shrink=.92, pad=.025, label='Difference (original - mean shuffle)')
            fig.suptitle(f'{dataset.upper()} | {model} | {branch} {relation} | {source_type} -> {target_type}\n'
                         'Each cell: within-request mean; matched endpoints; 5 shuffles averaged for display only', fontsize=11)
            stem = '_'.join(family) + '_' + metric
            stem = re.sub(r'[^A-Za-z0-9_-]+', '_', stem)
            for suffix in ('png', 'pdf'):
                check_lease(lease_path)
                path = stage / (stem + '.' + suffix)
                fig.savefig(path, dpi=180)
                figures.append(dict(zip(FAMILY, family)) | dict(metric=metric, figure_kind='three_panel', file=path.name))
            plt.close(fig)
    overview_keys = [('c4', model, 'moe', relation, 'moe', 'moe')
                     for model in MODEL_KEYS for relation in ('cross_layer', 'cross_token')]
    if all(k in cached for k in overview_keys):
        check_lease(lease_path)
        fig, axes = plt.subplots(2, 2, figsize=(12, 6.2), layout='constrained')
        scale = scales['cosine']
        for ax, key in zip(axes.flat, overview_keys):
            physical, matrices = cached[key]
            data = np.ma.masked_invalid(matrices['cosine']['original'])
            im = ax.imshow(data, cmap=red, vmin=scale['min'], vmax=scale['max'],
                           interpolation='nearest', aspect='auto', origin='upper')
            axis_labels(ax, physical, data.shape[0], key[3])
            model_name = 'DeepSeek-V2-Lite' if key[1] == 'deepseek' else 'Qwen3.5-35B-A3B'
            ax.set_title(model_name + ' | MoE ' + ('adjacent layers' if key[3] == 'cross_layer' else 'adjacent decode tokens'))
        fig.colorbar(im, ax=list(axes.flat), shrink=.94, pad=.02, label='Cosine similarity (original comparable)')
        fig.suptitle('C4 | Actual MoE branch-output relations\nRows: requests; columns: physical layers; each cell: within-request mean', fontsize=12)
        for suffix in ('png', 'pdf'):
            check_lease(lease_path)
            path = stage / ('c4_moe_cosine_overview.' + suffix)
            fig.savefig(path, dpi=200)
            figures.append(dict(dataset='c4', model='deepseek_and_qwen35', branch='moe', relation='two_relations',
                                src_type='moe', dst_type='moe', metric='cosine', figure_kind='overview', file=path.name))
        plt.close(fig)
    return figures


def generate(run_root, output_dir, lease_path):
    check_lease(lease_path)
    run_root, output = safe_output(run_root, output_dir)
    configuration = read_json(run_root / 'configuration.json')
    expected = configuration['num_requests']
    if not isinstance(expected, int) or isinstance(expected, bool) or expected < 1:
        raise ValueError('Invalid configured request count')
    panels, pending, sources, requests, cells = collect_cells(run_root, expected, lease_path)
    scales = color_scales(cells)
    output.parent.mkdir(parents=True, exist_ok=True)
    if sum(p.stat().st_size for p in run_root.rglob('*') if p.is_file()) > 12 << 30:
        raise RuntimeError('Result budget reached before heatmap publication')
    with tempfile.TemporaryDirectory(prefix='.heatmaps-', dir=output.parent) as temp:
        stage = Path(temp)
        write_csv(stage / 'heatmap_cells.csv', cells)
        write_csv(stage / 'request_rows.csv', requests)
        figures = plot_all(cells, scales, stage, lease_path)
        write_csv(stage / 'figures.csv', figures)
        timestamp = datetime.fromisoformat(now()).astimezone(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        lines = ['# attention／MoE 相邻输出热力图', '', f'生成时间（北京时间）：{timestamp}。', '',
                 '只使用完整并校验通过的真实 decode 面板；无模型加载、无新前向、无专家转移统计。',
                 '**本图不是示例图的“专家 ID × 专家 ID”矩阵。横轴为实际物理层／相邻层对，纵轴为冻结请求顺序（1 开始）。**',
                 '每格为该请求内全部有效相邻 Token／层配对的指标均值；并非一个 Token，也非一个专家。', '',
                 '|数据集|模型|完整请求|有效 decode|', '|---|---|---:|---:|']
        lines += [f"|{p['dataset']}|{p['model']}|{p['request_count']}|{p['n_decode_total']}|" for p in panels]
        lines += ['', '## 读图说明', '',
                  '- 每组三联图依次为原始可比配对、五次打乱均值、原始减去打乱均值。对照与原始使用相同请求、层、端点集合和有效配对数。',
                  '- 前两图共用红白色标，亮色表示指标数值更大；余弦越高越同向，归一化 L2 越低越近。不能把 L2 的亮色解释成更相近。',
                  '- 差值图保留正负，以 0 为中心；余弦差值为正表示原始更同向，L2 差值为负表示原始更近。',
                  '- 所有已完成面板共享同一指标色标；余弦负值未裁剪，缺失或不可打乱格为灰色。无平滑插值、无按结果排序。',
                  '- 五次控制取均值仅方便展示，heatmap_cells.csv 保留五个单独值；五次控制不增加独立请求数量。原分布图仍分别展示五次控制。',
                  '- Qwen 按 linear／full 两端类型分面。跨层只画真实 l→l+1，不补造不存在的 full→full；DeepSeek 首层 dense FFN 不计入 MoE。',
                  '- 图中格子不是独立文档样本；不同任务不池化，同 prompt 的不同模型生成序列也不同，不作同 Token 跨模型配对推断。',
                  '- 每格样本量见 heatmap_cells.csv 的 effective_pair_count；行号与请求 ID、decode 数映射见 request_rows.csv。',
                  '- 这些图仅呈现输出统计，不证明预测方法有效；没有新增预测器、路由、吞吐或任务评分实验。', '',
                  '## 色标', '', '```json', json.dumps(scales, ensure_ascii=False, indent=2), '```', '',
                  '## 图表入口', '']
        for figure in figures:
            if figure['file'].endswith('.png'):
                path = output / figure['file']
                lines.append(f"- [{figure['file']}](<{path}>)")
        lines += ['', '每张 PNG 均有同名 PDF。所有格值和有效数量可从 CSV 重建。', '',
                  '未完成面板（不纳入本次正式图）：' + ', '.join(p['dataset'] + '/' + p['model'] for p in pending), '']
        (stage / 'README_zh.md').write_text('\n'.join(lines))
        for key, source in sources.items():
            dataset, model = key.split('/')
            base = run_root / dataset / model
            for part, digest in source['completion_sha256'].items():
                if sha_file(base / part / 'complete.json') != digest:
                    raise ValueError('Source completion changed before publication')
            if sha_file(base / 'analysis/request_statistics.csv') != source['request_statistics_sha256']:
                raise ValueError('Source request statistics changed before publication')
        check_lease(lease_path)
        result = dict(passed=True, artifact_type='adjacent_output_heatmaps', completed_at=now(),
                      run_root=str(run_root), completed_panels=panels, pending_panels=pending,
                      family_count=len({tuple(c[k] for k in FAMILY) for c in cells}),
                      figure_count_png=sum(r['file'].endswith('.png') for r in figures),
                      source_panels=sources, color_scales=scales,
                      raw_trace_read=False, new_model_forward=False, expert_transition_matrix=False,
                      controls_averaged_only_for_display=True, interpolation='nearest',
                      implementation_sha256=sha_file(Path(__file__)),
                      output_sha256={p.name: sha_file(p) for p in stage.iterdir() if p.is_file()})
        old = read_json(output / 'complete.json').get('output_sha256', {}) if (output / 'complete.json').exists() else {}
        output.mkdir(parents=True, exist_ok=True)
        (output / 'complete.json').unlink(missing_ok=True)
        for p in stage.iterdir():
            p.replace(output / p.name)
        for name in set(old) - set(result['output_sha256']):
            (output / name).unlink()
        check_lease(lease_path)
        atomic_json(output / 'complete.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--lease-path', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = generate(args.run_root, args.output_dir, args.lease_path)
        print(json.dumps({'passed': result['passed'], 'family_count': result['family_count'],
                          'figure_count_png': result['figure_count_png'], 'output_dir': str(args.output_dir)}), flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
