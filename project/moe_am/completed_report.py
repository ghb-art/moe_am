"""Read-only reconciliation of completed native-decode statistics, without traces."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
from zoneinfo import ZoneInfo

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .pipeline import validate_model_results
from .spec import MODELS

DATASETS = ('c4', 'gsm8k', 'mbpp')
MODEL_KEYS = ('deepseek', 'qwen35')
GROUP = ('dataset', 'model', 'branch', 'relation', 'src_layer', 'dst_layer', 'src_type', 'dst_type')
FAMILY = tuple(k for k in GROUP if k not in ('src_layer', 'dst_layer'))
METRICS = ('cosine', 'normalized_l2')
SUMMARIES = ('mean', 'median', 'p05', 'p25', 'p75', 'p95')
FILES = ('layer_statistics.csv', 'layer_comparisons.csv', 'family_overview.csv',
         'qc_summary.csv', 'artifacts_index.csv', 'report_zh.md', 'complete.json')


def safe_output(run_root, output):
    """Never publish into, or over an ancestor of, source/model directories."""
    run_root, output = Path(run_root).resolve(), Path(output).resolve()
    protected = [run_root / d / m for d in DATASETS for m in MODEL_KEYS]
    protected += [Path('/opt/moe/project/models').resolve()]
    protected += [Path(v['path']).resolve() for v in MODELS.values()]
    if output == run_root or run_root.is_relative_to(output):
        raise ValueError('Report output cannot overwrite the run root or an ancestor')
    for source in protected:
        source = source.resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Report output overlaps preserved source/model directories')
    if output.exists() and (not output.is_dir() or any(p.name not in FILES for p in output.iterdir())):
        raise ValueError('Use a dedicated report directory containing only generated report files')
    return run_root, output


def read_csv(path):
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    if value in ('', None):
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Completed summary contains a nonfinite metric')
    return value


def fmt(value):
    return '—' if value is None or value == '' else f'{float(value):.4f}'


def file_link(path, label=None):
    path = Path(path)
    return f'[{label or path.name}](<{path}>)'


def comparison_rows(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in GROUP)
        variant = row['pairing'], int(row['repeat'])
        if variant in groups[key]:
            raise ValueError('Duplicate request-equal statistical row')
        groups[key][variant] = row
    result = []
    for key, variants in sorted(groups.items()):
        original_all = variants.get(('original_all', -1))
        if original_all is None:
            raise ValueError('Missing original-all summary')
        comparable = variants.get(('original_comparable', -1))
        controls = [variants.get(('shuffled', r)) for r in range(5)]
        available = comparable is not None
        if available != all(x is not None for x in controls) or (not available and any(x is not None for x in controls)):
            raise ValueError('Incomplete five-repeat comparable control panel')
        if set(variants) != ({('original_all', -1), ('original_comparable', -1)} |
                             {('shuffled', r) for r in range(5)} if available else {('original_all', -1)}):
            raise ValueError('Unexpected statistical pairing or repeat')
        original = comparable or original_all
        output = dict(zip(GROUP, key))
        output.update(aggregation='request_equal', controls_available=available,
                      original_pairing=original['pairing'], count=int(original['count']),
                      n_requests=int(original['n_requests']),
                      original_all_count=int(original_all['count']),
                      original_all_n_requests=int(original_all['n_requests']),
                      five_controls_are_independent_requests=False)
        if available and any((c['count'], c['n_requests']) != (original['count'], original['n_requests']) for c in controls):
            raise ValueError('Original/control endpoint counts differ')
        for metric in METRICS:
            for summary in SUMMARIES:
                output[f'original_{metric}_{summary}'] = number(original[f'{metric}_{summary}'])
            values = [number(c[f'{metric}_mean']) for c in controls] if available else []
            if available and any(v is None for v in values):
                raise ValueError('Comparable control metric is missing')
            for repeat in range(5):
                output[f'shuffle_{repeat}_{metric}_mean'] = values[repeat] if available else None
            output[f'shuffle_{metric}_mean_of_five'] = sum(values) / 5 if available else None
            output[f'shuffle_{metric}_min_of_five'] = min(values) if available else None
            output[f'shuffle_{metric}_max_of_five'] = max(values) if available else None
            output[f'{metric}_difference'] = (output[f'original_{metric}_mean'] - sum(values) / 5) if available else None
        output['original_cosine_above_all_five'] = (output['original_cosine_mean'] > output['shuffle_cosine_max_of_five']) if available else None
        output['original_l2_below_all_five'] = (output['original_normalized_l2_mean'] < output['shuffle_normalized_l2_min_of_five']) if available else None
        result.append(output)
    return result


def family_rows(comparisons):
    buckets = defaultdict(list)
    for row in comparisons:
        buckets[tuple(row[k] for k in FAMILY)].append(row)
    result = []
    for key, rows in sorted(buckets.items()):
        selected = [r for r in rows if r['controls_available']]
        out = dict(zip(FAMILY, key))
        out.update(layer_groups=len(rows), comparable_layer_groups=len(selected),
                   original_cosine_above_all_five_layers=sum(r['original_cosine_above_all_five'] for r in selected),
                   original_l2_below_all_five_layers=sum(r['original_l2_below_all_five'] for r in selected),
                   summary_unit='across_layer_group_request_equal_means_not_token_quantiles',
                   significance_test_performed=False)
        for metric in METRICS:
            vals = [r[f'{metric}_difference'] for r in selected]
            originals = [r[f'original_{metric}_mean'] for r in rows if r[f'original_{metric}_mean'] is not None]
            for tag, fun in [('min', min), ('median', statistics.median), ('max', max)]:
                out[f'{metric}_difference_layer_{tag}'] = fun(vals) if vals else None
            out[f'original_{metric}_layer_mean_min'] = min(originals) if originals else None
            out[f'original_{metric}_layer_mean_max'] = max(originals) if originals else None
        result.append(out)
    return result


def qc_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in FAMILY)].append(row)
    numeric = ('raw_pairs', 'valid_pairs', 'invalid_pairs', 'nonfinite_vector_pairs',
               'zero_norm_source_pairs', 'zero_norm_target_pairs', 'nonfinite_norm_pairs',
               'nonfinite_metric_pairs')
    output = []
    for key, values in sorted(groups.items()):
        out = dict(zip(FAMILY, key))
        out.update(request_layer_group_cells=len(values),
                   n_requests=len({r['request_id'] for r in values}),
                   unavailable_control_cells=sum(r['shuffle_available'] != 'True' for r in values),
                   available_cells_with_fewer_than_five_unique_permutations=sum(r['shuffle_available'] == 'True' and int(r['unique_permutations']) < 5 for r in values),
                   available_cells_with_one_unique_permutation=sum(r['shuffle_available'] == 'True' and int(r['unique_permutations']) == 1 for r in values),
                   five_controls_are_independent_requests=False,
                   pair_counts_across_layers_are_not_independent_documents=True,
                   invalid_reason_counts_may_overlap=True)
        out.update({k: sum(int(r[k]) for r in values) for k in numeric})
        out['unavailable_reasons'] = ';'.join(sorted({r['shuffle_unavailable_reason'] for r in values if r['shuffle_unavailable_reason']}))
        output.append(out)
    return output


def build_report(panels, pending, families, comparisons, qc, artifacts, output, expected_requests):
    generated_at = datetime.fromisoformat(now()).astimezone(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    lines = ['# 真实 decode 分支输出：已完成部分的阶段统计', '',
             f'生成时间（北京时间）：{generated_at}。仅纳入已完成全部 {expected_requests} 个请求、通过原生 smoke／采集／统计产物校验的面板。', '',
             '各任务单独展示，不把 C4、GSM8K、MBPP 合并为总体。主口径为请求等权；原始配对与五次控制比较使用同一批可打乱端点。', '',
             '|任务|模型|完整请求|有效单 Token decode|状态|', '|---|---|---:|---:|---|']
    for panel in panels:
        lines.append(f"|{panel['dataset']}|{panel['model']}|{panel['request_count']}|{panel['n_decode_total']}|正式统计已纳入|")
    for p in pending:
        lines.append(f"|{p['dataset']}|{p['model']}|—|—|pending：未完成整面板，不纳入正式统计|")
    lines += ['', '## 按分支和层类型的结果', '',
              '下表的范围是各物理层组“请求等权均值之差”的最小值至最大值，**不是 Token 分布分位数，也不是置信区间**。',
              'Δ＝原始可比配对均值－五次控制均值。余弦 Δ 为正表示更同向，归一化 L2 Δ 为负表示更近。',
              '“高于／低于全部控制”只是五次随机排列的描述性比较，不代表显著性检验。', '',
              '|任务／模型|分支与关系|源→目标类型|层组|余弦 Δ 范围|L2 Δ 范围|余弦高于全部5控制|L2低于全部5控制|',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for r in families:
        n = r['comparable_layer_groups']
        lines.append(f"|{r['dataset']}／{r['model']}|{r['branch']} {r['relation']}|{r['src_type']}→{r['dst_type']}|{r['layer_groups']}|{fmt(r['cosine_difference_layer_min'])}～{fmt(r['cosine_difference_layer_max'])}|{fmt(r['normalized_l2_difference_layer_min'])}～{fmt(r['normalized_l2_difference_layer_max'])}|{r['original_cosine_above_all_five_layers']}/{n}|{r['original_l2_below_all_five_layers']}/{n}|")
    lines += ['', 'Qwen 的 linear attention 与 full attention 分别展示；跨层只含真实物理相邻类型组合，不补造 full→full 等不存在的组合。DeepSeek 的首层 dense FFN 不进入 MoE 配对。', '',
              '## 反例与两指标不一致', '',
              '不能预设全部层都存在相同方向的邻接关系。以下优先列出余弦 Δ 最负的层组：', '',
              '|任务／模型|分支与关系|层|类型|原余弦|控制均值范围|余弦 Δ|L2 Δ|',
              '|---|---|---|---|---:|---:|---:|---:|']
    selected = sorted((r for r in comparisons if r['controls_available'] and r['cosine_difference'] < 0), key=lambda r: r['cosine_difference'])[:10]
    for r in selected:
        lines.append(f"|{r['dataset']}／{r['model']}|{r['branch']} {r['relation']}|{r['src_layer']}→{r['dst_layer']}|{r['src_type']}→{r['dst_type']}|{fmt(r['original_cosine_mean'])}|{fmt(r['shuffle_cosine_min_of_five'])}～{fmt(r['shuffle_cosine_max_of_five'])}|{fmt(r['cosine_difference'])}|{fmt(r['normalized_l2_difference'])}|")
    if not selected:
        lines.append('|—|本次完整面板中没有余弦 Δ 为负的层组|—|—|—|—|—|—|')
    lines += ['', '余弦与 L2 保留两种判断，不把角度相近直接等同于幅度也相近。以下层组中两指标方向未一致支持“更相近”：', '']
    inconsistent = [r for r in comparisons if r['controls_available'] and ((r['cosine_difference'] > 0 and r['normalized_l2_difference'] >= 0) or (r['cosine_difference'] < 0 and r['normalized_l2_difference'] <= 0))]
    for r in inconsistent[:15]:
        lines.append(f"- {r['dataset']}／{r['model']}，{r['branch']} {r['relation']}，L{r['src_layer']}→L{r['dst_layer']}（{r['src_type']}→{r['dst_type']}）：余弦 Δ={fmt(r['cosine_difference'])}，L2 Δ={fmt(r['normalized_l2_difference'])}。")
    if not inconsistent:
        lines.append('- 本次已完成层组未出现均值差方向不一致。')
    lines += ['', '## 高绝对余弦与打乱背景', '',
              '每个已完成模型／任务／分支／关系及类型组合选原余弦最高的一组，保留其控制背景。较高绝对余弦可能同时出现在打乱配对中，不能只按原始数值宣称邻接特异性。', '',
              '|任务／模型|分支与关系|层|类型|原余弦|控制均值范围|余弦 Δ|', '|---|---|---|---|---:|---:|---:|']
    largest = {}
    for r in comparisons:
        if not r['controls_available']:
            continue
        key = tuple(r[k] for k in ('dataset', 'model', 'branch', 'relation', 'src_type', 'dst_type'))
        if key not in largest or r['original_cosine_mean'] > largest[key]['original_cosine_mean']:
            largest[key] = r
    for _, r in sorted(largest.items()):
        lines.append(f"|{r['dataset']}／{r['model']}|{r['branch']} {r['relation']}|{r['src_layer']}→{r['dst_layer']}|{r['src_type']}→{r['dst_type']}|{fmt(r['original_cosine_mean'])}|{fmt(r['shuffle_cosine_min_of_five'])}～{fmt(r['shuffle_cosine_max_of_five'])}|{fmt(r['cosine_difference'])}|")
    lines += ['', '## 数值与控制核对', '',
              f"- 无效配对计数（跨层组相加）：{sum(r['invalid_pairs'] for r in qc)}；不可打乱请求／层组单元：{sum(r['unavailable_control_cells'] for r in qc)}。分项原因可重叠，见 qc_summary.csv。",
              f"- 可用控制但不足五种独特排列的请求／层组单元：{sum(r['available_cells_with_fewer_than_five_unique_permutations'] for r in qc)}；其中仅一种排列：{sum(r['available_cells_with_one_unique_permutation'] for r in qc)}。重复合法排列被保留，五次控制不增加独立请求数。",
              '- 均值、中位数及 p05/p25/p75/p95 全部保留在 layer_statistics.csv；layer_comparisons.csv 另保留五次控制各自均值及原始分位数。',
              '- 本汇总只复核完整 completion 及已注册输出 SHA256，不重新读取高维原始 trace，也不重新采样。', '',
              '## 图表和统计入口', '']
    for panel in panels:
        lines += [f"### {panel['dataset']}／{panel['model']}", '']
        for r in artifacts:
            if r['dataset'] == panel['dataset'] and r['model'] == panel['model']:
                lines.append(f"- {file_link(r['path'], r['name'])}")
        lines.append('')
    lines += ['## 解释边界', '',
              '- 统计只描述真实 decode 中 attention／MoE 最终分支输出的相邻时空关系，不涉及专家分支单独归因。',
              '- 同一任务共用 prompt；不同模型自由续写不同 Token 序列，不能把跨模型层均值当作相同 Token 的配对比较。',
              '- 不同任务不池化，层组与 Token 对不能当作独立文档；本文不进行显著性检验。',
              '- 高相似度不证明预测方法有效；未训练预测器，未测任务准确率、代码通过率、路由准确率或吞吐，也未增加检索、预取、缓存或调度算法。',
              '- pending 面板只表示当前采集状态，部分已完成请求不参与本阶段正式统计。', '']
    (output / 'report_zh.md').write_text('\n'.join(lines))


def generate(run_root, output_dir, lease_path=None):
    check_lease(lease_path)
    run_root, output = safe_output(run_root, output_dir)
    configuration = read_json(run_root / 'configuration.json')
    expected_requests = configuration.get('num_requests')
    if not isinstance(expected_requests, int) or isinstance(expected_requests, bool) or expected_requests < 1:
        raise ValueError('Run configuration must specify a positive request count')
    panels, pending, sources, rows, counts, artifacts = [], [], {}, [], [], []
    statistic_fields = None
    shared_inputs = defaultdict(set)
    for dataset in DATASETS:
        for model in MODEL_KEYS:
            check_lease(lease_path)
            base = run_root / dataset / model
            markers = {part: base / part / 'complete.json' for part in ('smoke', 'collect', 'analysis')}
            if not all(p.is_file() for p in markers.values()):
                pending.append(dict(dataset=dataset, model=model, status='pending',
                                    completed_parts=[k for k, p in markers.items() if p.is_file()]))
                continue
            before = {k: sha_file(p) for k, p in markers.items()}
            values = validate_model_results(run_root, dataset, model, expected_requests=expected_requests)
            check_lease(lease_path)
            if before != {k: sha_file(p) for k, p in markers.items()}:
                raise RuntimeError('Source completion changed during validation')
            analysis = base / 'analysis'
            fields, all_rows = read_csv(analysis / 'statistics.csv')
            if statistic_fields is not None and fields != statistic_fields:
                raise ValueError('Completed panels have incompatible statistics columns')
            statistic_fields = fields
            selected = [r for r in all_rows if r['aggregation'] == 'request_equal']
            if any(r['dataset'] != dataset or r['model'] != model for r in selected):
                raise ValueError('Statistics panel identity differs from completion')
            rows.extend(selected)
            _, qc = read_csv(analysis / 'pair_counts.csv')
            if any(r['dataset'] != dataset or r['model'] != model for r in qc):
                raise ValueError('Pair-count panel identity differs from completion')
            counts.extend(qc)
            panel_key = dataset + '/' + model
            shared_inputs[dataset].add(values['collect']['requests_sha256'])
            panels.append(dict(dataset=dataset, model=model, request_count=expected_requests,
                               n_decode_total=values['collect']['n_decode_total']))
            sources[panel_key] = dict(completion_sha256=before,
                                      registered_artifact_sha256=values['analysis']['output_sha256'])
            for name, sha in sorted(values['analysis']['output_sha256'].items()):
                if name.endswith(('.csv', '.png', '.pdf')) or name == 'report.md':
                    artifacts.append(dict(dataset=dataset, model=model, name=name,
                                          kind=Path(name).suffix.lstrip('.'),
                                          path=str(analysis / name), sha256=sha))
    if any(len(shas) > 1 for shas in shared_inputs.values()):
        raise RuntimeError('Completed models did not use the same task JSONL')
    check_lease(lease_path)
    comparisons = comparison_rows(rows)
    families = family_rows(comparisons)
    quality = qc_rows(counts)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.completed-statistics-', dir=output.parent) as temp:
        stage = Path(temp)
        write_csv(stage / 'layer_statistics.csv', rows, statistic_fields or list(GROUP))
        write_csv(stage / 'layer_comparisons.csv', comparisons, list(comparisons[0]) if comparisons else list(GROUP))
        write_csv(stage / 'family_overview.csv', families, list(families[0]) if families else list(FAMILY))
        write_csv(stage / 'qc_summary.csv', quality, list(quality[0]) if quality else list(FAMILY))
        write_csv(stage / 'artifacts_index.csv', artifacts, ['dataset', 'model', 'name', 'kind', 'path', 'sha256'])
        check_lease(lease_path)
        build_report(panels, pending, families, comparisons, quality, artifacts, stage, expected_requests)
        for key, source in sources.items():
            dataset, model = key.split('/')
            base = run_root / dataset / model
            for part, expected in source['completion_sha256'].items():
                if sha_file(base / part / 'complete.json') != expected:
                    raise RuntimeError('Source completion changed before report publication')
            # Recheck the CSVs read for this report against the registered hashes.
            for name in ('statistics.csv', 'pair_counts.csv'):
                if sha_file(base / 'analysis' / name) != source['registered_artifact_sha256'][name]:
                    raise RuntimeError('Source CSV changed during reconciliation')
        check_lease(lease_path)
        result = dict(passed=True, completed_at=now(), run_root=str(run_root),
                      expected_requests_per_complete_panel=expected_requests, completed_panels=panels,
                      pending_panels=pending, source_panels=sources,
                      new_metrics_or_prediction_experiments=False,
                      raw_trace_read=False, primary_aggregation='request_equal',
                      layer_overview_range_unit='across_layer_group_request_equal_means_not_token_quantiles',
                      implementation_sha256=sha_file(Path(__file__)),
                      output_sha256={p.name: sha_file(p) for p in stage.iterdir() if p.is_file()})
        output.mkdir(parents=True, exist_ok=True)
        (output / 'complete.json').unlink(missing_ok=True)
        for p in stage.iterdir():
            p.replace(output / p.name)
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
        print(json.dumps(dict(passed=result['passed'], completed_panels=result['completed_panels'],
                              pending_panels=result['pending_panels'], output_dir=str(args.output_dir))))
    except BusinessBusy as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(75)


if __name__ == '__main__':
    main()
