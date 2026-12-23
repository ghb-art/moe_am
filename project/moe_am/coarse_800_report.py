"""User-amended800-request report; frozen science/statistics remain unchanged.

Only this new presentation/aggregation module uses three stages. The original
1000-request master inputs, run_config, spec.STAGES and scientific sources stay
read-only. No report or experiment runs on import.
"""
from __future__ import annotations

from collections import Counter
import argparse
import json
from pathlib import Path
import statistics
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .wildchat_spec import CATEGORIES, LAYERS

STAGES = (200, 400, 800)
PAIRS = ((200, 400), (400, 800), (200, 800))
FINAL_STAGE = 800
CORE_IDENTITY = 'e5d77585fbb842faa740d0285d7537e8c913f86412982c6fbce727e4d4b38413'
AMENDMENT = Path('/opt/moe/data/execution/deepseek_wildchat_coarse_v1/scope800/user_amendment.json')


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _scope800_context(spec, amendment_path=None):
    path = AMENDMENT if amendment_path is None else Path(amendment_path)
    amendment = read_json(path)
    required = {'passed': True, 'schema': 'wildchat-final800-user-amendment-v1',
        'original_science_identity': CORE_IDENTITY, 'final_stage': 800,
        'build_requests': 800, 'build_per_category': 100, 'validation_requests': 80,
        'validation_per_category': 10, 'representatives': 1024,
        'bank_limit_bytes': 500000000, 'stages': list(STAGES),
        'report_pairs': [list(p) for p in PAIRS], 'original_prepared_inputs_retained': 1000}
    for name, expected in required.items():
        _need(amendment.get(name) == expected, '800-scope amendment differs: ' + name)
    config_path = spec.ROOT / 'run_config.json'
    _need(sha_file(config_path) == amendment['original_run_config_sha256'], 'Original run_config changed')
    _need(read_json(config_path)['identity'] == CORE_IDENTITY, 'Original scientific identity differs')
    master = spec.ROOT / 'inputs/build.jsonl'
    validation = spec.ROOT / 'inputs/validation.jsonl'
    _need(sha_file(master) == amendment['build_input_sha256'] and
          sha_file(validation) == amendment['validation_input_sha256'], 'Original input JSONL changed')
    rows = _rows(master)
    _need(len(rows) == 1000 and len({r['id'] for r in rows}) == 1000, 'Master1000 inputs incomplete')
    active = [r for r in rows if r['stage_rank'] <= 100]
    _need(len(active) == 800 and len({r['id'] for r in active}) == 800 and
          Counter(r['category'] for r in active) == Counter({c: 100 for c in CATEGORIES}), 'Active800 quota differs')
    active_path = Path(amendment['active_build_manifest_path'])
    _need(sha_file(active_path) == amendment['active_build_manifest_sha256'], 'Active input manifest changed')
    declared = read_json(active_path)
    _need(declared['source_sha256'] == amendment['build_input_sha256'] and
          Path(declared['source']).resolve() == master.resolve(), 'Active manifest source differs')
    keys = ('id', 'category', 'document_group', 'input_ids_sha256', 'stage_rank')
    actual = {r['id']: {k: r[k] for k in keys} for r in active}
    selected = {r['id']: r for r in declared['requests']}
    _need(len(declared['requests']) == len(selected) == 800 and actual == selected, 'Active manifest membership differs')
    stage_manifest = spec.ROOT / 'collection/build/trace_manifest_0800.json'
    _need(sha_file(stage_manifest) == amendment['stage_manifest_sha256'], 'Native800 collection changed')
    return {'amendment': amendment, 'amendment_path': path,
        'amendment_sha256': sha_file(path), 'scope_identity': digest(amendment),
        'active_path': active_path, 'active_inputs': active,
        'export_path': path.parent / 'export_complete.json'}


def _check_export(spec, scope_context):
    proof = read_json(scope_context['export_path'])
    expected = {'passed': True, 'final_stage': 800, 'build_requests': 800,
        'validation_requests': 80, 'representatives': 1024,
        'scope_identity': scope_context['scope_identity'], 'original_science_identity': CORE_IDENTITY,
        'amendment_sha256': scope_context['amendment_sha256']}
    for name, value in expected.items():
        _need(proof.get(name) == value, '800-bank export differs: ' + name)
    selection_path = spec.ROOT / 'selection/800/complete.json'
    selected = read_json(selection_path)
    _need(selected.get('passed') is True and proof['selection_complete_sha256'] == sha_file(selection_path)
          and proof['selection_binding_id'] == selected['binding_id'], '800 selection/export binding differs')
    manifest_path = spec.ROOT / 'bank_1024/manifest.json'
    manifest = read_json(manifest_path)
    _need(sha_file(manifest_path) == proof['bank_manifest_sha256'] and
          manifest['binding'] == selected['binding_id'], 'Final800 bank manifest differs')
    _need(proof['bank_directory_bytes'] <= 500000000, 'Final800 exported bank exceeds500MB')
    return proof


def report_800(lease=None):
    from . import wildchat_spec as spec
    from .wildchat_report import (METRICS, read_metrics, per_request, category_equal, bootstrap_draws,
        intervals, paired_comparison, validation_coverage, coverage_requests, collection_costs)
    from .wildchat_bank import _csv, _directory_bytes, memory_snapshot
    check_lease(lease)
    scope_context = _scope800_context(spec)
    export = _check_export(spec, scope_context)
    started = time.perf_counter()
    folder = spec.ROOT / 'report'
    folder.mkdir(parents=True, exist_ok=True)
    stages, metrics, coverage, selections = {}, {}, {}, {}
    source_receipts = {str(scope_context['amendment_path']): scope_context['amendment_sha256'],
        str(scope_context['active_path']): scope_context['amendment']['active_build_manifest_sha256'],
        str(spec.ROOT / 'run_config.json'): scope_context['amendment']['original_run_config_sha256'],
        str(scope_context['export_path']): sha_file(scope_context['export_path']),
        str(Path(__file__)): sha_file(__file__),
        str(Path(__file__).with_name('wildchat_report.py')): sha_file(Path(__file__).with_name('wildchat_report.py'))}
    for stage in STAGES:
        check_lease(lease)
        validation = spec.ROOT / 'validation' / str(stage)
        selection = spec.ROOT / 'selection' / str(stage)
        for source in (validation / 'complete.json', selection / 'complete.json'):
            if not read_json(source).get('passed'):
                raise ValueError('All three active stages must complete before the800-scope report')
            source_receipts[str(source)] = sha_file(source)
        proof = read_json(validation / 'complete.json')
        if sha_file(validation / 'by_request_layer.csv') != proof['metrics_sha256']:
            raise ValueError('Stage accuracy metrics changed')
        metrics[stage] = read_metrics(validation / 'by_request_layer.csv')
        stages[stage] = per_request(metrics[stage])
        selections[stage] = read_json(selection / 'selection.json')
        coverage[stage] = selections[stage]['coverage_summary']['layers']
    draws = bootstrap_draws(stages[STAGES[0]], repetitions=2000, seed=17)
    atomic_json(folder / 'bootstrap_request_ids.json', {
        'seed': 17, 'repetitions': 2000, 'unit': 'whole request within category',
        'category_equal': True, 'draws': draws})
    summaries, request_rows, layer_rows, category_rows = [], [], [], []
    for stage in STAGES:
        check_lease(lease)
        for scope in ('main', 'cold'):
            requests = per_request(metrics[stage], scope)
            result = intervals(requests, draws)
            summaries.append({'stage_requests': stage, 'scope': scope,
                'validation_requests': len(requests),
                'requests_with_main_events': sum(r['recall_at6'] is not None for r in requests.values()),
                'events': sum(r['events'] for r in metrics[stage] if r['scope'] == scope),
                **{f'{metric}_{field}': value for metric in METRICS
                   for field, value in result[metric].items()}})
            for rid, row in sorted(requests.items()):
                request_rows.append({'stage_requests': stage, 'request_id': rid, 'scope': scope, **row})
            for category in CATEGORIES:
                members = [row for row in requests.values() if row['category'] == category]
                category_rows.append({'stage_requests': stage, 'scope': scope, 'category': category,
                    'requests_total': len(members),
                    'requests_valid': sum(r['recall_at6'] is not None for r in members),
                    **{metric: statistics.mean(r[metric] for r in members if r[metric] is not None)
                       if any(r[metric] is not None for r in members) else None for metric in METRICS}})
            for layer in LAYERS:
                values = per_request(metrics[stage], scope, layer)
                result = intervals(values, draws)
                layer_rows.append({'stage_requests': stage, 'scope': scope, 'target_layer': layer,
                    **{f'{metric}_{field}': value for metric in METRICS
                       for field, value in result[metric].items()}})
    comparisons = []
    for earlier, later in PAIRS:
        for scope in ('main', 'cold'):
            result = paired_comparison(per_request(metrics[earlier], scope),
                                       per_request(metrics[later], scope), draws)
            for metric, value in result.items():
                comparisons.append({'earlier_stage': earlier, 'later_stage': later,
                                    'scope': scope, 'metric': metric, **value})
    all_request_layer = [dict(row, stage_requests=stage)
                         for stage in STAGES for row in metrics[stage]]
    _csv(folder / 'quality_summary.csv', summaries)
    _csv(folder / 'accuracy_by_request.csv', request_rows)
    _csv(folder / 'accuracy_by_request_layer.csv', all_request_layer)
    _csv(folder / 'accuracy_by_layer.csv', layer_rows)
    _csv(folder / 'accuracy_by_category.csv', category_rows)
    _csv(folder / 'stage_differences.csv', comparisons)
    _csv(folder / 'coverage_by_layer.csv', [dict(row, stage_requests=stage)
                                          for stage in STAGES for row in coverage[stage]])
    fixed_rows, fixed_summaries, fixed_layers, fixed_categories = {}, [], [], []
    for stage in STAGES:
        check_lease(lease)
        fixed_rows[stage] = validation_coverage(spec.ROOT, stage, metrics[stage],
                                               guard=lambda: check_lease(lease))
        for scope in ('main', 'cold'):
            values = coverage_requests(fixed_rows[stage], scope)
            result = intervals(values, draws, ('cos_mean', 'distance_mean'))
            fixed_summaries.append({'stage_requests': stage, 'scope': scope,
                'validation_requests': len(values),
                'requests_with_defined_coverage': sum(row['cos_mean'] is not None for row in values.values()),
                'cos_mean': result['cos_mean']['mean'],
                'cos_ci_low': result['cos_mean']['ci_low'], 'cos_ci_high': result['cos_mean']['ci_high'],
                'distance_mean': result['distance_mean']['mean'],
                'distance_ci_low': result['distance_mean']['ci_low'],
                'distance_ci_high': result['distance_mean']['ci_high'],
                'valid_bootstrap_draws': result['cos_mean']['valid_bootstrap_draws'],
                'weighting': 'target layers equal within request; requests equal within category; eight categories equal'})
            for layer in LAYERS:
                layer_values = coverage_requests(fixed_rows[stage], scope, layer)
                fixed_layers.append({'stage_requests': stage, 'scope': scope, 'target_layer': layer,
                    'cos_mean': category_equal(layer_values, 'cos_mean'),
                    'distance_mean': category_equal(layer_values, 'distance_mean'),
                    'requests_with_defined_coverage': sum(row['cos_mean'] is not None for row in layer_values.values())})
            for category in CATEGORIES:
                members = [row for row in values.values() if row['category'] == category]
                fixed_categories.append({'stage_requests': stage, 'scope': scope, 'category': category,
                    'requests_total': len(members),
                    'requests_valid': sum(row['cos_mean'] is not None for row in members),
                    **{metric: statistics.mean(row[metric] for row in members if row[metric] is not None)
                       if any(row[metric] is not None for row in members) else None
                       for metric in ('cos_mean', 'distance_mean')}})
    fixed_differences = []
    for earlier, later in PAIRS:
        for scope in ('main', 'cold'):
            result = paired_comparison(coverage_requests(fixed_rows[earlier], scope),
                coverage_requests(fixed_rows[later], scope), draws, ('cos_mean', 'distance_mean'))
            for metric, value in result.items():
                fixed_differences.append({'earlier_stage': earlier, 'later_stage': later,
                                         'scope': scope, 'metric': metric, **value})
    _csv(folder / 'validation_coverage_by_request_layer.csv',
         [row for stage in STAGES for row in fixed_rows[stage]])
    _csv(folder / 'validation_coverage_summary.csv', fixed_summaries)
    _csv(folder / 'validation_coverage_by_layer.csv', fixed_layers)
    _csv(folder / 'validation_coverage_by_category.csv', fixed_categories)
    _csv(folder / 'validation_coverage_stage_differences.csv', fixed_differences)
    capture_requests, capture_phases, capture_summary, capture_sources = collection_costs(
        spec.ROOT, STAGES, guard=lambda: check_lease(lease))
    source_receipts.update(capture_sources)
    _csv(folder / 'collection_costs_by_request.csv', capture_requests)
    _csv(folder / 'collection_costs_by_stage.csv', capture_phases)
    capture_by_stage = {row['stage_requests']: row for row in capture_phases if row['collection_kind'] == 'build'}
    costs = []
    for stage in STAGES:
        selected = read_json(spec.ROOT / 'selection' / str(stage) / 'complete.json')
        evaluated = read_json(spec.ROOT / 'validation' / str(stage) / 'complete.json')
        costs.append({'stage_requests': stage, 'candidate_count': selected['candidate_count'],
            'representatives': selected['representatives'],
            'representative_request_count': selections[stage]['representative_request_count'],
            'selection_this_successful_attempt_s': selected['elapsed_s'],
            'validation_this_successful_attempt_s': evaluated['elapsed_s'],
            'candidate_key_bytes': selections[stage]['candidate_key_bytes'],
            'selection_peak_rss_bytes': selections[stage]['memory']['peak_rss_bytes'],
            'validation_peak_rss_bytes': evaluated['memory']['peak_rss_bytes'],
            'operational_bank_tensor_bytes': evaluated['bank_numeric_bytes'],
            **{field: capture_by_stage.get(stage, {}).get(field) for field in (
                'accepted_cumulative_capture_wall_s', 'accepted_new_stage_capture_wall_s',
                'latest_successful_worker_wall_s', 'latest_worker_setup_s',
                'sampled_gpu_peak_bytes', 'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes')}})
    _csv(folder / 'costs_and_storage.csv', costs)
    check_lease(lease)
    _plots(folder, summaries, layer_rows, coverage, fixed_summaries, fixed_layers)
    final_manifest = read_json(spec.ROOT / 'bank_1024' / 'manifest.json')
    final_size = _directory_bytes(spec.ROOT / 'bank_1024')
    final_selection = selections[FINAL_STAGE]
    input_path = spec.ROOT / 'inputs' / 'build.jsonl'
    inputs = scope_context['active_inputs']
    sampling_path = spec.ROOT / 'inputs' / 'sampling_audit.json'
    sampling = read_json(sampling_path)
    source_receipts[str(sampling_path)] = sha_file(sampling_path)
    review_audit = sampling['semantic_review']
    quotas = {category: sum(r['category'] == category for r in inputs) for category in CATEGORIES}
    main = {r['stage_requests']: r for r in summaries if r['scope'] == 'main'}
    lines = ['# WildChat八类请求：BF16固定粗库', '',
        f'模型：DeepSeek-V2-Lite Base，revision `{spec.REVISION}`。',
        f'数据：`{spec.DATA_REPO}@{spec.DATA_REVISION}`；seed17、英文首轮完整输入、512 Token上限。',
        '本轮使用800条建库和80条验证，各类100＋10；均来自已去重隔离的有界候选池，不是全WildChat均匀样本。',
        '固定版本86片已扫描完毕，规则初筛交流候选516组；用户批准使用该池，其余七类仍至少1000组。'
        '初筛数量与逐条语义复核后的正式输入数量分开记录。',
        f'原1000＋80正式输入准备阶段逐条语义复核记录{review_audit["reviewed_inputs"]}条；'
        f'原抽样槽位替换{len(review_audit["replacements"])}条，保留每类配额、划分和阶段序号。'
        '仅依据输入完整性和主任务判断，不使用模型输出；审阅标签不等于人工金标准。',
        '原1080条正式输入与相关复核证据完整保留；本轮取stage_rank≤100的800条建库和同一80条验证，不将原复核数改写为880。',
        '用户已取消原1000阶段及追加200条采集；原run_config与master1000输入保持不变，当前报告只评价200／400／800三个阶段。',
        f'原科学身份：`{CORE_IDENTITY}`；800范围身份：`{scope_context["scope_identity"]}`；修订文件SHA：`{scope_context["amendment_sha256"]}`。', '',
        '## 数量与存储', '',
        '| 类别 | 建库请求 | 验证请求 |', '|---|---:|---:|']
    for category in CATEGORIES:
        lines.append(f'| {spec.CATEGORY_LABELS[category]} | {quotas[category]} | 10 |')
    lines += ['', f'800请求阶段共有{final_selection["source_counts"]["recorded_decode"]:,}次真实decode，'
        f'{final_selection["source_counts"]["eligible_candidates"]:,}条完整合法候选（历史终点u≥1）。',
        f'1024条真实Token代表来自{final_selection["representative_request_count"]}个请求。'
        f'裸载荷{final_manifest["bare_payload_bytes"]:,} B；含状态的数值张量'
        f'{final_manifest["numerical_tensor_bytes"]:,} B；最终自含目录{final_size:,} B。',
        'a/m原始BF16、两路FP32键；未量化、未降维、未平均不同历史输出。'
        '数值张量大小不等于进程RSS或显存；本轮固定库CPU回放无GPU常驻银行。', '',
        '## 固定验证结果', '',
        '| 建库请求 | Recall@6 | 完整集合命中率 | 回退率 |', '|---:|---:|---:|---:|']
    for stage in STAGES:
        row = main[stage]
        def percentage(name):
            return '未测' if row[name] is None else f'{row[name] * 100:.5f}%'
        lines.append(f'| {stage} | {percentage("recall_at6_mean")} | {percentage("exact_set_mean")} | {percentage("fallback_mean")} |')
    lines += ['', '主集排除首decode；首步单列。先请求内按目标层等权，再请求与八类等权。'
        '区间使用2000次分层整请求bootstrap，同一组重采样用于所有阶段。零事件保留缺失，不补零。',
        '覆盖采用固定FP64精确lazy覆盖增益贪心，未使用k-center；所有阶段1024条，'
        '频数只描述本批八类均衡数据，不加入查询分数。',
        '验证保持当前CPU单次局部联合检索、同一历史行配对、两次BF16残差相加和gamma-only Gate；'
        '真实标签来自模型原生Gate。本轮未启用在线细库。', '',
        '## 增加候选请求是否有帮助', '']
    for comparison in comparisons:
        if comparison['scope'] == 'main' and comparison['metric'] == 'recall_at6':
            mean, low, high = (comparison[k] for k in ('mean', 'ci_low', 'ci_high'))
            if mean is None:
                lines.append(f'- {comparison["earlier_stage"]}→{comparison["later_stage"]}：缺少合法共同请求。')
            elif low is None or high is None:
                lines.append(f'- {comparison["earlier_stage"]}→{comparison["later_stage"]}：Recall差值'
                    f'{mean * 100:+.5f}个百分点；有效重采样不足，95%区间未定义。')
            else:
                direction = '区间跨零，增益证据不足' if low <= 0 <= high else ('区间支持提升' if low > 0 else '区间支持下降')
                lines.append(f'- {comparison["earlier_stage"]}→{comparison["later_stage"]}：Recall差值'
                    f'{mean * 100:+.5f}个百分点，95%区间[{low * 100:+.5f}, {high * 100:+.5f}]；{direction}。')
    near_start = statistics.mean(row['weighted_cos_mean'] for row in coverage[200])
    near_end = statistics.mean(row['weighted_cos_mean'] for row in coverage[FINAL_STAGE])
    lines += ['', f'建库候选自覆盖的逐层加权平均联合相似度：200请求{near_start:.6f}，800请求{near_end:.6f}。'
        '候选集合本身不同，因此此差值不能单独证明验证覆盖改善；固定验证的最近代表分数另见请求／层表。', '',
        '## 同一80请求的验证覆盖', '',
        '| 建库请求 | 最近代表联合相似度 | 平均距离 | 有定义覆盖的请求 |', '|---:|---:|---:|---:|']
    for row in fixed_summaries:
        if row['scope'] != 'main':
            continue
        def number(value):
            return '未定义' if value is None else f'{value:.6f}'
        lines.append(f'| {row["stage_requests"]} | {number(row["cos_mean"])} | '
                     f'{number(row["distance_mean"])} | {row["requests_with_defined_coverage"]}/80 |')
    lines += ['', '这是固定独立验证请求在目标Gate投影、中心化、单位化后的最近代表联合余弦，'
        '不是原始a/m向量相似度，也不同于变化候选集的自覆盖。'
        '逐请求／层文件保留实际分数的p05、中位数、p95和未定义数量；不以0代替缺失。']
    for row in fixed_differences:
        if row['earlier_stage'] == 200 and row['later_stage'] == FINAL_STAGE and row['scope'] == 'main' and row['metric'] == 'cos_mean':
            if row['mean'] is None:
                lines.append('固定验证覆盖差值缺少合法共同请求，未定义。')
            elif row['ci_low'] is None or row['ci_high'] is None:
                lines.append(f'800−200请求的固定验证联合相似度差值为{row["mean"]:+.6f}；有效重采样不足，区间未定义。')
            else:
                lines.append(f'800−200请求的固定验证联合相似度差值为{row["mean"]:+.6f}，'
                    f'95%请求级配对区间[{row["ci_low"]:+.6f}, {row["ci_high"]:+.6f}]。')
    def measured(value):
        return '未测' if value is None else str(value)
    lines += ['', '## 成本与边界', '',
        '采集、离线选点、验证和初始化耗时分开保存；选点初始增益含全候选两两运算，'
        '仅分块而不保存N×N矩阵。恢复前失败尝试及进度收据保留，成功尝试耗时不冒充整轮总墙钟。',
        '采集成本表从现有setup、memory和逐请求元数据派生。建库阶段同时给累计与新增请求成本，'
        '本轮三个阶段对每份已提交轨迹仅计一次，避免嵌套200/400/800重复相加；取消的1000阶段不纳入成本。'
        '模型加载包含在setup中，CPU键构建包含在逐请求采集中；未单独测量的拆分列留空并说明原因。',
        f'已提交轨迹的唯一请求采集墙钟合计：{measured(capture_summary["accepted_unique_request_capture_wall_s"])}秒；'
        f'实际GPU采样峰值：{measured(capture_summary["sampled_gpu_peak_bytes"])} B，'
        f'PyTorch allocated/reserved峰值分别为{measured(capture_summary["gpu_peak_allocated_bytes"])}/'
        f'{measured(capture_summary["gpu_peak_reserved_bytes"])} B。这些有限频率采样不构成瞬时硬隔离证明。',
        '所有预测值来自真实代表，同一代表ID提供配对m/a。高覆盖或本批准确率不能外推到全WildChat、'
        '全部任务、其他模型，也不能解释成专家预取或真实推理加速。', '',
        '报告入口：`python3 -m moe_am.coarse_800_report --lease-path <当前受保护CPU租约>`；'
        '进度可读取`python3 -m moe_am.wildchat_coarse status`。'
        '勿用原wildchat_coarse run恢复已取消的1000阶段；已封存阶段按身份和文件摘要复用。']
    (folder / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    atomic_json(folder / 'setup_and_memory.json', {'passed': True,
        'source_receipts': source_receipts, 'bootstrap_seed': 17, 'repetitions': 2000,
        'identity': CORE_IDENTITY, 'scope_identity': scope_context['scope_identity'],
        'amendment_sha256': scope_context['amendment_sha256'], 'scope_stages': list(STAGES),
        'scope_pairs': [list(p) for p in PAIRS], 'active_build_requests': 800,
        'master_prepared_build_requests': 1000, 'validation_requests': 80, 'export_receipt': export,
        'bootstrap_scope': 'whole requests stratified by category, layers retained',
        'operational_bank': final_manifest, 'bank_directory_bytes': final_size,
        'collection_cost_summary': capture_summary, 'collection_phase_costs': capture_phases,
        'report_memory': memory_snapshot(), 'report_elapsed_s': time.perf_counter() - started,
        'timing_scope': 'collection/selection/evaluation construction costs only; no online or full-system benchmark'})
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != 'publication.json')
    proof = {'passed': True, 'at': now(), 'sources': source_receipts,
             'identity': CORE_IDENTITY, 'scope_identity': scope_context['scope_identity'],
             'amendment_sha256': scope_context['amendment_sha256'], 'stages': list(STAGES),
             'pairs': [list(p) for p in PAIRS], 'final_stage': FINAL_STAGE,
             'outputs': {p.name: sha_file(p) for p in files}, 'elapsed_s': time.perf_counter() - started}
    atomic_json(folder / 'publication.json', proof)
    return proof


def _plots(folder, summaries, layer_rows, coverage,
           validation_coverage_summary=None, validation_coverage_layers=None):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    from . import wildchat_spec as spec
    if not spec.FONT.is_file():
        raise ValueError('Installed Chinese font required')
    plt.rcParams['svg.fonttype'] = 'path'
    fontManager.addfont(str(spec.FONT))
    font = FontProperties(fname=str(spec.FONT))
    plt.rcParams['font.family'] = font.get_name()
    rows = [r for r in summaries if r['scope'] == 'main']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ('recall_at6', 'exact_set'), ('专家召回率', '完整集合命中率')):
        x = [r['stage_requests'] for r in rows]
        y = [100 * r[metric + '_mean'] if r[metric + '_mean'] is not None else np.nan for r in rows]
        low = [100 * r[metric + '_ci_low'] if r[metric + '_ci_low'] is not None else np.nan for r in rows]
        high = [100 * r[metric + '_ci_high'] if r[metric + '_ci_high'] is not None else np.nan for r in rows]
        ax.plot(x, y, 'o-', color='#d95f02')
        ax.fill_between(x, low, high, color='#d95f02', alpha=.15)
        ax.set_xticks(list(STAGES))
        ax.set_xlabel('建库请求数', fontproperties=font)
        ax.set_ylabel('百分比', fontproperties=font)
        ax.set_title(title, fontproperties=font)
        ax.grid(alpha=.2)
    fig.savefig(folder / 'stage_accuracy.svg')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    colors = ('#1b9e77', '#7570b3', '#d95f02', '#e7298a')
    for stage, color in zip(STAGES, colors):
        rows = [r for r in layer_rows if r['scope'] == 'main' and r['stage_requests'] == stage]
        axes[0].plot([r['target_layer'] for r in rows],
            [100 * r['recall_at6_mean'] if r['recall_at6_mean'] is not None else np.nan for r in rows],
            label=str(stage), color=color)
        axes[1].plot([r['layer'] for r in coverage[stage]],
                     [r['weighted_cos_mean'] for r in coverage[stage]], label=str(stage), color=color)
    for ax, title, ylabel in zip(axes, ('固定验证的分层召回率', '建库候选的分层覆盖'), ('召回率（百分比）', '联合余弦相似度')):
        ax.set_xlabel('物理目标层', fontproperties=font)
        ax.set_ylabel(ylabel, fontproperties=font)
        ax.set_title(title, fontproperties=font)
        ax.set_xticks([2, 12, 25, 26])
        ax.legend(title='建库请求数', prop=font, title_fontproperties=font)
        ax.grid(alpha=.2)
    fig.savefig(folder / 'layer_accuracy_and_coverage.svg')
    plt.close(fig)
    if validation_coverage_summary is not None and validation_coverage_layers is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        rows = [row for row in validation_coverage_summary if row['scope'] == 'main']
        def numeric(value):
            return np.nan if value is None else value
        x = [row['stage_requests'] for row in rows]
        y = [numeric(row['cos_mean']) for row in rows]
        low = [numeric(row['cos_ci_low']) for row in rows]
        high = [numeric(row['cos_ci_high']) for row in rows]
        axes[0].plot(x, y, 'o-', color='#d95f02')
        axes[0].fill_between(x, low, high, alpha=.15, color='#d95f02')
        axes[0].set_xticks(list(STAGES))
        axes[0].set_xlabel('建库请求数', fontproperties=font)
        axes[0].set_ylabel('最近代表联合余弦相似度', fontproperties=font)
        axes[0].set_title('固定八类验证请求的覆盖', fontproperties=font)
        for stage, color in zip(STAGES, colors):
            rows = [row for row in validation_coverage_layers
                    if row['stage_requests'] == stage and row['scope'] == 'main']
            axes[1].plot([row['target_layer'] for row in rows],
                         [numeric(row['cos_mean']) for row in rows], label=str(stage), color=color)
        axes[1].set_xticks([2, 12, 25, 26])
        axes[1].set_xlabel('物理目标层', fontproperties=font)
        axes[1].set_ylabel('最近代表联合余弦相似度', fontproperties=font)
        axes[1].set_title('同一验证集的逐层覆盖', fontproperties=font)
        axes[1].legend(title='建库请求数', prop=font, title_fontproperties=font)
        for ax in axes:
            ax.grid(alpha=.2)
        fig.savefig(folder / 'fixed_validation_coverage.svg')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    result = report_800(lease=args.lease_path)
    print(json.dumps({'passed': True, 'scope_identity': result['scope_identity'],
        'amendment_sha256': result['amendment_sha256'], 'stages': list(STAGES)}))


if __name__ == '__main__':
    main()
