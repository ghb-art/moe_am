"""Verified Chinese report for the 1--26-layer coarse-bank experiment.

This module is inert on import.  The live entry point requires all original
stage receipts, the combined dual-worker marker, and exact artifact hashes;
it must never generate data for missing measurements.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .common import check_lease, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary', 'translation', 'planning', 'chat')
ARMS = ('baseline_coarse_only', 'candidate_coarse_only', 'baseline_fifo64', 'candidate_fifo64')
SPANS = ('layer1', 'layers2_26', 'layers1_26')
METRICS = ('recall_at_6', 'exact_match', 'fallback_rate')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, name, *, probability=False):
    if value in ('', None):
        raise ValueError('Missing required measurement: ' + name)
    x = float(value)
    if not math.isfinite(x) or (probability and not 0 <= x <= 1):
        raise ValueError('Invalid measurement: ' + name)
    return x


def _csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _entry_map(rows, fields):
    out = {}
    for row in rows:
        key = tuple(row.get(k) for k in fields)
        require(None not in key and key not in out, 'Missing or duplicate aggregate row')
        out[key] = row
    return out


def _population_lines(selection):
    p = selection.get('population', {})
    rows, categories = p.get('requests'), p.get('by_category')
    require(p.get('source_requests') == 800 and isinstance(rows, list) and len(rows) == 800
            and isinstance(categories, dict) and set(categories) == set(CATEGORIES),
            'Request-level candidate population audit missing')
    require(len({r.get('request_id') for r in rows}) == 800
            and all(isinstance(r.get('request_id'), str) and r['request_id'] for r in rows),
            'Candidate population request IDs differ')
    require(sum(r.get('final_eligible_candidates', -1) for r in rows) == selection.get('valid_count')
            and sum(r.get('final_eligible_candidates', -1) > 0 for r in rows) == p.get('final_eligible_requests')
            and sum(r.get('final_eligible_candidates', -1) == 0 for r in rows) == p.get('zero_candidate_requests'),
            'Candidate population totals differ')
    labels = {'decode_lt_2':'decode不足2步', 'source_layers_2_26_filter':'第2–26层源轨迹过滤',
              'layer1_or_normalized_key_filter':'第1层或检索键过滤'}
    zero = [r for r in rows if r['final_eligible_candidates'] == 0]
    require(all(r.get('zero_candidate_reason') in labels for r in zero), 'Missing zero-candidate reason')
    lines = ['', '## 建库请求及有效候选', '',
             f'原始请求 {p["source_requests"]}；筛选后有候选的请求 {p["final_eligible_requests"]}；'
             f'无候选请求 {p["zero_candidate_requests"]}。请求权重只分配给有合法候选的请求。',
             '每条请求的decode步数、过滤前后候选数量与过滤诊断保存在 selection.json 的 population.requests。', '',
             '| 类别 | 原始请求 | 有历史位置的请求 | 原轨迹过滤后有候选 | 全部过滤后有候选 | 无候选 | 过滤前候选数 | 最终候选数 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for category in CATEGORIES:
        c = categories[category]
        relevant = [r for r in rows if r.get('category') == category]
        require(c.get('source_requests') == len(relevant)
                and c.get('final_eligible_requests') == sum(r['final_eligible_candidates'] > 0 for r in relevant)
                and c.get('final_zero_requests') == sum(r['final_eligible_candidates'] == 0 for r in relevant)
                and c.get('possible_candidates') == sum(r['possible_candidates'] for r in relevant)
                and c.get('final_eligible_candidates') == sum(r['final_eligible_candidates'] for r in relevant),
                'Candidate population category counts differ')
        lines.append(f'| {category} | {c["source_requests"]} | {c["requests_with_history_position"]} | '
                     f'{c["source_eligible_requests"]} | {c["final_eligible_requests"]} | '
                     f'{c["final_zero_requests"]} | {c["possible_candidates"]} | {c["final_eligible_candidates"]} |')
    if zero:
        lines += ['', '无候选请求：']
        lines += [f'- {r["request_id"]}（{r["category"]}）：{labels[r["zero_candidate_reason"]]}；'
                  f'decode {r["recorded_decode"]} 步。' for r in zero]
    return lines


def render(selection, coverage, cpu, summary_rows, paired_rows, storage):
    """Format only complete measurements, with explicit baseline and scope."""
    n = selection.get('selected_count')
    counts = selection.get('selected_by_category')
    require(selection.get('passed') is True and type(n) is int and 1 <= n <= 1000
            and isinstance(counts, dict) and set(counts) == set(CATEGORIES)
            and all(type(counts[c]) is int and counts[c] >= 25 for c in CATEGORIES)
            and sum(counts.values()) == n, 'Selection capacity or category quota differs')
    require(coverage.get('reference') == .15 and set(coverage.get('by_category', {})) == set(CATEGORIES)
            and [x.get('layer') for x in coverage.get('by_layer', [])] == list(range(1, 27)),
            'Coverage reference, category or physical-layer axis differs')
    require(cpu.get('passed') is True and cpu.get('requests') == 80
            and cpu.get('cuda_initialized') is False and cpu.get('model_forward') is False,
            'CPU evaluation provenance differs')
    sources = cpu.get('source_hashes', {})
    source_names = ('build_manifest_sha256', 'validation_manifest_sha256', 'baseline_selection_sha256',
                    'candidate_selection_sha256', 'token_dictionary_sha256')
    require(isinstance(sources, dict) and all(isinstance(sources.get(k), str)
            and re.fullmatch(r'[0-9a-f]{64}', sources[k]) for k in source_names),
            'Pinned source identities are missing')
    banks = cpu.get('banks', {})
    require(banks.get('baseline', {}).get('records') == 1000
            and banks.get('candidate', {}).get('records') == n,
            'Reported bank capacity differs from evaluated data')
    summary = _entry_map(summary_rows, ('arm', 'scope', 'layer_span', 'category'))
    paired = _entry_map(paired_rows, ('mode', 'scope', 'layer_span', 'metric'))
    lines = ['# 第1–26层：1000条热点与覆盖粗库', '',
             f'新库 {n} 条，旧基线1000条；第1层使用当前Token embedding与a0，读取同一历史行的dense m0和a1。',
             '800条八类均衡WildChat建库；原80条验证请求曾用于此前实验，属于开发对照，非全新独立确认。',
             '真实路由由原生模型提供；本报告是已有轨迹上的预测质量回放，不报告真实GPU吞吐或预取加速。', '',
             '## 请求与目标层等权预测质量', '',
             '主集排除首decode；各类别内请求等权，最后八类等权。每格为Recall@6 / 完整Top-6命中 / 回退率。', '',
             '| 阶段 | 目标层 | 旧库仅粗库 | 新库仅粗库 | 旧库＋FIFO64 | 新库＋FIFO64 |',
             '|---|---|---:|---:|---:|---:|']
    display = {'main':'主集', 'first_decode':'首decode', 'layer1':'第1层',
               'layers2_26':'第2–26层', 'layers1_26':'第1–26层'}
    for scope in ('main', 'first_decode'):
        for span in SPANS:
            cells = []
            for arm in ARMS:
                r = summary.get((arm, scope, span, 'all'))
                require(r is not None and int(r['requests']) > 0, 'Missing aggregate request scope')
                vals = [_number(r[m], m, probability=True) for m in METRICS]
                cells.append(' / '.join(f'{v*100:.3f}%' for v in vals))
            lines.append('| ' + ' | '.join((display[scope], display[span], *cells)) + ' |')
    lines += ['', '## 新库减旧库：请求级配对95%区间', '',
              '按类别分层、整请求重采样2000次，seed=17；不将Token或各层当作独立请求。', '',
              '| 阶段 | 目标层 | 对照 | 指标 | 差值及95%区间（百分点） | 有效请求 |',
              '|---|---|---|---|---:|---:|']
    metric_label={'recall_at_6':'Recall@6','exact_match':'完整Top-6','fallback_rate':'回退率'}
    for scope in ('main', 'first_decode'):
        for span in SPANS:
            for mode in ('coarse_only', 'fifo64'):
                for metric in METRICS:
                    r = paired.get((mode, scope, span, metric))
                    require(r is not None and int(r.get('draws', 0)) == 2000
                            and int(r.get('seed', -1)) == 17 and int(r['paired_requests']) > 0,
                            'Missing or improperly sampled paired statistic')
                    base = _number(r['baseline'], 'baseline', probability=True)
                    new = _number(r['candidate'], 'candidate', probability=True)
                    delta = _number(r['difference'], 'difference')
                    lo, hi = (_number(r[k], k) for k in ('ci95_low', 'ci95_high'))
                    require(abs(delta - (new-base)) < 1e-10 and lo <= hi,
                            'Paired effect arithmetic differs')
                    lines.append(f'| {display[scope]} | {display[span]} | {mode} | {metric_label[metric]} | '
                                 f'{delta*100:+.3f} [{lo*100:+.3f}, {hi*100:+.3f}] | {r["paired_requests"]} |')
    overall = coverage.get('overall', {})
    require(type(overall.get('total')) is int and type(overall.get('missing')) is int
            and type(overall.get('at_or_above_reference')) is int,
            'Coverage counts missing')
    def pct(v):
        return '未测' if v is None else f'{_number(v, "coverage fraction", probability=True)*100:.3f}%'
    def cosine(v):
        return '未测' if v is None else f'{_number(v, "cosine"):.4f}'
    lines += ['', '## 0.15覆盖参照', '',
              '选点的覆盖增益允许跨类别覆盖；八类按既定权重和每类至少25条的配额处理。',
              '下列0.15诊断则只比较同类、非同请求及非同源组；整轨迹以同一代表的26层平均计算。'
              '两种覆盖口径不同，0.15不是入库或准确率门槛。',
              f'总候选 {overall["total"]}，未找到合法代表 {overall["missing"]}，达到参照 {overall["at_or_above_reference"]}；'
              f'请求加权达到比例 {pct(overall.get("weighted_fraction_at_or_above"))}。', '',
              '| 类别 | 选中 | 覆盖候选 | 达到0.15 | 请求加权比例 | P05 | 中位数 | P95 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for category in CATEGORIES:
        row = coverage['by_category'][category]
        lines.append(f'| {category} | {counts[category]} | {row["total"]} | {row["at_or_above_reference"]} | '
                     f'{pct(row.get("weighted_fraction_at_or_above"))} | {cosine(row.get("p05"))} | '
                     f'{cosine(row.get("median"))} | {cosine(row.get("p95"))} |')
    lines += ['', '| 物理层 | 可覆盖候选 | 无合法代表 | 请求加权≥0.15 | P05 | 中位数 | P95 |',
              '|---:|---:|---:|---:|---:|---:|---:|']
    for row in coverage['by_layer']:
        lines.append(f'| {row["layer"]} | {row["valid"]} | {row["missing"]} | '
                     f'{pct(row.get("weighted_fraction_at_or_above"))} | {cosine(row.get("p05"))} | '
                     f'{cosine(row.get("median"))} | {cosine(row.get("p95"))} |')
    lines += ['', '逐层覆盖允许各层选不同代表；整轨迹覆盖使用同一代表，二者不能混同。', '',
              ]
    lines += _population_lines(selection)
    lines += ['', '## 数据与存储', '']
    for name, label in (('baseline','旧库'), ('candidate','新库')):
        bank = banks[name]
        require(type(bank.get('numeric_payload_bytes')) is int and type(bank.get('padding_bytes')) is int,
                'Measured bank bytes are missing')
        lines.append(f'- {label}：{bank["records"]}条；回放数组数值载荷 {bank["numeric_payload_bytes"]:,} 字节，'
                     f'其中物理轴对齐填充 {bank["padding_bytes"]:,} 字节。')
    require(isinstance(storage, dict) and all(type(storage.get(k)) is int and storage[k] >= 0
            for k in ('new_bytes', 'global_bytes', 'free_bytes')), 'Measured output/storage bytes are missing')
    lines += ['', f'生成报告前本轮结果与执行目录占用 {storage["new_bytes"]:,} 字节；'
              f'全部结果与执行目录占用 {storage["global_bytes"]:,} 字节；'
              f'磁盘可用 {storage["free_bytes"]:,} 字节。',
              '索引只读引用旧轨迹并依赖其SHA，非自包含；上表不包含Python元数据、工作区或进程RSS。',
              '第1层补充材料由保存的真实Token IDs进行原生前两层回放获得；只保留指定审计子集原始a0。',
              '是否替换旧库需结合实际覆盖、质量与后续独立确认判断；没有预设新库必然提升。', '',
              '固定模型：DeepSeek-V2-Lite，revision `604d5664dddd88a0433dbae533b7fe9472482de0`。']
    for name in source_names:
        lines.append(f'- {name}: `{sources[name]}`')
    lines.append('')
    return '\n'.join(lines)


def run_stage(job, *, guard, budget):
    """Read only sealed inputs; publish an immutable report and return its SHA."""
    from . import coarse_1000_layer1 as controller
    require(job.get('stage') == 'report' and Path(job['output_dir']).resolve() == ROOT.resolve(),
            'Expected the independent report stage')
    require(callable(guard) and callable(budget), 'Lease and budget guards are mandatory')
    guard(); config = controller.verify_config()
    require(config['identity'] == job['identity'], 'Frozen report identity differs')
    for stage in ('contracts', 'smoke', 'supplement', 'select', 'values', 'validation_evaluate'):
        guard(); require(controller.completed(stage, config), 'Unverified prerequisite: ' + stage)
    _, select_marker = controller.verify_marker('select', job['identity'])
    _, valid_marker = controller.verify_marker('validation_evaluate', job['identity'])
    def bound(relative, marker):
        guard(); path = ROOT / relative
        require(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(ROOT.resolve())
                and marker.get('outputs', {}).get(relative) == sha_file(path),
                'Missing, changed or unbound report source: ' + relative)
        return path
    selection = read_json(bound('selection.json', select_marker))
    with gzip.open(bound('coverage.json.gz', select_marker), 'rt', encoding='utf-8') as stream:
        coverage = json.load(stream)
    prefix = 'phases/validation_evaluate/'
    cpu = read_json(bound(prefix + 'cpu_complete.json', valid_marker))
    gpu = read_json(bound(prefix + 'gpu_complete.json', valid_marker))
    for source, expected_stage in ((cpu, 'validation_evaluate_cpu'), (gpu, 'validation_evaluate_gpu')):
        require(source.get('passed') is True and source.get('identity') == job['identity']
                and source.get('stage') == expected_stage
                and source.get('ack_count') == 80 and source.get('unique_acked') == 80
                and source.get('pending') == 0 and source.get('raw_validation_a0_persisted') is False,
                'Validation peer proof differs')
    require(gpu.get('ack_after_seal') is True and gpu.get('gpu_context_release_verified') is False,
            'GPU producer ACK or context-release scope differs')
    require(cpu.get('ordered_ids') == gpu.get('ordered_ids') and len(set(cpu['ordered_ids'])) == 80,
            'Validation peer request order differs')
    summary_path = bound(prefix + 'summary.csv', valid_marker)
    paired_path = bound(prefix + 'paired.csv', valid_marker)
    for relative, path in ((prefix+'summary.csv', summary_path), (prefix+'paired.csv', paired_path)):
        require(cpu.get('outputs', {}).get(relative) == sha_file(path), 'CPU proof output differs')
    _, supplement_marker = controller.verify_marker('supplement', job['identity'])
    source = cpu.get('source_hashes', {})
    hashes = config.get('input_manifest_sha256', {})
    require(source.get('candidate_selection_sha256') == sha_file(ROOT / 'selection.json')
            and source.get('baseline_selection_sha256') == hashes.get(str(controller.BASELINE))
            and source.get('build_manifest_sha256') == hashes.get(str(controller.preflight.BUILD))
            and source.get('validation_manifest_sha256') == hashes.get(str(controller.preflight.VALIDATION))
            and source.get('token_dictionary_sha256') ==
                supplement_marker.get('outputs', {}).get('supplement/embedding_keys.safetensors'),
            'CPU source identities differ from frozen inputs and sealed supplement')
    text = render(selection, coverage, cpu, _csv(summary_path), _csv(paired_path), budget())
    encoded = text.encode('utf-8'); guard(); budget(len(encoded) + 65536)
    path = ROOT / 'report/RESULTS.zh.md'
    require(not path.exists() and not path.is_symlink(), 'Preserve existing report')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.report-', delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True); raise
    try:
        guard(); budget(65536); os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {'report/RESULTS.zh.md': sha_file(path)}
