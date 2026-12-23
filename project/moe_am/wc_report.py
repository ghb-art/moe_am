"""核验 WildChat D1 或 D2 的实测时延并生成逐请求、分组及分类报告。"""
import argparse
from collections import Counter
import csv
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
from tempfile import TemporaryDirectory

from . import wc_data, wc_run
from .common import digest


METHOD_NAMES = dict(mixtral='Mixtral Offloading', fate='FATE', finemoe='FineMoE',
                    promoe='ProMoE', dali='DALI')
GROUP = ('family', 'model', 'method', 'attempt', 'binding')
MEASURES = ('ttft', 'tpot', 'e2e')
REQUEST = GROUP + ('index', 'id', 'category', 'source_input_sha256', 'model_input_sha256',
                   'output_sha256', 'generated_tokens', 'decode_steps', 'stop_reason', 'ttft_ns',
                   'token_span_ns', 'e2e_ns', 'ttft_ms', 'tpot_ms', 'e2e_ms', 'drain_ms', 'request_ms')
STATS = ('requests', 'valid_tpot', 'generated_tokens', 'decode_steps', 'eos_requests',
         'weighted_tpot_ms') + tuple(f'{m}_{stat}_ms' for m in MEASURES for stat in ('mean', 'p50', 'p95'))
TIERS = {'d1': 80, 'd2': 400}
# Keep the D2 CSV schema intact. D1 adds length and rate statistics and a
# whole-run memory measurement that cannot be assigned to a single request.
D1_STATS = ('mean_generated_tokens', 'e2e_total_s', 'output_tokens_per_e2e_second')
D1_MEMORY = ('peak_sample_bytes', 'budget_bytes', 'memory_samples')


def _check_time(row):
    wc_run.validate_metrics(row)
    steps = row['decode_steps']
    fields = ('ttft_ms', 'e2e_ms', 'request_ms', 'drain_ms', 'prefill_ms')
    if steps:
        fields += ('decode_ms', 'tpot_ms')
    if (any(type(row[k]) not in (float, int) or not math.isfinite(row[k]) for k in fields)
            or row['ttft_ms'] != row['prefill_ms']
            or row['decode_ms'] != (row['token_span_ns']/1e6 if steps else None)
            or row['stop_reason'] not in ('eos', 'length', 'max_new_tokens')
            or (steps != 64 and row['stop_reason'] != 'eos')):
        raise ValueError('Invalid timing aliases, stop or token count')


def _artifact(output, proof, filename):
    """Bind the bytes actually parsed to the accepted file manifest."""
    path = output/filename
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != proof['files'][f'attempts/{proof["attempt"]}/{filename}']:
        raise ValueError(f'{filename} changed after acceptance for {proof["stage"]}')
    return json.loads(payload)


def _memory(accepted):
    output, cfg, proof = accepted
    data = _artifact(output, proof, 'memory.json')
    if not isinstance(data, dict):
        raise ValueError(f'Invalid sampled GPU memory for {proof["stage"]}')
    peak, limit = proof['peak_sample_bytes'], cfg['budget_bytes']
    observed, samples = data.get('max_sampled_device_used_bytes'), data.get('samples')
    if (any(type(v) is not int for v in (observed, samples, peak, limit))
            or samples <= 0 or observed != peak or not 0 < peak <= limit):
        raise ValueError(f'Invalid sampled GPU memory for {proof["stage"]}')
    return dict(peak_sample_bytes=peak, budget_bytes=limit, memory_samples=samples)


def _requests(family, method, cohort, accepted, tier='d2'):
    output, cfg, proof = accepted
    folder, stage = wc_run.location(family, method, tier)
    model, _, budget, _, _ = wc_run.OLD.MODELS[family]
    ids = [item['id'] for item in cohort]
    tokens = wc_run.tokens(family)
    inputs = [tokens[key] for key in ids]
    attempt = proof['attempt']
    if (len(set(inputs)) != len(ids) or any(not re.fullmatch('[0-9a-f]{64}', s) for s in inputs)
            or cfg['row_order'] != digest(ids) or cfg['input_stream'] != digest(inputs)
            or cfg['family'] != family or cfg['model'] != model or cfg['budget_bytes'] != budget
            or cfg['method'] != method or cfg['task'] != method or cfg['split'] != tier
            or cfg['batch_size'] != 1 or cfg['max_new_tokens'] != 65
            or cfg['dataset_manifest'] != wc_data.MANIFEST or cfg['requests'] != len(cohort)
            or proof['passed'] is not True or proof['requests'] != len(cohort)
            or proof['binding'] != digest(cfg) or proof['policy'] != 'timing'
            or proof['arm'] != stage or proof['stage'] != stage or proof['round'] != 0
            or output != folder/'attempts'/attempt or output.name != attempt):
        raise ValueError(f'Invalid {tier.upper()} run or input stream for {stage}')
    records = _artifact(output, proof, 'metrics.json')
    if not isinstance(records, list) or len(records) != len(cohort):
        raise ValueError(f'Expected {len(cohort)} measurements for {stage}')
    result = []
    for index, (row, source) in enumerate(zip(records, cohort)):
        if (type(row['index']) is not int or row['index'] != index or row['id'] != ids[index]
                or row['category'] != source['category'] or row['binding'] != proof['binding']
                or row['attempt'] != attempt or row['model_input_sha256'] != inputs[index]
                or row['source_input_sha256'] != source['input_ids_sha256']
                or not re.fullmatch('[0-9a-f]{64}', row['output_sha256'])):
            raise ValueError(f'Mismatched {tier.upper()} record at {stage}/{index}')
        _check_time(row)
        # Select columns explicitly. Adapter-specific diagnostics may contain arbitrary text.
        values = {key: row[key] for key in REQUEST if key in row}
        values.update(family=family, model=model, method=method, generated_tokens=row['decode_steps']+1)
        result.append(values)
    return result


def _percentile(ordered, percent):
    # Linear interpolation between the two neighbouring observations (type 7).
    index, remainder = divmod((len(ordered)-1)*percent, 100)
    value = ordered[index]
    return value + (ordered[index+1] - value)*remainder/100 if remainder else value


def _summary(rows, tier='d2'):
    result = {key: rows[0][key] for key in GROUP}
    steps = sum(r['decode_steps'] for r in rows)
    span = sum(r['token_span_ns'] for r in rows)
    result.update(requests=len(rows), valid_tpot=sum(r['decode_steps'] > 0 for r in rows),
                  generated_tokens=steps + len(rows), decode_steps=steps,
                  eos_requests=sum(r['stop_reason']=='eos' for r in rows),
                  weighted_tpot_ms=span/steps/1e6 if steps else None)
    if tier == 'd1':
        seconds = sum(r['e2e_ns'] for r in rows) / 1e9
        result.update(mean_generated_tokens=result['generated_tokens']/len(rows),
                      e2e_total_s=seconds, output_tokens_per_e2e_second=result['generated_tokens']/seconds)
    for metric in MEASURES:
        values = sorted(r[metric+'_ms'] for r in rows if r[metric+'_ms'] is not None)
        result[metric+'_mean_ms'] = fmean(values) if values else None
        for p in (50, 95):
            result[f'{metric}_p{p}_ms'] = _percentile(values, p) if values else None
    return result


def _markdown(report):
    def show(value):
        return '—' if value is None else f'{value:.3f}'

    def triple(row, metric):
        return ' / '.join(show(row[f'{metric}_{stat}_ms']) for stat in ('mean', 'p50', 'p95'))

    tier = report['tier'].upper()
    count = TIERS[report['tier']]
    lines = [
        f'# WildChat {tier} 推理时延' + ('' if report['complete'] else '（部分结果）'),
        '',
        f"已验收 **{report['accepted']} / {report['total']}** 组。每组使用相同顺序的 {count} 个独立请求，"
        f'八类各 {count//len(wc_data.TAGS)} 个，批大小为 1，每次最多生成 65 个 token。',
        '',
    ]
    if report['missing']:
        lines.extend(['未纳入的组包括 ' + '、'.join(report['missing']) + '。', ''])
    if report['summary']:
        if report['tier'] == 'd1':
            lines.extend([
                f"已纳入 {report['measured_requests']} 次请求，共生成 {report['generated_tokens']} 个 token。"
                '同一题在不同模型或方法下分别计次。此报告未评估回答准确率。',
                '',
                '建议在同一模型内比较各方法。两种模型使用各自的分词器，量化精度、执行路径和输出长度也可能影响时延。',
                '',
                '## 推理时延',
                '',
            ])
        lines.extend([
            '下表以毫秒为单位，三项数值依次为均值、P50 和 P95。分位数采用线性插值。',
            '',
            '| 模型 | 方法 | 请求数 | 有效 TPOT | 解码 token 数 | TTFT | TPOT | 加权 TPOT | E2E |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for row in report['summary']:
            lines.append(f"| {row['model']} | {METHOD_NAMES[row['method']]} | {row['requests']} | "
                         f"{row['valid_tpot']} | {row['decode_steps']} | {triple(row, 'ttft')} | "
                         f"{triple(row, 'tpot')} | {show(row['weighted_tpot_ms'])} | {triple(row, 'e2e')} |")
        lines.append('')
        if report['tier'] == 'd1':
            lines.extend([
                '## 输出长度、累计时延与显存',
                '',
                '| 模型 | 方法 | 输出 token 总数 | 每题平均 token | EOS 请求数 | 累计 E2E（秒） | 输出速率（token/秒） | 采样峰值 / 上限（GB） | 采样次数 |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|',
            ])
            for row in report['summary']:
                lines.append(f"| {row['model']} | {METHOD_NAMES[row['method']]} | {row['generated_tokens']} | "
                             f"{show(row['mean_generated_tokens'])} | {row['eos_requests']} | "
                             f"{show(row['e2e_total_s'])} | {show(row['output_tokens_per_e2e_second'])} | "
                             f"{show(row['peak_sample_bytes']/1e9)} / {row['budget_bytes']/1e9:g} | "
                             f"{row['memory_samples']} |")
            lines.extend([
                '',
                '输出速率等于该组输出 token 总数除以各请求 E2E 秒数之和。累计 E2E 不含请求间隔与末 token 之后的排空，不能代表并发服务吞吐量。',
                '',
                '显存按整卡 NVML 采样，1 GB 等于 10 亿字节。采样覆盖该组的模型加载、预热和推理，'
                '包含同时占用显存的其他进程。采样可能遗漏瞬时峰值，不能按题目或类别拆分。',
                '',
            ])
    lines.extend([
        '## 计时与汇总口径',
        '',
        '- 输入 ID 在 CPU 就绪时开始计时。模型加载、校准与分词不计入时延。',
        '- TTFT 截至 CPU 收到首个输出 token，E2E 截至收到末个输出 token。末个 token 之后的同步耗时另记为 drain_ms。',
        '- 每次请求的 TPOT 等于首末 token 间隔除以解码步数。解码步数为输出 token 数减一，输出包含实际生成的 EOS。',
        '- 只生成一个 token 的请求保留 TTFT 和 E2E，TPOT 留空并排除在 TPOT 统计之外。加权 TPOT 等于首末间隔总和除以解码步数总和。',
        '- E2E 受实际输出长度影响。比较不同方法时请同时参考解码 token 数和有效 TPOT 请求数。',
        '',
        '逐请求数据见 [per_request.csv](per_request.csv)，分组汇总见 [summary.csv](summary.csv)，'
        '八类请求的分项结果见 [category.csv](category.csv)。',
        '',
        f'WildChat 数据清单 SHA-256 为 `{wc_data.MANIFEST}`。',
        '',
    ])
    return '\n'.join(lines)


def _publish(folder, report, requests, categories):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Serialize concurrent publishers. Publish the markdown last, after the CSVs are ready.
    with TemporaryDirectory(dir=folder) as name:
        staging = Path(name)
        stats = STATS + (D1_STATS if report['tier'] == 'd1' else ())
        memory = D1_MEMORY if report['tier'] == 'd1' else ()
        for filename, columns, rows in (
            ('per_request.csv', REQUEST, requests),
            ('summary.csv', GROUP + stats + memory, report['summary']),
            ('category.csv', GROUP + ('category',) + stats, categories),
        ):
            with (staging/filename).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        (staging/'report.md').write_text(_markdown(report), encoding='utf-8')
        fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            for filename in ('per_request.csv', 'summary.csv', 'category.csv', 'report.md'):
                os.replace(staging/filename, folder/filename)
        finally:
            os.close(fd)


def build(partial=False, *, tier='d2'):
    """Export verified groups of one tier. Never combine attempts or tiers."""
    if tier not in TIERS:
        raise ValueError('Expected WildChat tier d1 or d2')
    count = TIERS[tier]
    each = count//len(wc_data.TAGS)
    cohort = wc_data.load(tier)
    if (len(cohort) != count or len({r['id'] for r in cohort}) != count
            or Counter(r['category'] for r in cohort) != dict.fromkeys(wc_data.TAGS, each)):
        raise ValueError(f'Expected {count} distinct {tier.upper()} requests, {each} per category')
    folder = wc_run.ROOT/'reports'/tier
    requests, summary, categories, missing = [], [], [], []
    for family in wc_run.FAMILIES:
        for method in wc_run.METHODS:
            try:
                receipt = wc_run.accepted(family, method, tier)
            except (FileNotFoundError, ValueError, KeyError):
                missing.append(f'{family}/{method}')
                continue
            rows = _requests(family, method, cohort, receipt, tier)
            if any(g['attempt'] == rows[0]['attempt'] for g in summary):
                raise ValueError('Repeated execution attempt across measurement groups')
            requests.extend(rows)
            group = _summary(rows, tier)
            if tier == 'd1':
                group.update(_memory(receipt))
            summary.append(group)
            for tag in wc_data.TAGS:
                selected = [r for r in rows if r['category'] == tag]
                categories.append(dict(_summary(selected, tier), category=tag))
    if missing and not partial:
        raise ValueError(f'{tier.upper()} requires all 10 accepted groups, missing ' + ', '.join(missing))
    result = dict(folder=str(folder), tier=tier, measured_requests=len(requests),
                  generated_tokens=sum(row['generated_tokens'] for row in summary),
                  accepted=len(summary), total=len(summary)+len(missing),
                  complete=not missing, missing=missing, summary=summary)
    _publish(folder, result, requests, categories)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tier', choices=tuple(TIERS), default='d2', help='D1 每组 80 题，D2 每组 400 题（默认）')
    parser.add_argument('--partial', action='store_true', help='只输出已通过验收的完整分组')
    args = parser.parse_args(argv)
    print(json.dumps(build(partial=args.partial, tier=args.tier), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
