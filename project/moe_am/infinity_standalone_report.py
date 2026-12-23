"""Independent CPU readback of the completed standalone MoE-Infinity WildChat80 run."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

from .common import digest, read_json, sha_file
from .paper1600_reference import request_folder
from .paper_wildchat_events import unpack

BASE = Path('/opt/moe/data/results')
TRIAL = BASE/'deepseek_official_infinity_lru80_v1'
OUT = TRIAL/'official_engine_standalone'
HISTORY = BASE/'deepseek_wildchat_paired67_v1/run'
PAPER = BASE/'deepseek_paper_wildchat1600_v1'
REV = 'a306c25df26f0669d3d3636cf1e417e48bf057c1'
SOURCE_SHA = 'e664d135fc67b1e224b52130e5fac974c7153e77c88af32fb69681948ac098e1'
BUDGET = 895*17_301_504


def check(condition, label):
    if not condition:
        raise ValueError(label)


def table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def historical(folder, name):
    path = folder/'timing.csv'
    check(sha_file(path) == read_json(folder/'complete.json')['files']['timing.csv'], str(path))
    rows = sorted((r for r in table(path) if r['method'] == name), key=lambda v:int(v['index']))
    check(len(rows) == 80, 'Historical sample size')
    return rows


def metric(rows):
    return (sum(int(v['decode_steps']) for v in rows), fmean(float(v['request_ms']) for v in rows),
            fmean(float(v['prefill_ms']) for v in rows if v['prefill_ms'] not in (None,'')),
            fmean(float(v['decode_ms'])/int(v['decode_steps']) for v in rows if int(v['decode_steps'])))


def verify(row, question, reference, index, smoke):
    n = 9 if smoke else 65
    generated = row['generated_ids']
    previous = reference['generated_token_ids'][:n]
    check(row['passed'] is True and row['independent_engine'] is True
          and row['upstream_commit'] == REV and row['method'] == 'upstream_global_demand_lru'
          and row['index'] == index and row['id'] == question['id'] == reference['id']
          and question['category'] == reference['category'] and question['input_ids'] == reference['input_ids'],
          'Engine provenance / request identity')
    check(1 <= len(generated) <= n and all(type(v) is int and v >= 0 for v in generated)
          and row['decode_steps'] == len(generated)-1 and row['expected_generated_ids'] == previous,
          'Native generation length / reference')
    prefix = next((i for i,(a,b) in enumerate(zip(generated, previous)) if a != b),
                  min(len(generated),len(previous)))
    expected_stop = 'eos' if generated[-1] == 100001 else 'max_new_tokens' if len(generated)==n else 'other'
    check(row['common_generated_prefix'] == prefix and row['stop_reason'] == expected_stop
          and row['generated_matches_reference'] == (generated == previous)
          and (smoke or row['stop_matches_reference'] == (row['stop_reason'] == reference['stop_reason'])),
          'Shared prefix or reported stopping mismatch')
    before, after, settings = row['initial_stats'], row['final_stats'], row['settings']
    check(settings['expert_eviction_policy']=='lru' and settings['prefetch'] is False
          and settings['speculative_prefetch'] is False and settings['speculative_prefetch_overlap'] is False
          and settings['overlap_prefetch_policy']=='off' and settings['adaptive_hbm_budget_bytes']==BUDGET
          and before['eviction_policy_active'] and before['resident_bytes']==before['resident_count']==0
          and before['capacity_bytes']==after['capacity_bytes']==BUDGET and after['eviction_policy_slots']==895
          and after['resident_bytes']<=BUDGET and after['policy_routed_misses']>0
          and row['sampled_prefetch_events']==row['inflight_prefetch_bytes']==0,
          'Cold global LRU / capacity / zero prefetch')
    check(row['request_ms']>0 and row['prefill_ms']>0 and (not row['decode_steps'] or row['decode_ms']>0)
          and row['actual_gpu_h2d_expert_bytes']>0, 'Timing or transfer counters')


def smoke_rows(questions, metadata, truth):
    audit = []
    for phase, index in [('smoke',0), ('smoke',1), ('warm',0)]:
        r = read_json(OUT/phase/f'{index:03d}.json')
        meta = metadata[index]
        verify(r, questions[index], meta, index, True)
        evidence = r['native_audit']
        actual = evidence['observed_expert_sets']
        check(len(actual)==r['audited_native_events']==26*r['decode_steps']
              and all(len(set(s))==len(s)==6 and all(0<=x<64 for x in s) for s in actual), 'Smoke masks')
        pwc = request_folder(truth,r['id'],index,80)/'local.pwc'
        check(sha_file(pwc)==meta['local_pwc_sha256'], 'Stored router labels changed')
        rid, category, labels = unpack(pwc.read_bytes())
        check(rid==r['id'] and category==meta['category'], 'Stored router label identity')
        count = 26*min(r['decode_steps'], meta['decode_steps'], r['common_generated_prefix'])
        errors = [n for n in range(count) if set(actual[n])!=set(labels[n]['native_selected_experts'])]
        check(evidence['mismatches']==len(errors) and evidence['equal_input_prefix_compared']==count,
              'Shared-input router mismatch count')
        if phase=='smoke':
            audit.append((index, count, len(errors)))
    return audit


def main():
    done, cfg = read_json(OUT/'complete.json'), read_json(OUT/'config.json')
    check(done['passed'] and done['requests']==80 and not done['route_equality_required']
          and cfg['standalone'] and cfg['commit']==REV and done['binding']==digest(cfg), 'Incomplete engine run')
    inputs = PAPER/'inputs/repeat80.jsonl'
    check(sha_file(inputs)==SOURCE_SHA, 'Input stream identity changed')
    questions = [json.loads(s) for s in inputs.read_text().splitlines()]
    full_ids = [q['id'] for q in questions]
    check(len(set(full_ids))==len(questions)==80 and sorted(Counter(q['category'] for q in questions).values())==[10]*8,
          'Independent evaluation size')
    truth = PAPER/'accuracy/repeat80'
    ref_header = read_json(truth/'complete.json')
    ordered = hashlib.sha256(json.dumps(full_ids, ensure_ascii=False, separators=(',',':')).encode()).hexdigest()
    check(ref_header['passed'] and ordered==ref_header['order_sha256'], 'Reference sequence changed')
    formal = OUT/'formal'
    check({p.stem for p in formal.glob('[0-9][0-9][0-9].json')}=={f'{i:03d}' for i in range(80)},
          'Missing formal receipts')
    rows, metadata = [], []
    for i, question in enumerate(questions):
        rid=question['id']
        original=request_folder(truth,rid,i,80)/'metadata.json'
        check(sha_file(original)==ref_header['request_metadata_sha256'][rid], 'Gold metadata changed')
        m=read_json(original); metadata.append(m)
        p=formal/f'{i:03d}.json'
        r=read_json(p)
        verify(r, question, m, i, False)
        check(r['audited_native_events']==0, 'Formal route capture scope differs')
        keys=('request_ms','prefill_ms','decode_ms','decode_steps','setup_ms','id','index','stop_reason',
              'generated_matches_reference','stop_matches_reference','common_generated_prefix',
              'actual_gpu_h2d_expert_bytes','gpu_peak_allocated','gpu_peak_reserved','attention_implementation','router_math')
        entry={k:r[k] for k in keys}
        entry.update(category=question['category'], reference_decode_steps=m['decode_steps'],
                     decode_ms_per_token=r['decode_ms']/r['decode_steps'] if r['decode_steps'] else None,
                     native_route_hits=r['final_stats']['policy_routed_hits'],
                     native_route_misses=r['final_stats']['policy_routed_misses'], sha256=sha_file(p))
        rows.append(entry)
    audit=smoke_rows(questions,metadata,truth)
    generated=sum(r['generated_matches_reference'] for r in rows)
    stopped=sum(r['stop_matches_reference'] for r in rows)
    ms=metric(rows)
    check(done['generated_matches']==generated and done['stops_matching']==stopped
          and ms[0]==done['decode_steps'] and math.isclose(ms[1], done['mean_request_ms'])
          and math.isclose(ms[3],done['decode_ms_per_token'])
          and done['route_smoke_mismatches']==[x[2] for x in audit], 'Aggregate discrepancy')
    stages = list(OUT.glob('convert_*.json'))
    sample = done['peak_device_bytes']
    archived = list(OUT.glob('progress_*.json'))
    peaks = [sample]+[read_json(p)['peak_device_bytes'] for p in archived if 'peak_device_bytes' in read_json(p)]
    samples_file = OUT/'completed_observations.jsonl'
    observed = {}
    if samples_file.is_file():
        for line in samples_file.read_text().splitlines():
            row = json.loads(line)
            pair = row['phase'], row['index']
            observed[pair] = max(row['peak_device_bytes'], observed.get(pair, 0))
        peaks.extend(observed.values())
    peak = max(peaks)
    check(0 < peak <= cfg['gpu_limit_sampled'] == 24_000_000_000, 'Recorded sample exceeds budget')
    archive_names = {p.stem.split('_')[-1] for p in archived}
    incomplete = len(stages)>1 and len({p.stem.split('_')[-1] for p in stages}-archive_names)>1
    coverage = sum(('formal',i) in observed for i in range(80))
    if coverage == 80 and all(p in observed for p in [('smoke',0),('smoke',1),('warm',0)]):
        incomplete = False
    condition = '存在早期 attempt 缺少取样峰值，所列为已保留的最大值。' if incomplete else '该值来自独立引擎的设备采样。'
    groups=[('独立 MoE-Infinity 全局按需 LRU', rows),
            ('项目运行时＋MoE-Infinity 全局按需 LRU', historical(TRIAL/'gpu_policy/run','official_global_lru')),
            ('项目分层按需 LRU，历史',historical(HISTORY,'lru')),
            ('项目分层 6/7 预取，历史',historical(HISTORY,'paired67'))]
    md=['# WildChat80 完整 MoE-Infinity 引擎对照','',
        '使用同一个 DeepSeek-V2-Lite BF16 checkpoint，每题由空专家缓存开始，执行真实 prefill 和 greedy decode。'
        ' 独立引擎按需调用官方全局 LRU，专家缓存字节预算 15,484,846,080，关闭预取。'
        +f' 正式记录的 attention 实现为 {", ".join(sorted({str(r["attention_implementation"]) for r in rows}))}，'
        +f'路由实现为 {", ".join(sorted({r["router_math"] for r in rows}))}。','',
        '| 引擎与策略 | 实际 decode 步 | 完整请求 ms | prefill ms | decode ms/Token |',
        '|---|---:|---:|---:|---:|']
    for name, group in groups:
        check([r['id'] for r in group]==full_ids and [r['category'] for r in group]==[q['category'] for q in questions],
              'Historical method request order differs')
        steps,request,prefill,token=metric(group)
        md.append(f'| {name} | {steps:,} | {request:,.2f} | {prefill:,.2f} | {token:.3f} |')
    md+=['', f'独立引擎与已有原生生成完全一致 {generated}/80 题，停止原因一致 {stopped}/80 题。'
         '在两道 smoke 中，只比较两引擎已消费 Token 相同的 decode 前缀。'
         +'；'.join(f'第 {index+1} 题专家集合有 {errors}/{count} 个层步不同' for index,count,errors in audit)+'。'
         '正式 80 题关闭逐层采样，只能对生成和停止作全量核对。','',
         f'按记录，全体正式请求预取采样和未完成预取字节均为零。正式请求每题 H2D 专家传输为 '
         f'{fmean(r["actual_gpu_h2d_expert_bytes"] for r in rows)/1e9:.3f} GB（prefill 和 decode 合计）。'
         f' 设备采样峰值 {peak:,} 字节。'+condition,'',
         f'完整请求从分词到文本就绪。每题新起进程，平均引擎初始化耗时 {fmean(r["setup_ms"] for r in rows):,.2f} ms，另计。'
         ' decode 时间先按各请求的实际步数换算，再请求等权。各引擎的路由与生成可能不同，表中的跨引擎差距同时包含模型执行、缓存与搬运等因素。'
         ' 本机的同运行时淘汰策略比较见第二、三行。','',
         '[逐请求数据](requests.csv) · [原始独立引擎收据](../formal) · [项目运行时的策略对照](../../gpu_policy/report.md)']
    dest=OUT/'report';dest.mkdir(exist_ok=True)
    temp=dest/'requests.csv.tmp'
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temp.replace(dest/'requests.csv')
    temp=dest/'summary.md.tmp';temp.write_text('\n'.join(md)+'\n');temp.replace(dest/'summary.md')
    print('\n'.join(md))


if __name__=='__main__':
    main()
