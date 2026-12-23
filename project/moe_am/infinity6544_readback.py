"""Read back both finished streams and preserve natural-generation differences."""
import csv
from collections import Counter
from pathlib import Path
from statistics import fmean

from . import infinity6544 as trial
from . import infinity6544_native_repeat as repeat
from .common import atomic_json, digest, now, read_json, sha_file
from .infinity6544_report import interval, mean
from .official_infinity_worker import PAYLOAD

FIELDS = ('request_ms', 'prefill_ms', 'decode_ms', 'decode_ms_per_token', 'tail_ms',
          'decode_demand_copies', 'decode_prefetch_copies', 'decode_all_copies',
          'total_h2d_bytes', 'nonrouted_h2d_bytes', 'routed_h2d_bytes')
LABELS = {
    'request_ms': '完整请求 ms', 'prefill_ms': 'Prefill ms',
    'decode_ms': '整题 decode ms', 'decode_ms_per_token': 'Decode ms/Token',
    'tail_ms': '尾排空 ms', 'decode_demand_copies': 'Decode 按需复制/题',
    'decode_prefetch_copies': 'Decode 预取复制/题', 'decode_all_copies': 'Decode 总复制/题',
    'total_h2d_bytes': '全请求 H2D GB/题', 'nonrouted_h2d_bytes': '非路由 H2D GB/题',
    'routed_h2d_bytes': '路由专家 H2D GB/题',
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(root, config, arm):
    data = root/'formal'/arm
    done = read_json(data/'complete.json')
    identity = digest(config)
    check(done['passed'] and done['binding'] == identity and done['rows'] == 80,
          'Incomplete native model stream')
    results = []
    for index, rid in enumerate(config['full_ids']):
        path = data/f'{index:03d}.json'
        row = read_json(path)
        routed = PAYLOAD * sum(row[k] for k in ('prefill_routed_copies',
            'decode_demand_copies', 'decode_prefetch_copies'))
        info = row['prefetch']
        check(row['arm'] == arm and row['phase'] == 'formal' and row['index'] == index
              and row['id'] == rid and row['binding'] == identity
              and row['generated_sha256'] == digest(row['generated_ids'])
              and row['decode_steps'] == len(row['generated_ids']) - 1
              and len(row['generated_ids']) <= 65 and row['request_ms'] > 0 and row['prefill_ms'] > 0
              and row['routed_h2d_bytes'] == routed
              and row['total_h2d_bytes'] == routed + row['nonrouted_h2d_bytes']
              and row['before_resident_bytes'] == (results[-1]['after_resident_bytes'] if index else 0)
              and row['after_resident_bytes'] <= config['expert_quota_bytes'],
              f'Inconsistent native result for {arm} {rid}')
        if row['decode_steps']:
            check(abs(row['decode_ms']/row['decode_steps']-row['decode_ms_per_token']) < 1e-12,
                  'Decode timing denominator differs')
        if arm == 'prefetch6544':
            check(row['anchor_queries'] == row['decode_steps'] * 7
                  and row['decode_prefetch_copies'] == info['copies']
                  and info['copy_bytes'] == PAYLOAD * info['copies']
                  and info['admitted'] == sum(info['outcome_counts'].values())
                  and info['offered'] == sum(info[k] for k in ('late','admitted','budget_rejected','already_resident')),
                  'Inconsistent native copy admission or anchor count')
        else:
            check(not info and not row['decode_prefetch_copies'], 'Demand issued prefetch')
        row.update(decode_all_copies=row['decode_prefetch_copies']+row['decode_demand_copies'],
                   receipt_sha256=sha_file(path))
        results.append(row)
    check(sorted(Counter(r['category'] for r in results).values()) == [10]*8, 'WildChat group counts')
    return results


def owner_release(path, exit_code):
    closed = read_json(path/'terminal.json')
    released = read_json(path/'release.json')
    check(closed['ExitCode'] == exit_code and closed['Pid'] == 0 and not closed['OOMKilled']
          and released['released'] and released['gpu_release']['verified']
          and not released['gpu_release']['remaining_owned_gpu'],
          f'Native terminal/detachment differs in {path}')
    return {name:sha_file(path/name) for name in ('terminal.json','release.json')}


def comparison(ls, ps):
    return {field: dict(lru=mean(ls,field), prefetch6544=mean(ps,field),
                         **interval(ls,ps,field)) for field in FIELDS}


def previous_runtime():
    folder = trial.NATIVE
    with (folder/'official_engine_standalone/report/requests.csv').open() as src:
        official = list(csv.DictReader(src))
    with (folder/'gpu_policy/run/timing.csv').open() as src:
        project = {r['id']:r for r in csv.DictReader(src)}
    pairs = [r for r in official if r['generated_matches_reference'] == 'True']
    check(len(pairs) == 51 and len(official) == len(project) == 80, 'Historical engine comparison changed')
    paired_decode = fmean(float(r['decode_ms_per_token'])-float(project[r['id']]['decode_ms_per_token']) for r in pairs)
    layered = read_json(folder/'gpu_policy/run/complete.json')['paired_separate_run_comparison']['lru']
    return dict(
        old_same_generation=len(pairs), old_same_generation_decode_delta_ms=paired_decode,
        old_native_h2d_gb=fmean(int(r['actual_gpu_h2d_expert_bytes']) for r in official)/1e9,
        old_project_h2d_gb=fmean(int(r['decode_transfer_bytes'])+PAYLOAD*int(r['prefill_copies'])
                                 for r in project.values())/1e9,
        stacked_same_policy=49.724742849773016, native_engine=58.85165474980469,
        total_prefill_difference_ms=fmean(float(r['prefill_ms'])-float(project[r['id']]['prefill_ms'])
                                         for r in official),
        total_decode_difference_ms=fmean(float(r['decode_ms'])-float(project[r['id']]['decode_ms'])
                                        for r in official),
        old_layered_to_global_decode_delta_ms=layered['decode_ms_per_token']['delta'])


def write(root):
    config = read_json(root/'config.json')
    initial, tested = [rows(root,config,name) for name in ('lru','prefetch6544')]
    check(all((a['id'],a['category']) == (b['id'],b['category']) for a,b in zip(initial,tested,strict=True)),
          'Request order differs')
    unit = (root/'progress.json')
    attempt_nonce = read_json(unit)['attempt']
    outer = sorted(trial.EXECUTION.glob('guard/attempts/ecf-infinity6544_*'))
    identity = [d for d in outer if attempt_nonce in (d/'launch.json').read_text()]
    # The launch points to the corresponding job. Validate that exact owner.
    check(len(identity) == 1, 'Could not bind the paired GPU attempt')
    owned = identity[0]
    zipped = list(zip(initial,tested,strict=True))
    matching = [(a,b) for a,b in zipped
                if a['generated_ids'] == b['generated_ids'] and a['stop_reason'] == b['stop_reason']]
    different = [(a,b) for a,b in zipped if (a,b) not in matching]
    if different:
        gpu_receipt = owner_release(owned, 1)
        check('Same-engine generation or checked native routes differ' in
              (owned/'worker.log').read_text(), 'Expected natural sequence disagreement after timing')
        check(not (root/'measurement.json').exists(), 'Strict receipt unexpectedly accepted mismatches')
    else:
        gpu_receipt = owner_release(owned, 0)
        check(read_json(root/'measurement.json')['passed'], 'Missing strict completion')
    test = trial.compare('smoke', config)
    smoke = [read_json(root/'smoke/prefetch6544'/f'{i:03d}.json') for i in range(2)]
    outcomes = Counter()
    for row in tested:
        outcomes.update(row['prefetch']['outcome_counts'])
    diag = read_json(repeat.OUT/'complete.json')
    r_owner = read_json(root/'owners/infinity6544_native_repeat.json')
    r_guard = owner_release(Path(r_owner['attempt']),0)
    check(diag['passed'] and diag['requests'] == repeat.COUNT
          and r_guard['terminal.json']==r_owner['terminal_sha256']
          and r_guard['release.json']==r_owner['release_sha256']
          and sha_file(repeat.OUT/'complete.json')==r_owner['sha256']
          and diag['differences'] == repeat.compare(config)
          and all(sha_file(repeat.OUT/name) == value for name,value in diag['files'].items()),
          'Reproducibility repeat differs from its owner/evidence')
    same_length = sum(a['decode_steps']==b['decode_steps'] for a,b in zipped)
    prep = comparison(initial,tested)
    common = comparison(*zip(*matching))
    hist = previous_runtime()
    repeated = sum(r['index'] is not None for r in diag['differences'])
    summary = dict(requests=80, same_sequence_and_stop=len(matching),
                   matching_decode_length=same_length,
                   native_router_mask_comparisons=sum(x['decode_steps']*26 for x in smoke),
                   bf16_residual_comparisons=sum(x['bf16_residual_checks'] for x in smoke),
                   diagnostic_baseline_reproducibility=dict(requests=repeat.COUNT, changes=repeated,
                   evidence=diag['differences']), historical_runtime=hist,
                   measurements=prep, same_sequence_sensitivity=common, prefetch_outcomes=dict(outcomes),
                   actual_decode_steps=[sum(x['decode_steps'] for x in a) for a in (initial,tested)],
                   initial_arm_model_ms=[read_json(root/'formal'/name/'setup.json')['model_setup_ms']
                                         for name in ('lru','prefetch6544')],
                   history_setup_ms=read_json(root/'formal/prefetch6544/setup.json')['history_setup_ms'],
                   native_attempt=str(owned), native_release=gpu_receipt)
    peak_records = list((root/'attempts').glob('*/peak.json'))
    summary['gpu_peak_bytes'] = max(read_json(p)['peak_device_bytes'] for p in peak_records)
    out = root/'report'
    out.mkdir(exist_ok=True)
    atomic_json(out/'readback.json',summary)
    names = ('id','index','category','arm','decode_steps','generated_sha256','stop_reason',
             *FIELDS,'is_same_generation', 'receipt_sha256')
    matched_ids = {a['id'] for a,_ in matching}
    with (out/'requests.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=names,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(dict(r,is_same_generation=r['id'] in matched_ids) for r in (*initial,*tested))
    with (out/'generation_differences.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(('index','request_id','identical_generated_prefix','lru_decode','prefetch_decode','lru_stop','prefetch_stop'))
        for a,b in different:
            aa,bb=a['generated_ids'],b['generated_ids']
            prefix=next((i for i,(u,v) in enumerate(zip(aa,bb)) if u!=v),min(len(aa),len(bb)))
            writer.writerow((a['index'],a['id'],prefix,a['decode_steps'],b['decode_steps'],a['stop_reason'],b['stop_reason']))
    md = ['# MoE-Infinity 引擎的 6544 预取对照','',
          'L20、DeepSeek-V2-Lite BF16、同序 80 题。'
          '两组都用官方全局 LRU，分别由空专家缓存开始并跨请求保留缓存。'
          '原生专家调度器通过 Hugging Face 生成入口工作。'
          '6544 使用现有残差单键和前缀分数补偿，粗库 384 条、细库 LRU 64 条。'
          '本次接入增加原生预取队列的截止取消和搬运计数。'
          '真实专家派发到返回期间不启动下一笔预取，已启动的复制继续完成。','',
          '| 指标 | 官方按需 LRU | 官方引擎＋6544 | 6544 减 LRU，95% 配对区间 |',
          '|---|---:|---:|---:|']
    for field, label in LABELS.items():
        v=prep[field]
        scale=1e9 if field.endswith('_bytes') else 1
        md.append(f'| {label} | {v["lru"]/scale:,.3f} | {v["prefetch6544"]/scale:,.3f} | '
                  f'{v["delta"]/scale:+.3f} [{v["lo"]/scale:+.3f}, {v["hi"]/scale:+.3f}] |')
    quality = [0,0,0]
    for r in smoke:
        for step,layer,ids in r['forecasts']:
            actual = set(r['native_ids'][step*26+layer-1])
            quality[0]+=len(actual.intersection(ids))
            quality[1]+=len(actual.intersection(ids[:config['caps'][(layer-2)%4]]))
            quality[2]+=6
    md += ['', f'两题短测的 {summary["native_router_mask_comparisons"]} 次真实路由完全一致，'
           f'验证 {summary["bf16_residual_comparisons"]} 个 BF16 残差。'
           f'短测预测 Top-6 Recall 为 {quality[0]/quality[2]:.2%}，'
           f'按 6/5/4/4 截取后的候选覆盖为 {quality[1]/quality[2]:.2%}。', '',
           f'自然生成的正式序列及停止原因一致 {len(matching)}/80，decode 步数一致 {same_length}/80。'
           f'未达到全程生成一致的验收时保留两组完整测量，'
           f'两组匹配子集的 decode 差为 {common["decode_ms_per_token"]["delta"]:+.3f} ms/Token，'
           f'区间 [{common["decode_ms_per_token"]["lo"]:+.3f}, {common["decode_ms_per_token"]["hi"]:+.3f}]。'
           '该子集用于敏感性检查。正式计时关闭逐层路由记录。','',
           f'另以相同按需配置和顺序重跑了前 {repeat.COUNT} 题。'
           f'其中 {repeated} 题的自然生成与首次按需运行不同。'
           '原生执行器会按专家完成顺序累加浮点结果，搬运和线程排程可能影响累加顺序。'
           '现有记录定位到生成差异，逐次验算浮点误差的来源需要对应层的中间量。','',
           f'6544 的物理预取完成 {outcomes["copied"]:,} 笔，'
           f'Gate 前取消排队项 {outcomes["canceled"]:,} 笔。'
           f'预取组 CPU 组首检索均值 {mean(tested,"anchor_cpu_core_mean_us"):.1f} μs，'
           f'真实输入交接在主线程上累计均值 {mean(tested,"input_publish_ms"):.2f} ms/题。'
           f'82 题每组含短测，主表只用正式 80 题。设备显存采样峰值 {summary["gpu_peak_bytes"]/1e9:.3f} GB。'
           '完整请求包含文本交付和尾部排空，模型和历史库装载时间另计。'
           '置信区间按八类分层，以整题成对重采样 2,000 次。','',
           '### 上轮为什么项目运行栈更快','',
           '上轮同一测试中，项目原有分层 LRU 为 47.907 ms/Token，'
           '接官方全局 LRU 为 49.725 ms/Token，独立官方引擎为 58.852 ms/Token。'
           f'同一项目运行栈换全局 LRU增加约 {hist["old_layered_to_global_decode_delta_ms"]:.3f} ms/Token。'
           f'使用同一全局策略的两个运行栈有约 9.127 ms/Token 的差距，'
           f'完整生成相同的 51 题也有 {hist["old_same_generation_decode_delta_ms"]:.3f} ms/Token 差距。','',
           f'历史冷缓存两栈统计到的搬运分别为 {hist["old_project_h2d_gb"]:.3f} 和 '
           f'{hist["old_native_h2d_gb"]:.3f} GB/题。官方计数包含部分非路由节点。'
           f'官方 prefill 每题多 {hist["total_prefill_difference_ms"]:.2f} ms，'
           f'整段 decode 每题多 {hist["total_decode_difference_ms"]:.2f} ms。'
           '项目让非路由权重常驻 GPU，并在有权重搬运时让共享专家先计算。'
           '官方 DeepSeek 包装器等待 routed dispatch 后计算共享专家。'
           '跨引擎差值包含这些运行方式、路由和调度的共同差异。','',
           '[逐题数据](requests.csv) · [生成差异](generation_differences.csv) · [独立复核](readback.json)']
    (out/'summary.md').write_text('\n'.join(md)+'\n')
    files = {str(p.relative_to(root)):sha_file(p) for p in out.iterdir() if p.is_file()}
    check(all(sha_file(root/name)==v for name,v in files.items()),'Report readback differs')
    atomic_json(root/'evaluation.json',dict(at=now(),requests=80,natural_sequences_equal=len(matching),
               result='completed_with_native_sequence_variation' if different else 'completed',
               release_verified=True, files=files, budget=trial.budget()))
    print((out/'summary.md').read_text())


if __name__ == '__main__':
    write(trial.ROOT)
