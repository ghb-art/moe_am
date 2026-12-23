"""Paired same-round WildChat timings and independent readiness observations."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_report import mean_known, metrics, number, paired_bootstrap
from .common import atomic_json, digest, read_json, sha_file
from .paper_wildchat_stats import CATEGORIES, require_full_cohort


ARMS = {'A': '按需 LRU', 'B': '提前一层', 'C': '提前一层＋两层仅预测',
        'D': '提前一层＋两层空闲预取'}
COMPARISONS = [('B','A'), ('C','B'), ('D','C'), ('D','B'), ('D','A')]
COUNTS = ('checks','ready','copy_pending','missing_or_reserved','unknown','all6_ready',
          'id_checks','id_ready','id_copy_pending','id_missing_or_reserved','id_unknown','id_all6_ready',
          'wait_brackets','two_issued','two_ready','two_inflight','two_lost','two_unknown',
          'two_selected','two_selected_ready','two_not_selected',
          'missing_native_batches_while_two_pending','missing_native_batches_with_unknown_two_completion',
          'two_displaced','two_displaced_key_demand_later','two_displaced_key_missing_at_next_demand',
          'two_no_destination_victim','two_late_at_checkpoint',
          'normal_offers_while_two_pending','normal_offers_with_unknown_two_completion',
          'native_batches_while_two_pending')


def require(condition, why):
    if not condition:
        raise ValueError(why)


def read_csv(path):
    with path.open(newline='', encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def cell(root, config, stage, arm, round_no):
    folder = root/'runs'/stage/'lru'/arm/f'r{round_no}'
    receipt = read_json(folder/'complete.json')
    expected = (stage, 'lru', arm, round_no, digest(config), config['order_sha256'])
    fields = ('stage','policy','arm','round','binding','order_sha256')
    require(receipt['passed'] is True and tuple(receipt[k] for k in fields)==expected,
            f'Unexpected receipt at {folder}')
    files = {'requests.csv', 'layers.csv'} if stage=='diagnose' else {'requests.csv'}
    require(files <= set(receipt['files']), f'Missing stage artifact at {folder}')
    for name, identity in receipt['files'].items():
        require(Path(name).name==name and sha_file(folder/name)==identity, f'Invalid {folder/name}')
    require(sha_file(receipt['setup_path'])==receipt['setup_sha256'], f'Setup has changed at {folder}')
    rows = read_csv(folder/'requests.csv')
    require(len(rows)==receipt['rows']==80 and list(range(80))==[int(r['index']) for r in rows],
            f'Incomplete request order at {folder}')
    require_full_cohort([dict(request_id=r['id'], category=r['category']) for r in rows], per_category=10)
    return folder, receipt, rows


def verify_signature(rows, stage, arm, references):
    scopes = {'native': ('id','category','decode_steps','generated_sha256','native_expert_sha256','stop_reason')}
    if arm in 'BCD':
        scopes['one_ahead'] = ('prediction_sha256',)
    if arm in 'CD':
        scopes['two_ahead'] = ('twoahead_prediction_sha256',)
    for name, fields in scopes.items():
        values = [tuple(r[field] for field in fields) for r in rows]
        require(all(all(x != '' for x in v) or (name=='two_ahead' and int(r['decode_steps'])==0)
                    for v,r in zip(values,rows,strict=True)), f'Unmeasured {name} in {stage}/{arm}')
        require(references.setdefault(name,values)==values, f'Inconsistent {name} in {stage}/{arm}')


def ratio(num, den):
    return num/den if den else None


def observations(row):
    out = metrics(row)
    counts = ('decode_steps','copy_stream_ms','predictions','inflight_max',
              'twoahead_attempts','twoahead_valid','twoahead_started')
    out.update({key:number(row,key) for key in counts})
    out['text_ready_ms'] = number(row,'text_ready_ms')
    out['decode_total_copies'] = out['decode_demand_copies'] + out['decode_prefetch_copies']
    out['one_core_us'] = ratio(number(row,'prediction_core_ns')/1000, out['predictions'])
    out['one_submit_to_id_us'] = ratio(number(row,'enqueue_to_id_ns')/1000, out['predictions'])
    events = out['twoahead_attempts']
    out['two_core_us'] = ratio((number(row,'twoahead_core_ns') or 0)/1000, events)
    out['two_top1_in_native6'] = ratio(number(row,'twoahead_top1_hits'), events)
    out['two_recall_at_6'] = ratio(number(row,'twoahead_top6_hits'), 6*events) if events else None
    return out


def diagnostic(rows, layers, arm):
    """Aggregate physical counts only after reconciling each request and each layer."""
    by_id = {r['id']:r for r in rows}
    seen = set()
    total = {k:0 for k in COUNTS}
    total['wait_bracket_ms']=0.0
    for entry in layers:
        rid, layer = entry['id'], int(entry['layer'])
        key = rid,layer
        require(rid in by_id and 1<=layer<=26 and key not in seen, 'Duplicate or foreign diagnostic row')
        require(int(by_id[rid]['index'])==int(entry['index']), 'Diagnostic request order mismatch')
        seen.add(key)
        n = {k:int(entry[k]) for k in COUNTS}
        steps=int(by_id[rid]['decode_steps'])
        require(min(n.values())>=0 and n['checks']==n['id_checks']==steps, 'Incomplete layer-check count')
        for prefix in ('','id_'):
            require(sum(n[prefix+k] for k in ('ready','copy_pending','missing_or_reserved','unknown'))==steps*6
                    and n[prefix+'all6_ready']*6<=n[prefix+'ready'], 'Incomplete six-expert readiness')
        require(n['two_issued']==sum(n['two_'+k] for k in ('ready','inflight','lost','unknown','late_at_checkpoint')) and
                n['two_issued']==n['two_selected']+n['two_not_selected'] and
                n['two_issued']==n['two_displaced']+n['two_no_destination_victim'] and
                n['two_displaced_key_missing_at_next_demand']<=n['two_displaced_key_demand_later']<=n['two_displaced'] and
                n['two_selected_ready']<=min(n['two_selected'],n['two_ready']), 'Two-layer physical copies differ')
        if layer==1:
            require(n['two_issued']==0, 'Resident layer received an extra copy')
            continue
        for k in COUNTS:
            total[k]+=n[k]
        total['wait_bracket_ms']+=number(entry,'wait_bracket_ms')
    require(len(seen)==26*len(rows), 'Missing diagnostic layer')
    require(total['two_issued']==sum(int(r['twoahead_started']) for r in rows),
            'Scheduled and physically observed two-layer counts differ')
    check, extras = total['id_checks'],total['two_issued']
    return dict(arm=arm, requests=len(rows), **total,
                gatepre_ready_rate=ratio(total['ready'],6*check),gatepre_all6_rate=ratio(total['all6_ready'],check),
                demand_ready_rate=ratio(total['id_ready'],6*check),demand_all6_rate=ratio(total['id_all6_ready'],check),
                selected_and_ready_per_extra=ratio(total['two_selected_ready'],extras),
                wait_bracket_ms_per_token=ratio(total['wait_bracket_ms'],sum(int(r['decode_steps']) for r in rows)),
                attributable_demand_wait_ms=None)


def report(root, budget=None):
    root=Path(root)
    config=read_json(root/'config.json')
    if budget is None:
        from .idle_twoahead import budget
    budget(4 << 20)
    references, stage_hashes, summary, details, pairs, diags = {}, {}, [], [], [], []
    scheduling=[]
    groups={}
    smoke=read_json(root/'smoke_verified.json')
    require(smoke['passed'] is True and smoke['arms']==list(ARMS), 'Complete all four smoke cells first')
    for arm in ARMS:
        require(sha_file(root/'runs/smoke/lru'/arm/'r0/complete.json')==smoke['files'][arm],
                f'Changed smoke receipt for {arm}')
        rounds=defaultdict(list)
        continuous=[]; peaks=defaultdict(list)
        for repeat in range(3):
            folder, receipt, rows=cell(root,config,'timing',arm,repeat)
            stage_hashes[str(folder.relative_to(root))]=sha_file(folder/'complete.json')
            verify_signature(rows,'timing',arm,references)
            continuous.append(receipt['wall']['continuous_ms'])
            dispositions=Counter()
            for row in rows:
                require(int(row['inflight_max'])<=1, 'Single-inflight limit exceeded')
                for k in ('device_sample_peak','gpu_allocated_bytes','gpu_reserved_bytes','cpu_rss_bytes'):
                    peaks[k].append(number(row,k))
                value=observations(row)
                require(value['twoahead_started']<=value['decode_prefetch_copies'], 'Invalid extra physical count')
                require(value['twoahead_attempts']==(int(row['decode_steps'])*25 if arm in 'CD' else 0),
                        'Incomplete two-layer opportunity count')
                require(arm=='D' or value['twoahead_started']==0, 'Unexpected additional two-layer prefetch')
                endings=json.loads(row['twoahead_scheduler_counts'])
                require(all(type(n) is int and n>=0 for n in endings.values()) and
                        sum(v for k,v in endings.items() if k!='offered')==endings.get('offered',0) and
                        endings.get('started',0)==value['twoahead_started'] and
                        endings.get('offered',0)==(value['twoahead_attempts'] if arm=='D' else 0),
                        'Unreconciled scheduler dispositions')
                dispositions.update(endings)
                rounds[row['id']].append(value)
            if arm=='D':
                for name,n in sorted(dispositions.items()):
                    scheduling.append(dict(arm=arm, round=repeat+1, disposition=name,
                                           count=n, share=ratio(n,dispositions['offered'])))
        averaged={rid:{k:mean_known([r[k] for r in reps]) for k in reps[0]} for rid,reps in rounds.items()}
        groups[arm]=averaged
        for rid,category,*_ in references['native']:
            details.append(dict(arm=arm,id=rid,category=category,**averaged[rid]))
        avg={}
        for field in next(iter(averaged.values())):
            per_cat=[mean_known([averaged[rid][field] for rid,cat,*_ in references['native'] if cat==c])
                     for c in CATEGORIES]
            avg[field]=mean_known(per_cat)
        summary.append(dict(arm=arm,requests=80,rounds=3,**avg,continuous_wall_ms=fmean(continuous),
                            **{'max_'+k:max(v) for k,v in peaks.items()}))
        if arm in 'BD':
            folder, _, rows=cell(root,config,'diagnose',arm,0)
            verify_signature(rows,'diagnose',arm,references)
            stage_hashes[str(folder.relative_to(root))]=sha_file(folder/'complete.json')
            diags.append(diagnostic(rows,read_csv(folder/'layers.csv'),arm))
    for trial,base in COMPARISONS:
        for field in ('request_ms','decode_ms_per_token','decode_demand_copies','decode_prefetch_copies',
                      'decode_total_copies','copy_stream_ms','tail_drain_ms'):
            differences=[]; categories=[]
            for rid,category,*_ in references['native']:
                left,right=groups[trial][rid][field],groups[base][rid][field]
                if left is not None and right is not None:
                    differences.append(left-right); categories.append(category)
            diff,lo,hi=paired_bootstrap(differences,categories)
            pairs.append(dict(candidate=trial,baseline=base,metric=field,paired_requests=len(differences),
                              difference=diff,lo95=lo,hi95=hi))
    folder=root/'report'; folder.mkdir(exist_ok=True)
    files={'system.csv':summary,'paired.csv':pairs,'by_request.csv':details,'readiness.csv':diags,'scheduler.csv':scheduling}
    for name,dataset in files.items():
        write_csv(folder/name,dataset)
    write_summary(folder/'summary.md',summary,pairs,diags)
    result=dict(passed=True,seed=17,bootstrap_requests=2000,warm_streams=True,
                config_sha256=sha_file(root/'config.json'),smoke_sha256=sha_file(root/'smoke_verified.json'),
                workers=stage_hashes,files={name:sha_file(folder/name) for name in (*files,'summary.md')})
    atomic_json(folder/'complete.json',result)
    return result


def write_summary(path, summary, pairs, diags):
    lines=['# WildChat 80 题暖缓存对照','',
           '895 个专家槽，物理第 1 层全部常驻；第 2–26 层分层 LRU。每组使用相同的 80 道题和原生 Top-6，每轮重置，轮内跨请求保留缓存。固定粗库 384 条、细库 64 条，attention 和 MoE 匹配权重为 40% 和 60%。','',
           '| 组别 | 完整请求 ms | decode ms/Token | 按需复制/题 | 预取复制/题 | 其中两层复制/题 | 整轮连续墙钟 s |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f"| {row['arm']} {ARMS[row['arm']]} | {row['request_ms']:.2f} | {row['decode_ms_per_token']:.3f} | {row['decode_demand_copies']:.1f} | {row['decode_prefetch_copies']:.1f} | {row['twoahead_started']:.1f} | {row['continuous_wall_ms']/1000:.2f} |")
    lines.extend(['','时间差先在同一请求内平均三轮，再在八类内分别按请求配对重采样 2,000 次，八类等权，seed 17。负数表示候选更快。','',
                  '| 候选减参照 | 完整请求差及 95% 区间，ms | decode 差及 95% 区间，ms/Token |',
                  '|---|---:|---:|'])
    for trial,base in COMPARISONS:
        values={r['metric']:r for r in pairs if (r['candidate'],r['baseline'])==(trial,base)}
        def ci(k):
            r=values[k]
            return f"{r['difference']:+.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}]"
        lines.append(f"| {trial} − {base} | {ci('request_ms')} | {ci('decode_ms_per_token')} |")
    for base,label in [('B','现有提前一层方案'),('A','按需 LRU')]:
        delta=next(r for r in pairs if r['candidate']=='D' and r['baseline']==base
                   and r['metric']=='decode_ms_per_token')
        outcome=('更快' if delta['hi95']<0 else '更慢' if delta['lo95']>0 else '差异方向未能确定')
        lines.extend(['',f"与{label}相比，D 的 decode 每 Token 配对差为 {delta['difference']:+.3f} ms，本批请求中{outcome}。"])
    lines.extend(['','C−B 衡量启用两层预测的系统代价；D−C 衡量启用额外搬运和调度后整条链路的变化。以下数字来自另跑一轮的 B、D 诊断，覆盖物理层 2–26。','',
                  '| 组别 | 真实需求点逐项就绪 | 真实六项全部就绪 | 额外物理复制 | 副本就绪 | 仍在途 | 需求点后才提交 | 丢失驻留 | 未知 | 真实需要且就绪 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for d in diags:
        lines.append(f"| {d['arm']} | {d['demand_ready_rate']:.2%} | {d['demand_all6_rate']:.2%} | {d['two_issued']} | {d['two_ready']} | {d['two_inflight']} | {d['two_late_at_checkpoint']} | {d['two_lost']} | {d['two_unknown']} | {d['two_selected_ready']} |")
    d=diags[1]
    lines.extend(['',f"额外复制覆盖了 {d['two_displaced']} 个已有副本，其中 {d['two_displaced_key_demand_later']} 个受害专家在本请求内再次被原生 Gate 选中，{d['two_displaced_key_missing_at_next_demand']} 个在首次再次被选中时缺失或槽正被预留。此记录截止到本请求结束。",
                  '',f"真实缺失批次出现时仍观察到额外复制未完成的次数为 {d['missing_native_batches_while_two_pending']}。同时有 {d['normal_offers_while_two_pending']} 次普通一层预取结果提交发生在额外复制未完成期间。此处只是时间重叠；每笔复制对需求造成的独立延迟未测。就绪点在原生 ID 可供调度后、第一次申请专家前；已驻留专家也计入真实需求就绪率。",
                  '', '诊断的模型流等待括号含事件提交间隙和同步依赖，可与其他工作重叠。连续墙钟含各请求的维护、校验和收尾。区间只描述这批固定顺序的请求。',
                  '', '[逐组结果](system.csv) · [配对差值](paired.csv) · [逐请求结果](by_request.csv) · [独立诊断](readiness.csv) · [额外尝试去向](scheduler.csv)'])
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    report(p.parse_args().root)
