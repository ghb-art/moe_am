"""First WildChat result: three measured D streams paired with frozen historical A and B."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_report import mean_known, paired_bootstrap, read_run
from .common import atomic_json, read_json, sha_file
from .idle_twoahead_report import (ARMS, CATEGORIES, cell, diagnostic, observations, ratio,
                                   read_csv, require, require_full_cohort, verify_signature)


TIMING = ('request_ms', 'decode_ms_per_token', 'prefill_ms', 'text_ready_ms', 'tail_drain_ms',
          'decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies', 'decode_transfer_bytes',
          'copy_stream_ms', 'one_core_us', 'one_submit_to_id_us', 'two_core_us', 'two_top1_in_native6',
          'two_recall_at_6', 'twoahead_started')
COMPARABLE = ('request_ms', 'decode_ms_per_token', 'decode_demand_copies', 'decode_prefetch_copies',
              'decode_total_copies', 'copy_stream_ms', 'tail_drain_ms')


def history(config):
    root=Path(config['reference_root'])
    top=read_json(root/'complete.json')
    proof=root/'report/complete.json'
    require(top['passed'] is True and sha_file(root/'config.json')==top['config_sha256']==config['reference_config_sha256']
            and sha_file(proof)==top['report_sha256'], 'Historical experiment seal differs')
    report=read_json(proof)
    require(report['passed'] is True and report['config_sha256']==top['config_sha256'], 'Historical report is incomplete')
    return root, report['workers']


def historical_cell(root, config, worker_hashes, stage, arm, repeat):
    raw={'A':'demand','B':'local'}[arm]
    folder, receipt, rows=read_run(root,stage,'lru',raw,repeat)
    path=folder/'complete.json'
    identity=sha_file(path)
    require(identity==worker_hashes[str(folder.relative_to(root))], f'Changed historical receipt {path}')
    if stage=='timing':
        require(identity==config['references'][str(path)], f'Changed frozen timing reference {path}')
    require(receipt['binding']==config['history_binding'] and receipt['order_sha256']==config['order_sha256']
            and receipt['rows']==80 and [int(r['index']) for r in rows]==list(range(80)) and
            sha_file(receipt['setup_path'])==receipt['setup_sha256'], f'Changed historical inputs or layout at {path}')
    require_full_cohort([dict(request_id=r['id'],category=r['category']) for r in rows],per_category=10)
    return folder, receipt, rows


def gate_pre(rows, layers):
    """Reconcile every original Gate-pre row. The ID-ready checkpoint was absent there."""
    by_id={r['id']:r for r in rows}
    seen=set(); total=Counter(); wait_ms=0.0
    for row in layers:
        rid,layer=row['id'],int(row['layer'])
        check= int(row['checks'])
        require(rid in by_id and 1<=layer<=26 and (rid,layer) not in seen and
                int(by_id[rid]['index'])==int(row['index']) and check==int(by_id[rid]['decode_steps']),
                'Incomplete historical Gate-pre layer')
        seen.add((rid,layer))
        states=[int(row[k]) for k in ('ready','copy_pending','missing_or_reserved','unknown')]
        all6=int(row['all6_ready'])
        require(min(states)>=0 and sum(states)==6*check and 0<=6*all6<=states[0], 'Invalid Gate-pre counts')
        if layer>1:
            total.update(dict(checks=check,ready=states[0],all6=all6,unknown=states[3],
                              wait_brackets=int(row['wait_brackets'])))
            wait_ms+=float(row['wait_bracket_ms'])
    require(len(seen)==26*len(rows),'Missing historical diagnostic layer')
    return dict(events=total['checks'], gatepre_ready_rate=ratio(total['ready'],6*total['checks']),
                gatepre_all6_rate=ratio(total['all6'],total['checks']),gatepre_unknown=total['unknown'],
                wait_brackets=total['wait_brackets'],wait_bracket_ms=wait_ms,
                wait_bracket_ms_per_token=ratio(wait_ms,sum(int(r['decode_steps']) for r in rows)))


def paired(results, frozen):
    out=[]
    for base in ('A','B'):
        for field in COMPARABLE:
            differences=[];categories=[]
            for rid,category,*_ in frozen:
                current,ref=results['D'][rid][field],results[base][rid][field]
                if current is not None and ref is not None:
                    differences.append(current-ref)
                    categories.append(category)
            mean,lo,hi=paired_bootstrap(differences,categories)
            out.append(dict(trial='D', historical_reference=base, metric=field,
                            paired_requests=len(differences), difference=mean, lo95=lo, hi95=hi))
    return out


def report(root,budget=None):
    root=Path(root)
    if budget is None:
        from .idle_twoahead import budget
    budget(4<<20)
    cfg=read_json(root/'config.json')
    baseline,worker_hashes=history(cfg)
    ids=Path(cfg['input_path'])
    require(sha_file(ids)==cfg['input_sha256'], 'Frozen request manifest changed')
    with ids.open(encoding='utf8') as stream:
        order=[(r['id'],r['category']) for r in (json.loads(line) for line in stream if line.strip())]
    groups, signatures, manifest={}, {}, {}
    summaries=[]; by_request=[]; streams=[]; readiness=[]; actions=[]
    extra=None
    for arm in ('A','B','D'):
        origin='current' if arm=='D' else 'historical'
        per_request={rid:[] for rid,_ in order}
        peaks={k:[] for k in ('device_sample_peak','gpu_allocated_bytes','gpu_reserved_bytes','cpu_rss_bytes')}
        continuous=[]
        for stage,repeat in [('timing',n) for n in range(3)]+[('diagnose',0)]:
            if arm=='D':
                folder,receipt,rows=cell(root,cfg,stage,'D',repeat)
            else:
                folder,receipt,rows=historical_cell(baseline,cfg,worker_hashes,stage,arm,repeat)
            require(order==[(r['id'],r['category']) for r in rows],'Inputs differ from frozen 80-question order')
            verify_signature(rows,stage,arm,signatures)
            manifest[str(folder/'complete.json')]=sha_file(folder/'complete.json')
            setup=read_json(receipt['setup_path'])
            if stage=='diagnose':
                layers=read_csv(folder/'layers.csv')
                row=dict(arm=arm,origin=origin,**gate_pre(rows,layers),
                         native_id_ready_rate=None,native_id_all6_rate=None,
                         attributable_extra_wait_ms=None)
                if arm=='D':
                    extra=diagnostic(rows,layers,arm)
                    row.update(native_id_ready_rate=extra['demand_ready_rate'],
                               native_id_all6_rate=extra['demand_all6_rate'])
                readiness.append(row)
                continue
            wall=receipt['wall']
            continuous.append(wall['continuous_ms'])
            streams.append(dict(arm=arm,origin=origin,round=repeat+1,requests=len(rows),
                                decode_tokens=sum(int(r['decode_steps']) for r in rows),
                                continuous_ms=wall['continuous_ms'],warmup_reset_ms=wall['warmup_and_reset_ms'],
                                model_load_seconds=setup.get('model_load_seconds'),
                                history_setup_seconds=setup.get('history_setup_seconds'),
                                setup_seconds=setup.get('setup_seconds'),
                                worker_wall_ms=wall.get('worker_wall_ms'),
                                worker_cleanup_seconds=receipt.get('worker_cleanup_seconds')))
            dispositions=Counter()
            for row in rows:
                obs=observations(row)
                require(int(row['inflight_max'])<=1 and row['decode_wait_ms']=='', 'Unexpected formal probe or extra credit')
                if arm=='D':
                    counts=json.loads(row['twoahead_scheduler_counts'])
                    require(obs['twoahead_attempts']==25*int(row['decode_steps'])==counts['offered'] and
                            sum(v for k,v in counts.items() if k!='offered')==counts['offered'] and
                            obs['twoahead_started']==counts['started']<=obs['decode_prefetch_copies'],
                            'Unreconciled extra transfer count')
                    dispositions.update(counts)
                else:
                    obs['twoahead_started']=0
                per_request[row['id']].append({k:obs[k] for k in TIMING})
                for k in peaks:
                    peaks[k].append(int(row[k]))
            if arm=='D':
                actions.extend(dict(round=repeat+1,action=k,count=n,share=ratio(n,dispositions['offered']))
                               for k,n in sorted(dispositions.items()))
        averaged={rid:{k:mean_known([r[k] for r in reps]) for k in TIMING} for rid,reps in per_request.items()}
        groups[arm]=averaged
        by_request.extend(dict(arm=arm,origin=origin,id=rid,category=cat,**averaged[rid]) for rid,cat in order)
        mean={k:mean_known([mean_known([averaged[rid][k] for rid,c in order if c==cat])
                            for cat in CATEGORIES]) for k in TIMING}
        summaries.append(dict(arm=arm,origin=origin,requests=80,rounds=3,**mean,
                              continuous_wall_ms=fmean(continuous),**{'max_'+k:max(v) for k,v in peaks.items()}))
    pairs=paired(groups,signatures['native'])
    out=root/'first_report'; out.mkdir(exist_ok=True)
    files={'system.csv':summaries,'paired.csv':pairs,'by_request.csv':by_request,
           'streams.csv':streams,'readiness.csv':readiness,'extra_diagnostic.csv':[extra],
           'scheduler.csv':actions}
    for name,rows in files.items():
        write_csv(out/name,rows)
    write_summary(out/'summary.md',summaries,pairs,readiness,extra)
    result=dict(passed=True,historical_arms=['A','B'],current_arms=['D'],seed=17,
                bootstrap_draws=2000,requests=80,rounds=3,
                config_sha256=sha_file(root/'config.json'),report_source_sha256=sha_file(__file__),
                historical_final_sha256=sha_file(baseline/'complete.json'),workers=manifest,
                files={name:sha_file(out/name) for name in (*files,'summary.md')})
    atomic_json(out/'complete.json',result)
    return result


def write_summary(path,summary,pairs,readiness,extra):
    lines=['# WildChat 80 题首份对照结果','',
           'D 在本轮实测。A、B 来自先前封存的三轮暖缓存计时。三种方法使用相同题目、顺序、原生路由和生成结果。第 1 层全部常驻；共 895 槽，分层 LRU，24 GB 显存采样目标，一条 H2D 流、最多一笔预取在途。B 和 D 的普通一层预测逐请求摘要一致。','',
           '| 方法 | 完整请求 ms | decode ms/Token | 按需复制/题 | 预取复制/题 | 其中额外两层复制/题 | 连续 80 题墙钟 s |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        label='本轮' if s['arm']=='D' else '历史'
        lines.append(f"| {label} {s['arm']} {ARMS[s['arm']]} | {s['request_ms']:.2f} | {s['decode_ms_per_token']:.3f} | {s['decode_demand_copies']:.1f} | {s['decode_prefetch_copies']:.1f} | {s['twoahead_started']:.1f} | {s['continuous_wall_ms']/1000:.2f} |")
    for base in ('A','B'):
        lookup={p['metric']:p for p in pairs if p['historical_reference']==base}
        r,d=lookup['request_ms'],lookup['decode_ms_per_token']
        lines.extend(['',f"D 减历史 {base}，完整请求 {r['difference']:+.2f} ms（95% 区间 {r['lo95']:+.2f} 至 {r['hi95']:+.2f}）；decode {d['difference']:+.3f} ms/Token（{d['lo95']:+.3f} 至 {d['hi95']:+.3f}）。负值表示本轮 D 用时较短。"])
    lines.extend(['','每题先平均三轮，再在八个类别内配对重采样整题，八类等权，seed 17，2,000 次。A、B 和 D 的测量日期或时段不同，区间只描述这些请求的配对波动；跨轮环境和调度波动仍可能影响差值。',
                  '', '## 独立就绪与等待诊断','',
                  '第 2–26 层的 Gate 前就绪率可以横向比较。原生 ID 返回后、首次按需获取前的同代驻留检查只在本轮 D 执行。','',
                  '| 方法 | Gate 前逐项就绪 | Gate 前六项均就绪 | 原生 ID 返回后逐项就绪 | 原生 ID 返回后六项均就绪 | 模型流等待括号 ms/Token |',
                  '|---|---:|---:|---:|---:|---:|'])
    for r in readiness:
        def pct(x):
            return '未测' if x is None else format(x,'.2%')
        lines.append(f"| {r['arm']} | {pct(r['gatepre_ready_rate'])} | {pct(r['gatepre_all6_rate'])} | {pct(r['native_id_ready_rate'])} | {pct(r['native_id_all6_rate'])} | {r['wait_bracket_ms_per_token']:.3f} |")
    lines.extend(['',f"独立诊断中，D 发起额外物理复制 {extra['two_issued']} 笔。在目标层真实 ID 返回时，已完成且仍驻留 {extra['two_ready']} 笔，复制未完成 {extra['two_inflight']} 笔，之后才提交 {extra['two_late_at_checkpoint']} 笔，已丢失驻留 {extra['two_lost']} 笔，未知 {extra['two_unknown']} 笔。其中真实需要且就绪 {extra['two_selected_ready']} 笔。",
                  '',f"有 {extra['missing_native_batches_while_two_pending']} 个真实缺失批次到达时，额外复制仍未完成。模型流等待括号只记录实际设置的依赖，包含事件开销和提交间隙。额外复制单独造成的等待未测。各组完整请求耗时取自另跑的无探针正式计时。",
                  '', '[逐组计时与内存](system.csv) · [配对区间](paired.csv) · [逐请求对照](by_request.csv) · [建库、加载、预热与整流墙钟](streams.csv) · [就绪与等待](readiness.csv) · [额外复制明细汇总](extra_diagnostic.csv) · [调度去向](scheduler.csv)'])
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    report(p.parse_args().root)
