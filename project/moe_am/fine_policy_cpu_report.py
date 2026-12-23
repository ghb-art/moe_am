"""Read sealed paired CPU replays and report request-equal results; no GPU."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics
import tempfile
import os

from .common import atomic_json, check_lease, now, read_json, sha_file
from . import fine_policy_stream as stream


def _csv(path, rows):
    rows=list(rows)
    if not rows: raise ValueError('Cannot publish an empty report table')
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',newline='',dir=path.parent,delete=False) as f:
        temp=Path(f.name)
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        f.flush();os.fsync(f.fileno())
    try:
        if path.exists():
            if sha_file(path)!=sha_file(temp):raise ValueError('Existing report table differs: '+str(path))
        else:os.link(temp,path)
    finally:temp.unlink(missing_ok=True)


def _json_once(path,value):
    if path.exists():
        if read_json(path)!=value:raise ValueError('Existing report JSON differs: '+str(path))
    else:atomic_json(path,value)


def _records(folder, phase, guard):
    folder=Path(folder);binding=read_json(folder/'binding.json')
    receipt=stream._completed(folder,binding)
    if not receipt or receipt['phase']!=phase or receipt['request_count']!=400:
        raise ValueError('Complete sealed 400-request '+phase+' stream required')
    result=[]
    for name in sorted(receipt['request_receipts']):
        guard();row=read_json(folder/'requests'/name)
        if row['position']>=400:raise ValueError('Invalid request position')
        result.append(row)
    if len(result)!=400:raise ValueError('Incomplete request receipts')
    return binding,receipt,result


def _mean(values):
    return statistics.mean(values) if values else None


def generate(quality_dir, timing_dirs, lock_path, output, *, lease=None):
    """Report all policies, post-selection 40, and full stream separately.

    Timings are CPU replay estimates, not GPU decode or end-to-end throughput.
    An existing complete report is checked and returned without replacing it.
    """
    output=Path(output).resolve();root=stream.EXPERIMENT_ROOT.resolve()
    if output==root or not output.is_relative_to(root):raise ValueError('Unsafe report location')
    if len(timing_dirs)!=3:raise ValueError('Exactly three timing rounds required')
    guard=lambda:check_lease(lease)
    guard();quality_binding,quality_receipt,quality_records=_records(quality_dir,'quality',guard)
    lock=stream._verify_policy_lock(lock_path,quality_binding)
    timings=[];timing_receipts=[];round_numbers=set()
    for folder in timing_dirs:
        binding,receipt,records=_records(folder,'timing',guard)
        if stream._lock_binding_fields(binding)!=stream._lock_binding_fields(quality_binding):
            raise ValueError('Timing and quality data bindings differ')
        r=binding['timing']['round'];round_numbers.add(r);timing_receipts.append(receipt)
        for rec in records:
            if rec['measured']:
                for policy in stream.POLICIES:timings.extend(rec['policies'][policy]['requests'])
    if round_numbers!={0,1,2}:raise ValueError('Missing or duplicate timing rounds')
    quality=[entry for rec in quality_records for p in stream.POLICIES
             for entry in rec['policies'][p]['requests']]
    main={(r['policy'],r['request_id']):r for r in quality if r['scope']=='main'}
    group=defaultdict(dict)
    for row in timings:
        if row['scope']=='main':group[row['policy'],row['request_id']][row['round']]=row
    rows=[]
    for (policy,rid),q in sorted(main.items(),key=lambda x:(x[1]['analysis_split'],x[1]['category'],x[0][1],x[0][0])):
        rec={'analysis_split':q['analysis_split'],'category':q['category'],'request_id':rid,
             'policy':policy,'n_events':q['n_events'],'recall_at_6':q['recall_at_6'],
             'exact_match':q['exact_match'],'fine_selected_rate':q['fine_selected_rate'],
             'fallback_rate':q['fallback_rate']}
        rounds=group.get((policy,rid),{})
        if rounds and set(rounds)!={0,1,2}:raise ValueError('Incomplete request timing rounds')
        for metric in ('core_mean_us','ready_mean_us','token_mean_ms'):
            rec[metric]=_mean([v[metric] for v in rounds.values() if v[metric] is not None])
        base=main.get(('fifo',rid))
        if base is None:raise ValueError('Missing matched FIFO baseline')
        for metric in ('recall_at_6','exact_match'):
            rec[metric+'_minus_fifo']=(rec[metric]-base[metric] if rec[metric] is not None and base[metric] is not None else None)
        b=group.get(('fifo',rid),{})
        for metric in ('core_mean_us','ready_mean_us','token_mean_ms'):
            ref=_mean([v[metric] for v in b.values() if v[metric] is not None])
            rec[metric+'_relative_fifo']=(rec[metric]/ref-1 if rec[metric] is not None and ref else None)
        rows.append(rec)
    by_category=[]
    for split in (stream.EXPLORATION,stream.CONFIRMATION,'full400'):
        for category in (*stream.CATEGORIES,'all_equal_categories'):
            for policy in stream.POLICIES:
                matches=[r for r in rows if r['policy']==policy and
                    (split=='full400' or r['analysis_split']==split) and
                    (category=='all_equal_categories' or r['category']==category)]
                item={'analysis_split':split,'category':category,'policy':policy,
                      'requests':len(matches),'valid_requests':sum(r['n_events']>0 for r in matches)}
                for key in ('recall_at_6','exact_match','fine_selected_rate','fallback_rate',
                            'core_mean_us','ready_mean_us','token_mean_ms',
                            'recall_at_6_minus_fifo','exact_match_minus_fifo',
                            'core_mean_us_relative_fifo','ready_mean_us_relative_fifo',
                            'token_mean_ms_relative_fifo'):
                    # In production every category has the same request quota;
                    # explicitly equal-weight category means even after EOS.
                    categories=stream.CATEGORIES if category=='all_equal_categories' else (category,)
                    class_means=[_mean([r[key] for r in matches if r['category']==c and r[key] is not None]) for c in categories]
                    item[key]=_mean([x for x in class_means if x is not None])
                by_category.append(item)
    comparisons={}
    for split in (stream.EXPLORATION,stream.CONFIRMATION,None):
        guard()
        comparisons[split or 'full400']=stream.compare_policies(quality,timings,split=split,seed=17,draws=2000)
    inputs={'quality_receipt':sha_file(Path(quality_dir)/'complete.json'),
            'timing_receipts':[sha_file(Path(p)/'complete.json') for p in timing_dirs],
            'policy_lock':sha_file(lock_path)}
    receipt_path=output/'complete.json'
    if receipt_path.exists():
        existing=read_json(receipt_path)
        if existing.get('inputs')!=inputs:raise ValueError('Existing report inputs differ')
        for name,sha in existing['outputs'].items():
            if sha_file(output/name)!=sha:raise ValueError('Sealed report changed: '+name)
        return existing
    output.mkdir(parents=True,exist_ok=True)
    _csv(output/'accuracy_timing_by_request.csv',rows)
    _csv(output/'accuracy_timing_by_category.csv',by_category)
    _json_once(output/'paired_bootstrap.json',comparisons)
    text=('CPU真实轨迹回放结果\n'
          f"探索阶段锁定策略: {lock['selected_policy']}\n"
          '结果按请求等权、类别等权；每请求计时先平均三轮。\n'
          '逐类别耗时增幅是每个请求相对配对FIFO的比例变化的等权平均。\n'
          '后40条仅作为时间后段确认，沿用前360条真实历史，并非独立空库。\n'
          '两种比较的置信区间均按请求分层重采样2000次。\n'
          '预测耗时是CPU回放，不是GPU decode或完整模型请求延迟。\n'
          '详细请求、类别、Recall、完整命中及配对耗时见CSV和paired_bootstrap.json。\n')
    textpath=output/'README.zh.txt'
    if textpath.exists():
        if textpath.read_text(encoding='utf-8')!=text:raise ValueError('Existing report text differs')
    else:textpath.write_text(text,encoding='utf-8')
    outputs={name:sha_file(output/name) for name in ('accuracy_timing_by_request.csv',
             'accuracy_timing_by_category.csv','paired_bootstrap.json','README.zh.txt')}
    receipt={'passed':True,'inputs':inputs,'outputs':outputs,'selected_policy':lock['selected_policy'],
             'confirmation_is_independent_empty_cache':False,'generated_at':now()}
    atomic_json(receipt_path,receipt);return receipt
