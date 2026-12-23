"""Verify completed local-cross-layer stages and atomically publish a report."""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import statistics
import tempfile
import time

from .common import atomic_json,check_lease,read_json,sha_file

ROOT=Path('/opt/moe/data/results/local_cross_layer_optimized_v1')
METHODS=('pure','baseline','optimized_local')


def _csv(path):
    with Path(path).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))


def _inventory(base, receipt, expected):
    outputs=receipt.get('outputs')
    if not isinstance(outputs,dict) or set(outputs)!=set(expected):raise ValueError('Output inventory differs')
    for name,wanted in outputs.items():
        path=base/name
        if Path(name).name!=name or path.is_symlink() or not path.is_file() or sha_file(path)!=wanted:
            raise ValueError('Output SHA does not match: '+name)


def _verified_receipts(root,precheck):
    eq_path=root/'equivalence/complete.json'; acc_path=root/'accuracy/complete.json'
    replay_path=root/'replay/complete.json'; req_path=root/'request/run/complete.json'
    eq=read_json(eq_path);acc=read_json(acc_path);replay=read_json(replay_path);req=read_json(req_path)
    if not eq.get('passed') or eq.get('requests')!=50 or eq.get('mode')!='full':raise ValueError('50-request full equivalence absent')
    inventory=eq.get('request_receipts')
    if not isinstance(inventory,dict) or len(inventory)!=50:raise ValueError('Equivalence request inventory incomplete')
    for folder,expected in inventory.items():
        if Path(folder).name!=folder or sha_file(root/'equivalence/requests'/folder/'complete.json')!=expected:
            raise ValueError('Equivalence request receipt differs')
    if (not acc.get('passed') or acc.get('requests')!=50 or acc.get('events')!=eq.get('events')
            or acc.get('equivalence_sha256')!=sha_file(eq_path) or acc.get('bootstrap_repetitions')!=2000):
        raise ValueError('Accuracy receipt differs from equivalence')
    _inventory(root/'accuracy',acc,('accuracy_by_request.csv','accuracy_by_layer.csv','accuracy_overall.csv','paired_comparisons.csv'))
    if not replay.get('passed') or replay.get('requests')!=5 or replay.get('rounds')!=3:
        raise ValueError('Five-request replay incomplete')
    _inventory(root/'replay',replay,('timing_events.csv','timing_tokens.csv','timing_requests.csv','timing_summary.csv','setup_and_memory.json'))
    replay_setup=read_json(root/'replay/setup_and_memory.json')
    if replay_setup.get('sample_request_ids')!=precheck['timing_request_ids']:
        raise ValueError('Replay request IDs differ from frozen sample')
    replay_rows=[r for r in _csv(root/'replay/timing_requests.csv') if r.get('kind')=='main']
    actual={(r.get('request_id'),r.get('method'),int(r['round'])) for r in replay_rows}
    expected={(i,m,r) for i in precheck['timing_request_ids'] for m in ('baseline','old_local','optimized_local') for r in range(3)}
    if len(replay_rows)!=45 or actual!=expected:raise ValueError('Replay timing trial coordinates differ')
    if (not req.get('passed') or req.get('trials')!=45 or req.get('rounds')!=3 or
            req.get('request_ids')!=precheck['timing_request_ids'] or req.get('full_token_ids_equal') is not True):
        raise ValueError('45 complete serial trials required')
    latency=root/'request/run/request_latency.csv'
    if sha_file(latency)!=req.get('request_latency_sha256'):raise ValueError('Request latency CSV changed')
    trial_receipts=req.get('trial_receipts')
    if not isinstance(trial_receipts,dict) or len(trial_receipts)!=45:raise ValueError('Trial receipts incomplete')
    observed=set()
    for name,wanted in trial_receipts.items():
        if Path(name).name!=name:raise ValueError('Unsafe trial name')
        path=root/'request/run/trials'/name
        if path.is_symlink() or sha_file(path)!=wanted:raise ValueError('Trial receipt changed')
        trial=read_json(path)
        key=(trial.get('request_id'),trial.get('method'),trial.get('round'))
        if not trial.get('passed') or trial.get('identity')!=req['identity'] or key in observed:raise ValueError('Bad or duplicate trial identity')
        observed.add(key)
    expected={(i,m,r) for i in precheck['timing_request_ids'] for m in METHODS for r in range(3)}
    if observed!=expected:raise ValueError('Trial coordinates incomplete')
    return {'equivalence':eq,'accuracy':acc,'replay':replay,'request':req}


def _audit_documents(root, eq, lease):
    rows=[];total_events=0;total_candidates=0;order_differences=0;max_score={}
    for name,receipt_sha in sorted(eq['request_receipts'].items()):
        check_lease(lease)
        folder=root/'equivalence/requests'/name;receipt=read_json(folder/'complete.json')
        events=folder/'events.jsonl.gz'
        if (not receipt.get('passed') or receipt.get('identity')!=eq.get('identity') or
            not events.is_file() or events.is_symlink() or sha_file(events)!=receipt.get('events_sha256')):
            raise ValueError('Equivalence event audit differs: '+name)
        total_events+=receipt['events'];total_candidates+=receipt['candidate_rows_audited']
        order_differences+=receipt.get('top6_order_differences',0)
        for key,value in receipt.get('max_score_abs_error',{}).items():
            max_score[key]=max(max_score.get(key,0.0),float(value))
        rows.append({'request_id':receipt['request_id'],'events':receipt['events'],
                     'candidate_rows_audited':receipt['candidate_rows_audited'],
                     'request_receipt_path':str((folder/'complete.json').relative_to(root)),
                     'request_receipt_sha256':receipt_sha,'event_audit_path':str(events.relative_to(root)),
                     'event_audit_sha256':receipt['events_sha256'],
                     'top6_order_differences':receipt.get('top6_order_differences',0),
                     'max_score_abs_error':receipt.get('max_score_abs_error',{})})
    if len(rows)!=50 or total_events!=eq['events']:raise ValueError('Equivalence audit event inventory incomplete')
    source_sha=sha_file(root/'equivalence/complete.json')
    candidate={'passed':True,'requests':len(rows),'events':total_events,
               'candidate_rows_audited':total_candidates,'max_score_abs_error':max_score,
               'source_equivalence_complete_sha256':source_sha,'request_audits':rows,
               'note':'The referenced compressed per-event audits preserve candidate pool counts, mask SHA and score differences.'}
    equivalent={'passed':True,'requests':len(rows),'events':total_events,
                'top6_order_differences':order_differences,'source_equivalence_complete_sha256':source_sha,
                'strict_set_equality':'all audited candidate and Top-6 sets matched; original Top-6 order differences counted separately',
                'semantics':eq.get('semantics'),'binding':eq.get('binding'),'request_audits':rows}
    return candidate,equivalent


def _num(value):
    if value is None or value=='':return None
    try:return float(value)
    except (TypeError,ValueError):return None


def _fmt(value,places=4):
    x=_num(value)
    return '未测' if x is None else f'{x:.{places}f}'


def _markdown_table(headers,rows):
    def clean(value):return str(value).replace('|','\\|').replace('\n',' ')
    return '| '+' | '.join(map(clean,headers))+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(clean,row))+' |\n' for row in rows)


def _request_summary(rows,ids):
    keyed={(r['request_id'],r['method'],int(r['round'])):r for r in rows}
    expected={(i,m,r) for i in ids for m in METHODS for r in range(3)}
    if len(rows)!=45 or set(keyed)!=expected:raise ValueError('Request CSV coordinates differ')
    out=[]
    for i in ids:
        row={'request_id':i}
        for method in METHODS:
            trials=[keyed[(i,method,r)] for r in range(3)]
            for field in ('request_wall_ms','decode_wall_ms','decode_ms_per_token','prefill_first_token_ready_wall_ms',
                          'relative_pure_request_ms','relative_baseline_request_ms'):
                values=[_num(t[field]) for t in trials]
                row[method+'_'+field]=statistics.mean(values) if all(x is not None for x in values) else None
            tokens={t['generated_token_ids'] for t in trials}
            stops={t['stop_reason'] for t in trials}
            if len(tokens)!=1 or len(stops)!=1:raise ValueError('Token sequence or stop reason differs across rounds')
        sequences={keyed[(i,m,r)]['generated_token_ids'] for m in METHODS for r in range(3)}
        stops={keyed[(i,m,r)]['stop_reason'] for m in METHODS for r in range(3)}
        if len(sequences)!=1 or len(stops)!=1:raise ValueError('Methods changed native output')
        out.append(row)
    return out


def _summary(root,pre,trial_rows,request_summary):
    acc=_csv(root/'accuracy/accuracy_overall.csv')
    pair=_csv(root/'accuracy/paired_comparisons.csv')
    timing=_csv(root/'replay/timing_summary.csv')
    event_path=root/'replay/timing_events.csv'
    accuracy_rows=[]
    for row in acc:
        if row.get('scope')=='main':
            accuracy_rows.append((row.get('stage'),row.get('method'),_fmt(row.get('recall_at_6')),
                                  _fmt(row.get('exact_match')),_fmt(row.get('fallback_rate'))))
    if len(accuracy_rows)!=6:raise ValueError('Main accuracy summary is incomplete')
    time_rows=[]
    for row in timing:
        if row.get('layer')=='all' and row.get('token_period')=='all' and row.get('stage') in ('first','corrected','both_token_wall','request_wall'):
            time_rows.append(tuple(row.get(k,'') for k in ('method','stage','n_events','mean_ms','p50_ms','p95_ms')))
    if len(time_rows)!=12:raise ValueError('Replay timing summary incomplete')
    prof=defaultdict(lambda:defaultdict(list))
    fields=('query_preparation_projection_ms','attention_matching_ms','matching_ms','mask_select_ms',
            'value_fetch_transfer_ms','residual_compose_ms','native_route_id_delivery_ms')
    for r in _csv(event_path):
        if r.get('kind')=='profile':
            for field in fields:
                x=_num(r.get(field))
                if x is not None:prof[(r['method'],r['stage'])][field].append(x)
    prof_rows=[]
    for (method,stage),values in sorted(prof.items()):
        prof_rows.append([method,stage]+[_fmt(statistics.mean(values[f]),3) if values[f] else '未测' for f in fields])
    req_rows=[]
    for r in request_summary:
        req_rows.append([r['request_id']]+[_fmt(r[m+'_request_wall_ms'],1) for m in METHODS]+
                        [_fmt(r['optimized_local_relative_pure_request_ms'],1),_fmt(r['optimized_local_relative_baseline_request_ms'],1)])
    cold=[r for r in acc if r.get('scope')=='cold_start']
    cold_rows=[(r.get('stage'),r.get('method'),_fmt(r.get('recall_at_6')),_fmt(r.get('exact_match')),_fmt(r.get('fallback_rate'))) for r in cold]
    paired_rows=[]
    for r in pair:
        if r.get('scope')=='main' and r.get('layer')=='all':
            paired_rows.append([r['stage'],r['comparison'],r['metric'],_fmt(r['mean']),_fmt(r['ci_low']),_fmt(r['ci_high'])])
    if len(paired_rows)!=12:raise ValueError('Paired request bootstrap summary incomplete')
    decode_rows=[]
    for method in METHODS:
        vals=[r[method+'_decode_ms_per_token'] for r in request_summary]
        prefill=[r[method+'_prefill_first_token_ready_wall_ms'] for r in request_summary]
        decode_rows.append((method,_fmt(statistics.mean(vals),3) if all(v is not None for v in vals) else '未测',
                            _fmt(statistics.mean(prefill),1) if all(v is not None for v in prefill) else '未测'))
    text=['# GSM8K 局部跨层预测：准确率与计时','',
          '本报告只使用已通过 50 条等价性校验、50 条准确率和固定 5 条各 3 轮计时的已提交结果。模型真实路由未被预测替换。',
          '', '## 准确率（主事件，首个 decode 排除）','',
          _markdown_table(['阶段','方法','Recall@6','完整集合命中率','回退比例'],accuracy_rows),
          '按请求与目标层等权；逐层结果见 accuracy_by_layer.csv。',
          '', '## 请求配对差值（2,000 次 bootstrap）', '',
          _markdown_table(['阶段','比较','指标','均值','95% 区间下界','95% 区间上界'],paired_rows),
          '', '## 完整请求墙钟（毫秒，每请求三轮平均）','',
          _markdown_table(['请求','纯模型','无未知补偿','优化局部','局部－纯模型','局部－无补偿'],req_rows),
          '从分词和输入准备开始，到生成结束、GPU 完成且最终文本可交付结束；权重加载、历史加载、建库和预热不混入请求墙钟。完整 Token IDs 和停止原因逐次核对一致。',
          '', _markdown_table(['方法','平均 decode 毫秒/Token','平均 prefill 到首 Token 就绪（毫秒）'],decode_rows),
          '先在每个请求内平均三轮，再对五个请求等权平均。',
          '', '## 预测器独立回放（毫秒）','',
          _markdown_table(['方法','阶段','样本数','均值','P50','P95'],time_rows),
          '回放使用相同 5 条请求、3 轮；每 Token 总成本含在线历史维护。回放是预测器开销，不能当作真实模型完整请求延迟。',
          '', '## 独立 profiling 分项均值（毫秒）','',
          _markdown_table(['方法','阶段','查询/投影','attention 匹配','匹配','掩码/选择','值读取/传输','残差合成','原生路由/ID'],prof_rows) if prof_rows else '分项未测。',
          '这些数据来自独立 profiling，分项可能重叠，不能相加替代独立墙钟。',
          '', '## 冷启动、内存与限制','',
          (_markdown_table(['阶段','方法','Recall@6','完整集合命中率','回退比例'],cold_rows) if cold_rows else '冷启动结果未测。'),
          '实际参数设备分布、原始历史、键、每请求索引、RSS、GPU 峰值和离线成本见 setup_and_memory.json 与 request_latency.csv。',
          '真实接入是串行实现：CPU 收到预测 ID 后模型才继续执行；按时率只反映串行阻塞，不能说明预测开销已被隐藏。CPU 与 GPU 的精确有符号剩余时间未测。',
          '本轮不测专家传输、缓存调度或吞吐收益；置信区间仅描述当前重叠留一历史库条件下的不确定性。','']
    return '\n'.join(text)


def _atomic_text(path,text):
    path=Path(path);fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as stream:stream.write(text);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def _write_csv(path, rows):
    if not rows:raise ValueError('Refusing to write empty request summary')
    path=Path(path);fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def _copy(source,target):
    target=Path(target);fd,name=tempfile.mkstemp(prefix='.'+target.name+'.',suffix='.partial',dir=target.parent)
    try:
        with open(source,'rb') as src,os.fdopen(fd,'wb') as out:
            shutil.copyfileobj(src,out,1<<20);out.flush();os.fsync(out.fileno())
        os.replace(name,target)
    finally:
        if os.path.exists(name):os.unlink(name)


def finalize(job):
    from .history_v2_budget import v2_budget
    started=time.perf_counter_ns();root=Path(job['output_dir']).resolve()
    if root!=ROOT.resolve() or not job.get('lease_path') or job.get('result_limit_bytes')!=24<<30:
        raise ValueError('Finalizer requires fixed output root, 24 GiB budget and guarded lease')
    check_lease(job['lease_path']);pre=read_json(job['source_precheck_path'])
    if not pre.get('passed') or len(pre.get('timing_request_ids',[]))!=5:raise ValueError('Fixed timing precheck absent')
    receipts=_verified_receipts(root,pre)
    candidate_audit,equivalence_audit=_audit_documents(root,receipts['equivalence'],job['lease_path'])
    trials=_csv(root/'request/run/request_latency.csv')
    per_request=_request_summary(trials,pre['timing_request_ids']);summary=_summary(root,pre,trials,per_request)
    copies={name:root/'accuracy'/name for name in receipts['accuracy']['outputs']}
    copies.update({name:root/'replay'/name for name in ('timing_events.csv','timing_tokens.csv','timing_requests.csv','timing_summary.csv')})
    copies['decode_overhead.csv']=root/'request/run/request_latency.csv'
    copies['predictor_timing_events.csv']=root/'replay/timing_events.csv'
    copies['predictor_timing_summary.csv']=root/'replay/timing_summary.csv'
    extra=sum(path.stat().st_size for path in copies.values())+(4<<20)
    v2_budget(extra,limit_bytes=job['result_limit_bytes'])
    for name,source in copies.items():check_lease(job['lease_path']);_copy(source,root/name)
    _write_csv(root/'request_summary.csv',per_request)
    start_path=root/'experiment_start.json';start_time=None;wall_reason='缺少 experiment_start.json 的合法 started_unix'
    if start_path.is_file():
        start=read_json(start_path).get('started_unix')
        if isinstance(start,(int,float)) and not isinstance(start,bool) and 0<start<=time.time():
            start_time=float(start);wall_reason=None
    total_wall=time.time()-start_time if start_time is not None else None
    setup={'dataset':'GSM8K main/test', 'model_revision':pre['model_revision'],
           'precheck_sha256':sha_file(job['source_precheck_path']),
           'replay':read_json(root/'replay/setup_and_memory.json'),
           'serial_request':read_json(root/'request/run/setup.json'),
           'run_total_wall_seconds_including_wait':total_wall,
           'run_total_wall_reason':wall_reason,
           'run_total_wall_method':'wall clock from experiment_start.json started_unix; includes guard wait' if start_time is not None else None,
           'finalize_wall_seconds':(time.perf_counter_ns()-started)/1e9,
           'scope':'Separate workers; per-worker memory peaks must not be added as simultaneous occupancy.'}
    check_lease(job['lease_path']);atomic_json(root/'candidate_audit.json',candidate_audit)
    atomic_json(root/'equivalence_audit.json',equivalence_audit)
    atomic_json(root/'setup_and_memory.json',setup)
    summary+='\n全轮墙钟（含守护等待）：'+(f'{total_wall:.1f} 秒。' if total_wall is not None else '未测：'+wall_reason+'。')+'\n'
    summary+='\n候选池与逐事件校验的来源、摘要及文件 SHA 见 candidate_audit.json 和 equivalence_audit.json。\n'
    _atomic_text(root/'summary.md',summary)
    files=sorted([*copies,'request_summary.csv','candidate_audit.json','equivalence_audit.json','setup_and_memory.json','summary.md'])
    check_lease(job['lease_path']);v2_budget(limit_bytes=job['result_limit_bytes'])
    test_file=Path(__file__).resolve().parent.parent/'tests/test_local_opt_finalize.py'
    if not test_file.is_file():raise ValueError('Finalizer test source missing')
    result={'passed':True,'requests_accuracy':50,'requests_timing':5,'request_trials':45,
            'finalizer_source_sha256':sha_file(__file__),'finalizer_test_sha256':sha_file(test_file),
            'source_receipts':{name:sha_file(path) for name,path in {
                'equivalence':root/'equivalence/complete.json','accuracy':root/'accuracy/complete.json',
                'replay':root/'replay/complete.json','request':root/'request/run/complete.json'}.items()},
            'outputs':{name:sha_file(root/name) for name in files}}
    atomic_json(root/'complete.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    args=parser.parse_args();print(json.dumps(finalize(read_json(args.job)),ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
