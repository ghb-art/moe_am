"""Compact, read-only verification and same-round residual-fusion statistics."""
from pathlib import Path
import collections
import math
import statistics

from .common import atomic_json,now,sha_file
from . import prefetch_multihop_report as old

require=old.require
EXTRA=('cpu_rss_bytes','cpu_pss_bytes','prefill_copies','all_physical_copies','all_copy_bytes')
PAIRS=(('current','demand'),('native','demand'),('native','current'))


def validate_request(record,*,steps,arm,reference,truth,audit):
    """Only audit aliases are used; the scientific raw record is never changed."""
    from .prefetch_residual_bench import ARM_META
    require(record['native_residual_enabled'] is (arm=='native'), 'Wrong true-residual implementation')
    canonical='demand' if arm=='demand' else 'd1k4'
    count=old.validate_request(dict(record,method=canonical),steps=steps,arm=canonical,
                              meta=ARM_META[arm],reference=reference,truth=truth)
    expected=25*steps if audit and arm!='demand' else 0
    require(record['audit_checks']==expected, 'Prediction-state audit coverage differs')
    if arm!='demand':
        require(record['queue']['residual_audit_events']==expected, 'Real source residual audit coverage differs')
    require(not any(k in record for k in ('tail_profile_events','expert_submit_profile')),
            'Independent profiling leaked into scientific request timing')
    return count


def aggregate(rows,methods,ids,rounds):
    requests,summary=old.aggregate_trials(rows,methods,ids,rounds)
    for target in requests:
        part=[r for r in rows if (r['id'],r['method'])==(target['id'],target['method'])]
        target.update({key:old._mean([r[key] for r in part]) for key in EXTRA})
    for target in summary:
        part=[r for r in requests if r['method']==target['method']]
        target.update({key:old._mean([r[key] for r in part]) for key in EXTRA})
    return requests,summary


def paired_results(requests,ids):
    index={(r['id'],r['method']):r for r in requests}
    result=[]
    for candidate,reference in PAIRS:
        for metric in old.PAIRED_METRICS:
            differences=[index[rid,candidate][metric]-index[rid,reference][metric] for rid in ids]
            mean,low,high=old.paired_interval(differences)
            result.append(dict(candidate=candidate,reference=reference,metric=metric,
                difference=mean,low=low,high=high,requests=len(ids),repeats_within_request=3,
                bootstrap_repeats=2000,seed=17))
    return result


def meets_goal(paired):
    return all(next(r for r in paired if r['candidate']=='native' and r['reference']=='demand'
                    and r['metric']==metric)['high']<0
               for metric in ('request_ms','decode_ms_per_token'))


def verify_order(rows,ids,methods):
    for rid in ids:
        positions=collections.defaultdict(list)
        for repeat in range(3):
            part=[r for r in rows if r['id']==rid and r['round']==repeat]
            require(len(part)==3 and {r['method'] for r in part}==set(methods)
                    and len({r['first_copy_submit_ns'] for r in part})==3, 'Actual request execution order unknown')
            for position,row in enumerate(sorted(part,key=lambda r:r['first_copy_submit_ns'])):
                positions[row['method']].append(position)
        require(set(positions)==set(methods) and all(sorted(v)==[0,1,2] for v in positions.values()),
                'Three-way request order was not balanced')


def _row(raw,meta):
    row=old._trial_row(raw,meta)
    memory=raw['cpu_memory_after_request']
    require(memory['scope']=='after_request_outside_timing' and type(memory['sampled_ns']) is int,
            'CPU resident-memory sampling boundary differs')
    for name in ('rss_bytes','pss_bytes'):
        value=memory[name]
        require(value is None or (type(value) is int and value>=0), 'Invalid CPU memory sample')
    row.update(cpu_rss_bytes=memory['rss_bytes'],cpu_pss_bytes=memory['pss_bytes'],
        prefill_copies=sum(v['phase']=='prefill' for v in raw['transfers']),
        all_physical_copies=len(raw['transfers']),all_copy_bytes=len(raw['transfers'])*old.EXPERT_BYTES)
    return row


def _input_items(path,cfg,inputs):
    fresh=old._read(path,inputs)
    require(sha_file(path)==cfg['confirmation_sha256'], 'Frozen fresh5 manifest changed')
    items=fresh['requests']
    require(len(items)==5 and [r['id'] for r in items]==fresh['request_ids']
            and fresh['request_ids']==cfg['confirmation_request_ids'], 'Fresh5 request identities differ')
    groups=set()
    for item in items:
        meta=old._read(item['metadata_path'],inputs)
        require(inputs[item['metadata_path']]==item['metadata_sha256'] and meta['passed']
                and meta['id']==item['id'] and meta['input_ids']==item['input_ids'], 'Original input IDs changed')
        groups.add(meta['document_group'])
    require(len(groups)==5, 'Repeated fresh5 document group')
    return items


def _collect(root,phase,items,arms,meta,reference,inputs,*,steps,rounds=None):
    directory=root/phase/('requests' if rounds else '')
    paths=sorted(directory.glob('*.json.gz'))
    require(len(paths)==len(items)*len(arms)*(rounds or 1), 'Incomplete '+phase+' request files')
    truths={r['id']:old._truth(r,inputs) for r in items}
    refs={rid:reference('current',rid) for rid in truths}
    rows=[];seen=set();checks=0;prefill={}
    for path in paths:
        r=old._zipped(path,inputs);rid,arm=r['id'],r['method']
        key=(rid,arm,r['round'] if rounds else 0)
        require(rid in truths and arm in arms and key not in seen, 'Unexpected or duplicate '+phase+' request')
        seen.add(key)
        checks+=validate_request(r,steps=steps,arm=arm,reference=refs[rid] if arm!='demand' else {},
                                 truth=truths[rid],audit=not bool(rounds))
        sequence=[(v['layer'],v['expert']) for v in r['transfers'] if v['phase']=='prefill']
        if rid in prefill:require(prefill[rid]==sequence, 'Cold-cache prefill physical-copy sequence changed')
        else:prefill[rid]=sequence
        if rounds:rows.append(_row(r,meta[arm]))
    if rounds:
        requests,summary=aggregate(rows,arms,[r['id'] for r in items],rounds)
        verify_order(rows,[r['id'] for r in items],arms)
    else:requests,summary=[],[]
    return rows,requests,summary,checks


def _warmups(root,items,arms,reference,inputs):
    paths=sorted((root/'timing/warmup').glob('*.json.gz'))
    require(len(paths)>=len(arms), 'Missing measured-method warmup')
    item=items[0];truth=old._truth(item,inputs);ref=reference('current',item['id'])
    counts=collections.Counter();checks=0
    for path in paths:
        r=old._zipped(path,inputs);arm=r['method']
        require(arm in arms and r['id']==item['id'] and 'round' not in r,
                'Warmup mixed with formal request or another input')
        checks+=validate_request(r,steps=8,arm=arm,reference=ref if arm!='demand' else {},truth=truth,audit=True)
        counts[arm]+=1
    require(set(counts)==set(arms), 'Warmup arm coverage incomplete')
    return dict(requests=len(paths),reference_checks=checks,method_requests=dict(counts),included_in_performance=False)


def report():
    from .prefetch_residual_bench import ROOT,EX,CPU,CONFIRMATION,ARMS,ARM_META,prediction_reference,budget
    inputs={};cfg=old._configuration(ROOT,inputs)
    old._phases(ROOT,cfg,('audit','smoke','timing'),inputs)
    for path,expected in cfg['reused_evidence'].items():
        require(sha_file(path)==expected, 'Reused CPU/parent evidence changed: '+path)
        inputs[path]=expected
    items=_input_items(CONFIRMATION,cfg,inputs)
    trials,requests,summary,checks=_collect(ROOT,'timing',items,ARMS,ARM_META,prediction_reference,inputs,steps=64,rounds=3)
    _,_,_,smoke_checks=_collect(ROOT,'smoke',items[:2],ARMS,ARM_META,prediction_reference,inputs,steps=8)
    require(checks==48000 and smoke_checks==800, 'Actual forecast reference coverage differs')
    warmups=_warmups(ROOT,items,ARMS,prediction_reference,inputs)
    paired=paired_results(requests,[r['id'] for r in items]);speed=meets_goal(paired)
    cpu=old._read(CPU/'cpu/profile_complete.json',inputs)
    eq=old._read(CPU/'cpu/equivalence_summary.json',inputs)
    require(cpu['passed'] and eq['passed'] and eq['requests']==50
            and eq['baseline_checks']==eq['native_checks']==80000
            and eq['original_inputs_unchanged'] and eq['workspace_shared_across_variants'], 'Reused CPU proof differs')
    memory={phase:old._read(ROOT/phase/'memory.json',inputs) for phase in ('smoke','timing')}
    for record in memory.values():require(record['sampled_peak']<13_000_000_000, 'GPU sampled target exceeded')
    setup={phase:old._read(ROOT/phase/'setup.json',inputs) for phase in ('smoke','timing')}
    build_sha=cfg['cpu_build_sha256']
    for record in setup.values():
        require(record['cpu_residual_build_sha256']==build_sha, 'Loaded CPU helper build differs')
    budget(1<<20)
    for name,rows in (('trials.csv',trials),('by_request.csv',requests),('summary.csv',summary),('paired.csv',paired)):
        old._write(ROOT/'report'/name,rows)
    atomic_json(ROOT/'report/setup_and_memory.json',dict(setup=setup,sampled_GPU=memory,
        CPU_RSS_PSS='Actual after-request sample columns in trials/by_request/summary; not an online peak',
        readiness=None,readiness_reason='No readiness probe in formal trials; physical prefetch copies and forecast accuracy do not imply timely readiness',
        instantaneous_GPU_hard_cap=False,raw_events='Original gzip request ledgers retained; no expanded event CSV'))
    fmt=lambda v:'未测/不适用' if v is None else f'{v:.3f}'
    lines=['DeepSeek：仅融合CPU真实残差重建的同轮系统对照','',
        '所有组共用同一模型、完整50题历史、310槽首层常驻布局、原生H2D及完成证明复用、13GB显存采样目标。',
        'current/native均提前一层、联合检索、gamma-only、完整Top-6预测与Top-4预取；native仅改变真实CPU残差重建accept的调用包装。',
        '从未参与此前计时的预选5题，每组每题3轮；轮换三组执行位置。先请求内平均3轮，再对5请求等权。它仍条件于重叠的50题历史库，不是独立数据集泛化证明。','',
        '方法 | 完整请求ms | decode ms/Token | 按需复制 | 预取复制 | 总decode复制 | CPU预测就绪均值ms | CPU排队均值ms | 尾排空ms | CPU RSS/PSS MiB']
    for r in summary:
        mb=lambda x:None if x is None else x/(1<<20)
        lines.append(f"{r['method']} | {fmt(r['request_ms'])} | {fmt(r['decode_ms_per_token'])} | {fmt(r['demand'])} | {fmt(r['prefetch'])} | {fmt(r['copies'])} | {fmt(r['cpu_ready_ms_mean'])} | {fmt(r['cpu_queue_ms_mean'])} | {fmt(r['tail_ms'])} | {fmt(mb(r['cpu_rss_bytes']))}/{fmt(mb(r['cpu_pss_bytes']))}")
    lines+=['','请求级配对差值及2000次bootstrap 95%区间（负值代表候选较快/较少）：']
    lines += [f"{r['candidate']}−{r['reference']} {r['metric']}: {r['difference']:+.6f}，95%CI[{r['low']:+.6f},{r['high']:+.6f}]" for r in paired]
    lines+=['','判定：'+('native相对同轮公平LRU的完整请求和decode差值区间上界均低于0，本批固定条件满足加速判据。' if speed else 'native未同时满足相对同轮公平LRU完整请求及decode差值区间上界低于0，不能确认预取已快于LRU。'),
        '', '复用的CPU原语证据：50题每variant共80,000个真实source状态，A/B共160,000次逐位检查；原轨迹未修改，共用同一输出工作区。',
        f"独立CPU quiet64-Token链：原版 {cpu['summary']['baseline']['quiet_complete64token_chain_ms']['mean']:.6f}ms，融合版 {cpu['summary']['native']['quiet_complete64token_chain_ms']['mean']:.6f}ms。",
        '该数字仅是真实残差重建原语，不是完整预测器或模型decode耗时，不能从GPU实测时延直接减去。',
        f'本轮正式预测参考检查{checks}次，真实smoke检查{smoke_checks}次，warmup另检查{warmups["reference_checks"]}次。',
        '同设备候选、回退、Top-6逐事件对照旧参考；smoke额外逐位核对预测状态、真实残差、原生分支及路由。准确率不重新跑50题，保留原已封存质量参考。',
        'CPU-ready预测时延包含排队、D2H完成等待和计算；并发事件不可相加作为decode因果开销。完整请求包含必要尾排空，实际搬运以物理复制记录计。',
        '各组均使用相同最佳按需执行路径，不能把原生H2D对基线也有效的优化记为预取收益。一个专家仍为17,301,504字节、两次物理H2D。',
        '初始化/建库/预热在setup及warmup原始文件单列。CPU RSS/PSS是计时后采样，GPU记录是采样及PyTorch allocated/reserved，不是瞬时硬上限。',
        '未测：统一时点预取就绪率、纯DMA带宽和真实kernel重叠率。本轮仅判断该CPU融合改动的真实请求效果。']
    (ROOT/'report/RESULTS.txt').write_text('\n'.join(lines)+'\n')
    (ROOT/'REPRODUCE.txt').write_text('cd /opt/moe/project\npython3 -m moe_am.prefetch_residual_bench run\npython3 -m moe_am.prefetch_residual_bench status\n')
    outputs={str(p):sha_file(p) for p in (ROOT/'report').glob('*') if p.is_file()}
    value=dict(passed=True,at=now(),identity=cfg['identity'],trials=45,smokes=6,
        timing_reference_checks=checks,smoke_reference_checks=smoke_checks,warmups=warmups,
        reference_checks=checks+smoke_checks+warmups['reference_checks'],summary=summary,paired=paired,
        native_generation_routes_unchanged=True,confirmation_meets_speed_criterion=speed,
        reused_CPU_only_equivalence_checks=160000,reused_cpu_profile_scope=cpu['scope'],
        inputs=inputs,outputs=outputs,resources=budget(),raw_event_expansion=False)
    atomic_json(ROOT/'independent_verification.json',value)
    return dict(passed=True,confirmation_meets_speed_criterion=speed,
        verification_sha256=sha_file(ROOT/'independent_verification.json'),reference_checks=value['reference_checks'])
