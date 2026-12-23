"""Describe the sealed16-request prefetch pilot; never load a model or run work."""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path('/opt/moe/data/results/deepseek_prefetch_net_small_v1')
VARIANTS = ('demand', 'original', 'optimized', 'selective')
PANELS = ('wildchat', 'gsm8k')
TARGETS = tuple(range(2, 27))


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''): h.update(data)
    return h.hexdigest()


def _bind(path, inputs, expected=None):
    path = Path(path); actual = _sha(path)
    _need(expected is None or expected == actual, 'Completed evidence changed: '+str(path))
    inputs[str(path)] = actual


def _write(path, rows):
    rows = list(rows); fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v
                             for k,v in row.items()})


def _value(value):
    if value is None or value == '': return None
    value = float(value); _need(math.isfinite(value), 'Nonfinite completed metric')
    return value


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def _quantile(values, p):
    values = sorted(values)
    if not values: return None
    x = (len(values)-1)*p; i = int(x); j = min(i+1, len(values)-1)
    return values[i] + (values[j]-values[i])*(x-i)


def paired_difference(reference, candidate, panels, *, replicates=2000, seed=17):
    """Resample whole paired requests within each task panel, then panels equally."""
    _need(set(reference) == set(candidate) == set(panels) and bool(reference), 'Unpaired pilot samples')
    groups = defaultdict(list)
    for rid in sorted(reference):
        a, b = _value(reference[rid]), _value(candidate[rid])
        if a is not None and b is not None: groups[panels[rid]].append(b-a)
    if not groups: return dict(delta=None, ci95_low=None, ci95_high=None, paired_requests=0)
    rng = random.Random(seed); draws = []
    for _ in range(replicates):
        draws.append(_mean(_mean(v[rng.randrange(len(v))] for _ in v) for v in groups.values()))
    return dict(delta=_mean(_mean(v) for v in groups.values()), ci95_low=_quantile(draws,.025),
        ci95_high=_quantile(draws,.975), paired_requests=sum(map(len,groups.values())),
        panels=len(groups), bootstrap_replicates=replicates, bootstrap_seed=seed,
        sampling_unit='whole paired request, stratified panel; panels equal',
        caveat='One measured round; interval does not measure run-to-run stability')


def _sealed_trials(root, stage, inputs):
    base = root/'gpu'/stage; path = base/'complete.json'
    proof = _read(path); _need(proof.get('passed') is True, 'Unsealed GPU stage: '+stage)
    _bind(path, inputs)
    result = []
    for seal_path in sorted(base.glob('*/*/complete.json')):
        seal = _read(seal_path); _need(seal.get('passed') is True, 'Trial did not pass')
        _bind(seal_path, inputs)
        trial_path, detail_path = seal_path.parent/'trial.json', seal_path.parent/'events.json.gz'
        _bind(trial_path, inputs, seal['trial_sha256']); _bind(detail_path, inputs, seal['events_sha256'])
        with gzip.open(detail_path, 'rt', encoding='utf-8') as f: detail = json.load(f)
        result.append((_read(trial_path), detail, str(trial_path)))
    count = proof.get('trials', proof.get('trial_count'))
    if isinstance(count, list): count = len(count)
    _need(count == len(result) and bool(result), 'Stage trial count does not match sealed requests')
    _need(proof.get('resources_closed', True) is True, 'GPU stage did not close resources')
    return result, proof


def _native_sets(detail, steps):
    truth = defaultdict(set)
    for row in detail['demand_events']:
        if row['phase'] == 'decode': truth[int(row['step']), int(row['layer'])].add(int(row['expert']))
    _need(set(truth) == {(t,l) for t in range(steps) for l in range(1,27)}
          and all(len(v)==6 for v in truth.values()), 'Native decode demand panel is incomplete')
    return truth


def _prediction_quality(raw, detail):
    """Actual expert demands provide labels; skipped selective rows remain zeros."""
    steps = int(raw['decode_steps']); truth = _native_sets(detail,steps)
    predictions = detail.get('prediction_events', [])
    if raw['variant'] == 'demand':
        _need(not predictions, 'Demand control unexpectedly predicted')
        return [], {}
    by_key = {}
    for row in predictions:
        key = int(row.get('step',row.get('decode_step'))), int(row.get('layer',row.get('target_layer')))
        ids = row.get('ids',row.get('predicted_ids',[]))
        _need(key not in by_key and len(ids) in (0,6) and len(set(ids))==len(ids),
              'Prediction duplicates or invalidTop6/disabled marker')
        by_key[key] = row
    _need(set(by_key) == {(t,l) for t in range(steps) for l in TARGETS}, 'Missing predictive/disabled events')
    rows, scores = [], defaultdict(list)
    for scope in ('main','cold'):
        for layer in TARGETS:
            events = []
            for step in range(steps):
                if (step==0) != (scope=='cold'): continue
                row = by_key[step,layer]; ids = row.get('ids',row.get('predicted_ids',[]))
                hit = len(set(ids)&truth[step,layer]); active = bool(ids)
                events.append((hit/6, int(hit==6), active, row.get('fallback_reason') is not None))
            result = dict(request_id=raw['request_id'], panel=raw['panel'], variant=raw['variant'],
                target_layer=layer, scope=scope, events=len(events),
                recall_at6=_mean(v[0] for v in events), exact_set=_mean(v[1] for v in events),
                active_recall_at6=_mean(v[0] for v in events if v[2]),
                active_exact_set=_mean(v[1] for v in events if v[2]),
                prediction_coverage=_mean(int(v[2]) for v in events),
                active_fallback_rate=_mean(int(v[3]) for v in events if v[2]))
            rows.append(result)
            if scope=='main':
                for metric in ('recall_at6','exact_set','active_recall_at6','active_exact_set',
                               'prediction_coverage','active_fallback_rate'):
                    scores[metric].append(result[metric])
    return rows, {k:_mean(v) for k,v in scores.items()}


def flatten_trial(raw, detail):
    steps = int(raw['decode_steps']); _need(0<=steps<=64, 'Actual decode count outside protocol')
    result = {k:raw[k] for k in ('request_id','variant','panel','category')}
    result.update(decode_steps=steps, round=int(raw.get('round',0)),
        request_ms=_value(raw['request_ms']), decode_ms=_value(raw['decode_ms']),
        decode_ms_per_token=raw['decode_ms']/steps if steps else None,
        decode_tokens_per_second=steps*1000/raw['decode_ms'] if steps and raw['decode_ms']>0 else None)
    for key in ('prefill_ms','text_ready_ms','tail_drain_ms','post_timing_validation_ms',
                'gpu_allocated_bytes','gpu_reserved_bytes','gpu_peak_allocated_bytes','gpu_peak_reserved_bytes'):
        result[key] = _value(raw.get(key))
    transfers = detail['transfers']; decode = [r for r in transfers if r['phase']=='decode']
    demands = [r for r in detail['demand_events'] if r['phase']=='decode']
    result.update(decode_physical_demand_transfers=sum(r['kind']=='demand' for r in decode),
        decode_physical_prefetch_transfers=sum(r['kind']=='prefetch' for r in decode),
        decode_physical_transfers=len(decode), all_physical_transfers=len(transfers),
        decode_expert_accesses=len(demands),
        useful_prefetch_ready_accesses=sum(r['state_before_acquire']=='ready' and r.get('prefetch_origin') is not None for r in demands),
        prefetch_inflight_used_accesses=sum(r['state_before_acquire']=='inflight' and r.get('prefetch_origin') is not None for r in demands),
        inclusive_acquire_ms=sum(r['acquire_wall_ns'] for r in demands)/1e6,
        observed_CPU_sync_subpath_ms=sum(r.get('model_sync_wall_ns',0) for r in transfers if r.get('model_sync_phase')=='decode')/1e6,
        exact_GPU_dependency_wait_ms=None)
    events = [r for r in detail.get('prediction_events',[]) if r.get('ids',r.get('predicted_ids',[]))]
    latency = [(r['cpu_result_ready_ns']-r['enqueued_ns'])/1e3 for r in events
               if 'cpu_result_ready_ns' in r and 'enqueued_ns' in r]
    result.update(cpu_ready_latency_us=_mean(latency), cpu_ready_latency_p95_us=_quantile(latency,.95),
        cpu_ready_latency_p99_us=_quantile(latency,.99), active_predictions=len(events))
    deadlines = detail.get('gate_events',[])
    result['admission_deadline_missed_rate'] = _mean(int(bool(r['deadline_passed'])) for r in deadlines if 'deadline_passed' in r)
    for source,name in (('VmRSS_bytes','cpu_RSS_bytes'),('Pss_bytes','cpu_PSS_bytes'),('VmHWM_bytes','cpu_process_HWM_bytes')):
        result[name] = _value(raw.get('cpu_memory',{}).get(source))
    accuracy, metrics = _prediction_quality(raw,detail); result.update(metrics)
    return result, accuracy


def _aggregate(rows):
    metrics = tuple(dict.fromkeys(k for row in rows for k,v in row.items()
                    if k not in ('request_id','variant','panel','category','round')
                    and (v is None or isinstance(v,(float,int)))))
    result = []
    for panel in (*PANELS,'all'):
        for variant in VARIANTS:
            selected = [r for r in rows if r['variant']==variant and (panel=='all' or r['panel']==panel)]
            if not selected: continue
            aggregate = dict(panel=panel,variant=variant,unique_requests=len(selected),measured_rounds=1,
                weighting='requests equal within panel; panels equal for all',stability_measured=False)
            for metric in metrics:
                aggregate[metric] = _mean(_mean(r.get(metric) for r in selected if r['panel']==p)
                    for p in (PANELS if panel=='all' else (panel,)))
            result.append(aggregate)
    return result


def _comparisons(rows):
    results=[]
    for panel in (*PANELS,'all'):
        selected=[r for r in rows if panel=='all' or r['panel']==panel]
        for candidate,reference in (('original','demand'),('optimized','demand'),('selective','demand'),
                                     ('optimized','original'),('selective','optimized')):
            a={r['request_id']:r for r in selected if r['variant']==reference}
            b={r['request_id']:r for r in selected if r['variant']==candidate}
            groups={rid:r['panel'] for rid,r in a.items()}
            for metric in ('request_ms','decode_ms_per_token','decode_physical_transfers','inclusive_acquire_ms'):
                diff=paired_difference({rid:r.get(metric) for rid,r in a.items()},
                    {rid:r.get(metric) for rid,r in b.items()},groups)
                results.append(dict(panel=panel,candidate=candidate,reference=reference,metric=metric,**diff))
    return results


def _fmt(value, digits=3):
    return '未测' if value is None else f'{value:.{digits}f}'


def _markdown(summary, paired, selection, scope):
    text=['本轮为小规模探索性试验，使用同轮实测，不代替多轮正式性能验证。', '',
        '验证输入为8条WildChat（八类各一）及8条GSM8K。GSM8K来源独立于WildChat粗库，但这些旧请求此前研究过，'
        '不是全新确认集，也不代表所有外部任务。输入选择与顺序使用不同种子；每个请求以空FIFO开始，不恢复旧测试后段前缀。', '',
        '| 任务组 | 方法 | 请求ms | decode ms/Token | Token/s | 按需copy | 预取copy | 合计copy | 主集Recall | 有效预测输出覆盖率 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        text.append('| '+row['panel']+' | '+row['variant']+' | '+' | '.join(_fmt(row.get(k)) for k in
            ('request_ms','decode_ms_per_token','decode_tokens_per_second','decode_physical_demand_transfers',
             'decode_physical_prefetch_transfers','decode_physical_transfers','recall_at6','prediction_coverage'))+' |')
    text += ['', 'Recall和完整命中率以0..1表示；首decode单列。选择性预测未启用的层以空预测计入主集；'
        'active_recall另列，只描述实际启用事件，不能与全25层指标混为一谈。', '',
        '性能按请求等权，整体先分别平均两任务组再等权。仅一轮，bootstrap2000次按任务组分层重采样整请求，'
        '其区间仅描述这些题目的条件差异，不包含运行重复性。没有及时或可用结果的指标不填旧数字。', '',
        '预取统计中，useful_ready是获取专家时已经ready且带预取来源的访问，包含后来Token复用，'
        '并不证明本Token原生Gate之前完成。CPU同步仅是同步子路径；inclusive acquire包含锁和协调，'
        '复制流区间也可能含提交间隙。没有精确GPU依赖stall测量，不能相加推导全部搬运等待。', '',
        '四个主要方法：demand为按需LRU；original为原预测预取；optimized保留预测结果、复用身份掩码并采用低优先级预取准入；'
        'selective额外只在预先从旧LRU负载选出的层执行检索、状态合成和预测Gate，属于改变调用范围的新策略。'
        '未启用层仍执行真实查询投影供完整FIFO建键，仍保留每Token53个真实向量快照及D2H；'
        '不能将其开销视为按8/25等比例缩小。', '',
        f"原生生成Token、停止原因及专家路由一致性：{scope['native_equality_verified']}。正式试次{scope['formal_trials']}。",
        f"独立shadow/oracle诊断试次：{scope['diagnostic_trials']}，与主表分开。诊断不能当可部署预测成绩；"
        'oracle使用未来真值，仍保留快照、传输、查询键投影及真实历史提交，仅表示当前数据路径下理想ID参照，'
        '不是绝对零成本oracle上界。', '',
        '内存：GPU allocated/reserved、进程RSS/PSS/HWM与cgroup charge分别保存。已设限制不代表观测峰值已验证；'
        '缺少cgroup实际计账快照时标为未测，不将RSS与memory.max直接作等价比较。', '',
        '完整命中率、分层准确率、逐请求时延、配对差值、存储和配置源码SHA见本目录CSV/JSON。未据本轮结果调权重或筛选请求。']
    if scope['missing_diagnostic']:
        text += ['', '诊断尚未完成：'+scope['missing_diagnostic']+'；报告未标全范围完成。']
    return '\n'.join(text)+'\n'


def report(root=ROOT, *, require_diagnostics=True):
    root=Path(root).resolve(); inputs={}; selection_path=root/'inputs/selection.json'
    selection=_read(selection_path); _need(selection.get('passed') is True,'Input selection is not sealed')
    _bind(selection_path,inputs)
    chosen={r['id']:r for r in selection['records']}
    _need(len(chosen)==16 and all(sum(r['panel']==p for r in chosen.values())==8 for p in PANELS), 'Need two8-request panels')
    stage_trials,proof=_sealed_trials(root,'pilot',inputs)
    embedded=[v for v in stage_trials if v[0].get('diagnostic') is True]
    trials=[v for v in stage_trials if v[0].get('diagnostic') is not True]
    _need(len(trials)==64,'The main pilot requires16requests×4variants×one round')
    _need(not embedded or len(embedded)==4,'Embedded diagnostics are not the planned four requests')
    if embedded:
        _need(proof.get('primary_trials')==64 and proof.get('diagnostic_trials')==4,
              'Mixed stage must explicitly separate64 primary and4 diagnostic trials')
    seen=set(); rows=[]; accuracy=[]; native={}; native_paths={}; memories=[]
    for raw,detail,path in trials:
        variant=raw.get('variant',raw.get('arm')); rid=raw['request_id']; key=variant,rid
        _need(variant in VARIANTS and rid in chosen and key not in seen,'Unexpected or duplicate main trial')
        seen.add(key); record=chosen[rid]
        raw=dict(raw,variant=variant,panel=record['panel'],category=record['category'])
        _need(int(raw.get('round',0))==0,'Pilot unexpectedly contains multiple rounds')
        _need(raw['generated_token_ids']==record['expected_generation'] and raw['stop_reason']==record['expected_stop_reason'],
              'True greedy generation/stop changed')
        signature=raw['generated_token_ids'],raw['stop_reason'],raw['native_expert_sha256']
        if rid in native: _need(native[rid]==signature,'Native routing changed across methods')
        native[rid]=signature
        if variant=='demand':native_paths[rid]=Path(path).with_name('events.json.gz')
        flat,quality=flatten_trial(raw,detail); rows.append(flat); accuracy.extend(quality)
        memories.append(dict(path=path,variant=variant,request_id=rid,
            cpu_memory=raw.get('cpu_memory'),cgroup=raw.get('cgroup',raw.get('cgroup_memory')),
            gpu={k:v for k,v in raw.items() if k.startswith('gpu_') or k.startswith('sampled_')}))
    _need(seen=={(a,r) for a in VARIANTS for r in chosen},'Main trial panel is incomplete')
    diagnostic=[]; missing='No sealed diagnostic stage';extra=embedded
    if not extra:
        for name in ('diagnostic','diagnostics'):
            if (root/'gpu'/name/'complete.json').exists():
                extra,_=_sealed_trials(root,name,inputs);break
    if extra:
        _need(len(extra)==4,'Expected2requests×shadow/oracle diagnostic, independent of main')
        for raw,detail,path in extra:
            variant=raw.get('variant',raw.get('arm'))
            _need(variant in ('shadow','oracle') and raw['request_id'] in chosen,'Unexpected idealized diagnostic')
            rid=raw['request_id']; steps=int(raw['decode_steps']); generated=native[rid][0]
            _need(0<=steps<=len(generated)-1 and raw['generated_token_ids']==generated[:steps+1],
                  'Diagnostic changed the corresponding native generation prefix')
            with gzip.open(native_paths[rid],'rt',encoding='utf-8') as f:full_detail=json.load(f)
            full_truth=_native_sets(full_detail,len(generated)-1); actual_truth=_native_sets(detail,steps)
            _need(actual_truth=={k:v for k,v in full_truth.items() if k[0]<steps},
                  'Diagnostic changed native expert routing')
            if steps==len(generated)-1:
                _need(raw['stop_reason']==native[rid][1] and raw['native_expert_sha256']==native[rid][2],
                      'Full diagnostic changed native stop or route digest')
            copies=[r for r in detail['transfers'] if r['phase']=='decode']
            diagnostic.append(dict(request_id=rid,variant=variant,panel=chosen[rid]['panel'],
                diagnostic_only=True,source=path,decode_steps=steps,request_ms=_value(raw['request_ms']),
                decode_ms_per_token=raw['decode_ms']/steps if steps else None,
                decode_physical_transfers=len(copies),decode_physical_demand_transfers=sum(r['kind']=='demand' for r in copies),
                decode_physical_prefetch_transfers=sum(r['kind']=='prefetch' for r in copies),
                native_prefix_equality_verified=True))
        _need(sum(r['variant']=='shadow' for r in diagnostic)==2 and sum(r['variant']=='oracle' for r in diagnostic)==2,
              'Diagnostic variants missing')
        missing=None
    for path in (root/'run_config.json',root/'config.json',root/'equivalence/complete.json',root/'gpu/pilot/setup.json'):
        if path.exists(): _bind(path,inputs)
    summaries=_aggregate(rows); paired=_comparisons(rows)
    scope=dict(formal_trials=64,unique_requests=16,measured_rounds=1,native_equality_verified=True,
        diagnostic_trials=len(diagnostic),missing_diagnostic=missing,
        source_panel_limitations=selection.get('limitations',[]),fine_history_policy=selection.get('fine_history_policy'),
        phase_metadata=proof,raw_memory_records=memories,exact_GPU_dependency_stall_measured=False,
        selective_keeps_disabled_query_projection_and_full_true_history=True,
        predicted_variants_real_snapshot_vectors_per_token=53,
        oracle_keeps_input_transport_query_projection_and_history_commit=True,
        resource_warning='Process RSS/PSS and cgroup charged usage have distinct accounting; missing actual snapshots remain unmeasured.')
    out=root/'report'; out.mkdir(parents=True,exist_ok=True)
    _write(out/'performance_by_request.csv',rows);_write(out/'performance_summary.csv',summaries)
    _write(out/'paired.csv',paired);_write(out/'accuracy_by_request_layer.csv',accuracy)
    _write(out/'accuracy_summary.csv',[{k:v for k,v in row.items() if k in ('panel','variant','unique_requests','measured_rounds')
        or any(s in k for s in ('recall','exact_set','coverage','fallback'))} for row in summaries])
    _write(out/'diagnostic_by_request.csv',diagnostic)
    _write(out/'diagnostic_summary.csv',[dict(variant=variant,diagnostic_only=True,measured_rounds=1,
        requests=sum(r['variant']==variant for r in diagnostic),
        **{metric:_mean(_mean(r[metric] for r in diagnostic if r['variant']==variant and r['panel']==panel)
            for panel in PANELS) for metric in ('request_ms','decode_ms_per_token','decode_physical_transfers',
                'decode_physical_demand_transfers','decode_physical_prefetch_transfers')})
        for variant in ('shadow','oracle') if any(r['variant']==variant for r in diagnostic)])
    (out/'setup_and_scope.json').write_text(json.dumps(scope,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    (out/'summary.md').write_text(_markdown(summaries,paired,selection,scope),encoding='utf-8')
    result=dict(passed=True,full_scope_complete=not require_diagnostics or missing is None,
        formal_trials=64,diagnostic_trials=len(diagnostic),native_equality_verified=True,
        module_source_sha256=_sha(Path(__file__)),inputs=inputs,
        outputs={p.name:_sha(p) for p in out.iterdir() if p.name!='complete.json'})
    (out/'complete.json').write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    return result
