"""Read actual current-path omission trials; never qualify the speedup goal."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import statistics
import struct

from .common import atomic_json, sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate
from .prefetch_fair_report import service_values
from .prefetch_first_complete_report import quality
from .prefetch_fused_grid_report import _row, _setup
from .prefetch_lossless_log import decode
from .prefetch_path_isolation_runtime import METHODS, MATH, physical_sequence

require=old.require
NAMES=tuple(row[0] for row in METHODS)
PAIRS=(('hooks','demand'),('copy','hooks'),('math','copy'),('prefetch','math'),('prefetch','demand'))
METRICS=('request_ms','decode_ms_per_token','service_wall_ms','text_ready_ms','tail_ms')


def load_raw(path, wanted, inputs):
    path=Path(path)
    require(sha_file(path)==wanted,'Raw request SHA changed')
    return decode(old._zipped(path,inputs))


def check_native(raw, truth):
    steps=raw['decode_steps']
    require(raw['generated_token_ids']==truth['generated'][:steps+1]
        and raw['stop_reason']==(truth['stop'] if steps==64 else 'max_new_tokens'),
        'Actual native generation/stopping changed')
    ids=raw['native_expert_ids']
    require(len(ids)==steps and all(len(t)==26 and all(len(v)==len(set(v))==6
        and all(type(e) is int and 0<=e<64 for e in v) for v in t) for t in ids),
        'Actual native26-layer expert geometry differs')
    data=struct.pack('<'+'q'*(steps*156),*(e for t in ids for v in t for e in v))
    require(data==truth['ids_bytes'][:steps*156*8]
        and hashlib.sha256(data).hexdigest()==raw['native_expert_sha256'],
        'Actual native I64 bytes/SHA differ from saved real labels')


def prediction_signature(raw):
    require(raw['method'] in MATH,'Omitted prediction cannot have a forecast signature')
    rows=raw['prediction_events']
    coordinates=[(v['step'],v['layer']) for v in rows]
    require(len(coordinates)==len(set(coordinates))==25*raw['decode_steps'],
        'Missing or duplicate genuine forecast')
    values=[{k:v[k] for k in ('step','layer','candidate','fallback_reason','ids')}
        for v in sorted(rows,key=lambda v:(v['step'],v['layer']))]
    return hashlib.sha256(json.dumps(values,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def check_sequences(raw, sequences, prefill):
    """Compare actual physical ordering, not just the total number of copies."""
    initial=[(v['layer'],v['expert']) for v in raw['transfers'] if v['phase']=='prefill']
    rid=raw['id']
    require(rid not in prefill or prefill[rid]==initial,'Identical-input cold prefill copy order changed')
    prefill[rid]=initial
    if raw['method']!='prefetch':
        require(all(v['kind']=='demand' for v in raw['transfers']),
            'No-prefetch diagnostic submitted a speculative copy')
        key=rid,raw['decode_steps'];value=physical_sequence(raw)
        require(key not in sequences or sequences[key]==value,
            'Four no-prefetch arms changed actual demand copy order')
        sequences[key]=value


def paired_differences(requests, ids):
    """Describe each of the two requests; do not turn two cases into a claim."""
    index={(r['id'],r['method']):r for r in requests}
    require(len(index)==len(requests) and set(index)=={(rid,name) for rid in ids for name in NAMES},
        'All two-request/five-arm means are required')
    output=[]
    for rid in ids:
        for candidate,reference in PAIRS:
            for metric in METRICS:
                value,base=index[rid,candidate][metric],index[rid,reference][metric]
                require(value is not None and base is not None and value>0 and base>0,
                    'Missing actual paired timing boundary')
                output.append(dict(id=rid,candidate=candidate,reference=reference,metric=metric,
                    difference=value-base,relative_difference=value/base-1,
                    repeats_per_request=3,diagnostic_only=True,stable_speedup_qualification=False))
    return output


def report():
    from . import prefetch_path_isolation_bench as bench
    from .prefetch_path_isolation_runtime import request_plan, validate_saved
    root=bench.ROOT;inputs={}
    cfg=old._configuration(root,inputs)
    require(bench.config()==cfg,'Actual frozen diagnostic source changed')
    fresh=old._read(cfg['pilot_manifest'],inputs)
    require(tuple(fresh['request_ids'])==bench.REQUEST_IDS
        and sha_file(cfg['pilot_manifest'])==cfg['pilot_manifest_sha256'],
        'Prespecified diagnostic requests changed')
    stage=bench.sealed_phase('diagnose',cfg)['result']
    plan=bench.plan_for();items=fresh['requests'];ids=fresh['request_ids']
    schedule=request_plan(plan,items)
    require(stage['passed'] and stage['requests']==45 and stage['formal_requests']==30
        and stage['request_ids']==ids and stage['methods']==plan['methods'] and stage['rounds']==3
        and stage['slots']==310 and stage['resident_depth']==1 and len(stage['outputs'])==45,
        'Actual45-request diagnostic plan/layout differs')
    truth={item['id']:old._truth(item,inputs) for item in items}
    references={rid:bench.prediction_reference(1,rid) for rid in ids}
    resources=_setup(root,'diagnose',1,inputs)
    rows=[];qualities=[];kinds=Counter();seen=set();sequences={};prefill={};signatures={};variants={}
    refs=0;protocol=[]
    for output,row in zip(stage['outputs'],schedule):
        rid,name,kind,repeat=row['item']['id'],row['method']['name'],row['kind'],row['repeat']
        require((output['id'],output['method'],output['kind'])==(rid,name,kind),
            'Actual method/request order differs from frozen rotation')
        key=kind,rid,name,repeat
        require(key not in seen,'Duplicate raw request');seen.add(key)
        raw=load_raw(output['path'],output['sha256'],inputs)
        validate_saved(raw,row,cfg['identity'],1,references[rid] if name in MATH else {},310)
        check_native(raw,truth[rid]);check_sequences(raw,sequences,prefill)
        gc=raw['cpu_memory_after_request']['gc_policy']
        require(gc['name']=='original_auto_all' and gc['automatic_gc_enabled'] is True
            and not gc['forced_collection_per_request'] and gc['natural_gc_cost_included_in_wall']
            and gc['natural_gc_time_ms'] is None,'Original automatic GC scope changed')
        if name in MATH:
            refs+=25*raw['decode_steps'];sig=prediction_signature(raw);marker=rid,raw['decode_steps']
            require(marker not in signatures or signatures[marker]==sig,
                'Actual candidates/fallbacks/ranked6 differ between shadow and prefetch')
            signatures[marker]=sig;variants.setdefault(marker,set()).add(name)
        protocol.append(dict(id=rid,method=name,kind=kind,round=repeat,steps=raw['decode_steps'],
            path_isolation=raw['path_isolation'],capture=raw.get('candidate_optimization',{}).get('capture')
                if raw.get('candidate_optimization') else None))
        kinds[kind]+=1
        if kind=='timing':
            values=_row(raw,row['method']);values.update(service_values(raw,managed=False))
            rows.append(values)
            if name in MATH:qualities.extend(quality(raw))
    require(kinds==Counter(smoke=10,warmup=5,timing=30) and refs==20400
        and all(names==set(MATH) for names in variants.values()),
        'All actual requests/20400 genuine forecast references are required')
    request_means,summary=aggregate(rows,list(NAMES),ids,3)
    differences=paired_differences(request_means,ids)
    maintenance=[]
    for path in sorted((root/'diagnose/maintenance').glob('*.json')):
        value=old._read(path,inputs);gc=value['gc']
        require(value['passed'] and value['identity']==cfg['identity'] and value['diagnostic_only']
            and value['gc_policy']=='original_auto_all' and gc['gc_state_restored']
            and gc['managed_by_method']=={name:False for name in NAMES}
            and gc['original_gc_enabled'] and gc['tail_maintenance'] is None
            and gc['request_maintenance_wall_ms_sum']==0,
            'Actual worker/maintenance boundary or default-GC restoration changed')
        maintenance.append(value)
    require(maintenance,'Actual setup/continuous wall receipt missing')
    for filename,data in (('trials.csv',rows),('by_request.csv',request_means),('summary.csv',summary),
                          ('paired_by_request.csv',differences),('quality.csv',qualities)):
        old._write(root/'report'/filename,data)
    text=['DeepSeek 当前13GB路径的分级诊断','',
        '仅固定464与203两题、每组3轮。此诊断不构成稳定加速确认，也不改变全十题/两fresh-worker的原目标标准。',
        '所有组保留同一310槽、首层常驻、完整历史、原生数学与默认自动GC；hooks/copy有意省略预测，相关指标为NA。',
        'hooks保留发布/原FIFO，无P读取或CPU向量读，不增加producer等待；仅限原生M分配且仅M消费的输出。',
        'copy增加原53增量D2H与完成等待；该等待含producer依赖，不是纯DMA。',
        'math实际执行完整CPU预测和CPU ID消费，省略Arbiter.submit及专家预取；prefetch采用原提前一层Top4。','',
        '方法 | 请求ms | decode ms/Token | 服务ms | CPU-ready ms | decode按需/预取复制',
        '--- | ---: | ---: | ---: | ---: | ---:']
    for v in summary:
        ready='NA' if v['cpu_ready_ms_mean'] is None else f"{v['cpu_ready_ms_mean']:.4f}"
        text.append(f"{v['method']} | {v['request_ms']:.3f} | {v['decode_ms_per_token']:.6f} | {v['service_wall_ms']:.3f} | {ready} | {v['demand']:.1f}/{v['prefetch']:.1f}")
    text+=['','逐请求三轮均值与差值见by_request.csv及paired_by_request.csv。',
        '发布、等待、数学和调度会互相重叠并改变GPU推进，不能把这些差值解释为可独立相加的物理成本。',
        '四个无预取组的完整prefill/decode物理按需复制顺序逐项一致；两预测组的候选、回退、排序Top6一致。',
        '真值分支/残差探针仅用于smoke与预热，不进入正式计时。GPU/CPU采样不是瞬时峰值隔离；不归因于尚未测量的GIL所有权。']
    (root/'report/RESULTS.txt').write_text('\n'.join(text)+'\n')
    result=dict(passed=True,identity=cfg['identity'],diagnostic_only=True,objective_complete=False,
        requests=45,formal_requests=30,actual_reference_checks=refs,request_ids=ids,
        native_generation_routes_exact=True,four_nonprefetch_physical_sequences_exact=True,
        actual_prediction_trace_equality=True,summary=summary,requests_means=request_means,
        paired_by_request=differences,protocol=protocol,resources=resources,maintenance=maintenance,
        inputs=inputs,report_sha256=sha_file(root/'report/RESULTS.txt'))
    atomic_json(root/'report/summary.json',result)
    return dict(passed=True,diagnostic_only=True,summary_sha256=sha_file(root/'report/summary.json'),
        report_sha256=result['report_sha256'],actual_reference_checks=refs,formal_requests=30)
