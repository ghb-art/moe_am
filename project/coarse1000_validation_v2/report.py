"""Verified Chinese report for the mixed-bank validation.

No scientific file is read at import.  Publication requires the two real
owners, their release recovery, and all upstream and output hashes.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from moe_am import coarse_1000_layer1 as study
from moe_am.common import atomic_json, check_lease, read_json, sha_file
from . import identity, launcher

ARMS = ('baseline_coarse_only', 'candidate_coarse_only', 'baseline_fifo64', 'candidate_fifo64')
SPANS = ('layer1', 'layers2_26', 'layers1_26')
METRICS = ('recall_at_6', 'exact_match', 'fallback_rate')
CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary', 'translation', 'planning', 'chat')


def require(value, text):
    if not value:
        raise ValueError(text)


def _number(value, name, probability=False):
    require(value not in ('', None), 'Missing measurement: '+name)
    number = float(value)
    require(math.isfinite(number) and (not probability or 0 <= number <= 1),
            'Invalid measurement: '+name)
    return number


def _rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _index(rows, fields):
    out = {}
    for row in rows:
        key = tuple(row.get(field) for field in fields)
        require(None not in key and key not in out, 'Missing or duplicate result row')
        out[key] = row
    return out


def render(selection, coverage, cpu, smoke_cpu, gpu_smoke, oracle, summaries, paired, storage):
    """Format verified values; no missing result is replaced by zero."""
    from moe_am.coarse1000_layer1_report import _population_lines
    n = selection.get('selected_count'); counts = selection.get('selected_by_category')
    require(selection.get('passed') is True and type(n) is int and 1 <= n <= 1000
            and isinstance(counts, dict) and set(counts)==set(CATEGORIES)
            and all(type(counts[c]) is int and counts[c] >= 25 for c in CATEGORIES)
            and sum(counts.values())==n, 'Selection size or quota differs')
    require(coverage.get('reference') == .15 and set(coverage.get('by_category', {})) == set(CATEGORIES)
            and [r.get('layer') for r in coverage.get('by_layer', [])] == list(range(1,27)),
            'Coverage axis or reference differs')
    require(cpu.get('passed') is True and cpu.get('request_count') == 80
            and cpu.get('cuda_initialized') is False and cpu.get('model_forward') is False,
            'CPU validation evidence differs')
    banks=cpu.get('banks', {})
    require(banks.get('baseline', {}).get('records')==1000 and
            banks.get('candidate', {}).get('records')==n, 'Evaluated bank sizes differ')
    summary=_index(summaries,('arm','scope','layer_span','category'))
    pairs=_index(paired,('mode','scope','layer_span','metric'))
    labels={'main':'主集','first_decode':'首 decode','layer1':'第 1 层',
            'layers2_26':'第 2–26 层','layers1_26':'第 1–26 层'}
    lines=['# 第 1–26 层热点与覆盖粗库', '',
           f'新库 {n} 条；旧库按原顺序取前 1000 条。第 1 层以当前 Token embedding 和 a0 查询，同一历史行返回 m0、a1。',
           '800 条 WildChat 建库请求；80 条验证请求曾在此前实验中使用，属于开发对照，不是全新独立确认。',
           '主集排除首 decode；先请求内层均值，再类别内请求等权，最后八类等权。', '',
           '| 范围 | 目标层 | 旧粗库 | 新粗库 | 旧粗库＋FIFO64 | 新粗库＋FIFO64 |',
           '|---|---|---:|---:|---:|---:|']
    for scope in ('main','first_decode'):
        for span in SPANS:
            cells=[]
            for arm in ARMS:
                row=summary.get((arm,scope,span,'all'))
                require(row is not None and int(row['requests'])>0,'Missing aggregate')
                cells.append(' / '.join(f'{100*_number(row[m],m,True):.3f}%' for m in METRICS))
            lines.append('| '+' | '.join((labels[scope],labels[span],*cells))+' |')
    lines += ['', '每格依次为 Recall@6、完整 Top-6 命中率、回退率。', '',
              '## 新库减旧库的配对差值', '',
              '整请求按类别分层 bootstrap 2000 次，seed 17；区间仅描述本轮数据条件。', '',
              '| 范围 | 层 | 方法 | 指标 | 差值及 95% 区间（百分点） | 配对请求 |',
              '|---|---|---|---|---:|---:|']
    for scope in ('main','first_decode'):
        for span in SPANS:
            for mode in ('coarse_only','fifo64'):
                for metric in METRICS:
                    row=pairs.get((mode,scope,span,metric))
                    require(row is not None and int(row.get('draws',0))==2000 and
                            int(row.get('seed',-1))==17 and int(row['paired_requests'])>0,
                            'Missing paired result')
                    base=_number(row['baseline'],'baseline',True); new=_number(row['candidate'],'candidate',True)
                    delta=_number(row['difference'],'difference');lo=_number(row['ci95_low'],'lo');hi=_number(row['ci95_high'],'hi')
                    require(abs(delta-(new-base))<1e-10 and lo<=hi,'Invalid paired effect')
                    lines.append(f'| {labels[scope]} | {labels[span]} | {mode} | {metric} | '
                                 f'{delta*100:+.3f} [{lo*100:+.3f}, {hi*100:+.3f}] | {row["paired_requests"]} |')
    whole=coverage.get('overall',{})
    require(all(type(whole.get(k)) is int for k in ('total','missing','at_or_above_reference')),
            'Missing coverage counts')
    def pct(x): return '未测' if x is None else f'{100*_number(x,"fraction",True):.3f}%'
    def cos(x): return '未测' if x is None else f'{_number(x,"cosine"):.4f}'
    lines += ['', '## 覆盖相似度', '',
              '0.15 是相似度参照，不是预测准确率门槛，也不是入库条件。'
              '整轨迹指标为同类、非同源代表的 26 层双路相似度平均；逐层指标可选不同代表。',
              f'有效候选 {whole["total"]}，无合法代表 {whole["missing"]}，'
              f'达到参照 {whole["at_or_above_reference"]}，请求加权比例 '
              f'{pct(whole.get("weighted_fraction_at_or_above"))}。', '',
              '| 类别 | 代表数 | 候选 | 达到0.15 | 加权比例 | P05 | 中位数 | P95 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for category in CATEGORIES:
        row=coverage['by_category'][category]
        lines.append(f'| {category} | {counts[category]} | {row["total"]} | {row["at_or_above_reference"]} | '
                     f'{pct(row.get("weighted_fraction_at_or_above"))} | {cos(row.get("p05"))} | '
                     f'{cos(row.get("median"))} | {cos(row.get("p95"))} |')
    lines += ['', '| 物理层 | 可覆盖候选 | 无合法代表 | 加权≥0.15 | P05 | 中位数 | P95 |',
              '|---:|---:|---:|---:|---:|---:|---:|']
    for row in coverage['by_layer']:
        lines.append(f'| {row["layer"]} | {row["valid"]} | {row["missing"]} | '
                     f'{pct(row.get("weighted_fraction_at_or_above"))} | {cos(row.get("p05"))} | '
                     f'{cos(row.get("median"))} | {cos(row.get("p95"))} |')
    lines += ['', '每条代表的覆盖次数、不同请求数和逐层覆盖记录保存在 '
              '`selection_v2/coverage.json.gz`；低于 0.15 的候选也保存在该文件中。']
    lines += _population_lines(selection)
    if (smoke_cpu.get('smoke_prediction_oracle_verified') is True and isinstance(oracle,dict)
            and oracle.get('passed') is True and oracle.get('scope_complete') is True
            and type(oracle.get('checked_events')) is int and oracle['checked_events']>0
            and oracle.get('failed_events')==0):
        oracle_text=(f'CPU 逐事件独立参考核验通过，覆盖 {oracle["checked_events"]} 个事件：'
                     '两请求、decode 0 和 1、目标第 1、12、26 层及四组方法；不代表全量逐事件核验。')
    else:
        oracle_text='CPU 预测逐事件独立参考未验证或证据缺失，不能视为已通过。'
    a0_text=('两请求双进程 smoke 已核对真实 a0。' if gpu_smoke.get('smoke_a0_bitwise_verified') is True
             else '两请求双进程 smoke 的真实 a0 核验未测。')
    lines += ['', '## 验证范围与资源', '', a0_text+' '+oracle_text,
              '原生真实路由作为标签；本报告不包含真实 decode 吞吐或预取加速。']
    for name,label in (('baseline','旧库'),('candidate','新库')):
        bank=banks[name]
        require(type(bank.get('numeric_payload_bytes')) is int and type(bank.get('padding_bytes')) is int,
                'Missing bank storage')
        lines.append(f'- {label}：{bank["records"]} 条；数值载荷 {bank["numeric_payload_bytes"]:,} 字节，'
                     f'物理轴填充 {bank["padding_bytes"]:,} 字节；不含 RSS 和临时工作区。')
    require(all(type(storage.get(k)) is int and storage[k]>=0 for k in ('new_bytes','global_bytes','free_bytes')),
            'Missing measured storage')
    lines += ['',f'报告前本轮 {storage["new_bytes"]:,} 字节，全部结果 {storage["global_bytes"]:,} 字节，'
              f'磁盘可用 {storage["free_bytes"]:,} 字节。',
              'DeepSeek-V2-Lite revision `604d5664dddd88a0433dbae533b7fe9472482de0`。', '']
    return '\n'.join(lines)


def _verified_peers(config, *, guard):
    """Recheck both released owners and every bound result before any CSV read."""
    from .ipc_adapter import _file, source_token_hash
    from .producer import ordered_rows
    from .supervisor import check_peers
    root=study.ROOT.resolve(strict=True);phase=root/'validation_v2'/config['mode']
    launcher._verify_recovered(config, phase)
    owner=read_json(phase/'owner_complete.json');cpu_path=phase/'cpu_complete.json';gpu_path=phase/'gpu_complete.json'
    for role,path in (('cpu',cpu_path),('gpu',gpu_path)):
        require(not path.is_symlink() and path.is_file() and owner.get('peer_sha256',{}).get(role)==sha_file(path),
                'Peer proof differs: '+role)
    cpu,gpu=read_json(cpu_path),read_json(gpu_path)
    source=read_json(study.preflight.VALIDATION)
    rows=ordered_rows(source,mode=config['mode'],smoke_ids=config['smoke_ids'])
    ids=[r['id'] for r in rows];check_peers(cpu,gpu,identity=config['identity'],mode=config['mode'],ids=ids)
    require(owner.get('schema')=='coarse1000-validation-owner-v2' and owner.get('passed') is True
            and owner.get('identity')==config['identity'] and owner.get('mode')==config['mode']
            and owner.get('ordered_ids')==ids and owner.get('gpu_release_verified') is True,
            'Owner completion differs')
    require(cpu.get('validation_manifest_sha256')==gpu.get('validation_manifest_sha256')==config['validation_manifest_sha256']
            and isinstance(cpu.get('nonce_sha256'),str) and cpu['nonce_sha256']==gpu.get('nonce_sha256'),
            'Peer source or nonce differs')
    outputs=cpu.get('outputs');completed=gpu.get('completed')
    require(isinstance(outputs,dict) and isinstance(completed,list) and len(completed)==len(rows),
            'Incomplete peer artifacts')
    prefix=phase.relative_to(root).as_posix()+'/'
    names=[prefix+'requests/'+hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz' for row in rows]
    fixed=({prefix+n for n in ('by_request_layer.csv.gz','by_request.csv.gz','summary.csv','paired.csv')}
           if config['mode']=='full' else {prefix+'scalar_oracle.json'})
    require(len(set(names))==len(names) and set(outputs)==set(names)|fixed,'Output inventory differs')
    for name in sorted(fixed): _file(root,name,outputs[name],guard)
    oracle=None
    if config['mode']=='smoke':
        oracle=read_json(root/(prefix+'scalar_oracle.json'))
        expected={(arm,row['id'],step,target) for arm in ARMS for row in rows
                  for step in (0,1) if step<row['n_decode'] for target in (1,12,26)}
        events=oracle.get('events') if isinstance(oracle,dict) else None
        require(isinstance(events,list) and all(isinstance(e,dict) for e in events),'Oracle events absent')
        actual={(e.get('arm'),e.get('request_id'),e.get('decode_step'),e.get('target_layer')) for e in events}
        require(cpu.get('smoke_prediction_oracle_verified') is True
                and oracle.get('schema')=='coarse1000-validation-scalar-oracle-v1'
                and oracle.get('passed') is True and oracle.get('scope_complete') is True
                and oracle.get('failed_events')==0 and oracle.get('checked_events')==len(expected)
                and oracle.get('expected_events')==len(expected) and len(events)==len(actual) and actual==expected
                and all(e.get('passed') is True and isinstance(e.get('checks'),dict) and
                        all(e['checks'].get(k) is True for k in ('candidate','source','fallback','state_bits','top6_set'))
                        for e in events), 'Smoke predictor oracle differs')
    for index,(row,record,name) in enumerate(zip(rows,completed,names,strict=True)):
        guard()
        require(record.get('request_id')==row['id'] and record.get('source_trace_sha256')==row['trace_sha256']
                and record.get('n_decode')==row['n_decode'] and record.get('cpu_request_receipt_sha256')==outputs[name]
                and record.get('input_token_sha256')==source_token_hash(row,guard)
                and isinstance(record.get('transient_a0_sha256'),str)
                and re.fullmatch('[0-9a-f]{64}',record['transient_a0_sha256']), 'GPU request differs')
        path=_file(root,name,outputs[name],guard)
        with gzip.open(path,'rb') as source_file: raw=source_file.read((2<<20)+1)
        require(len(raw)<=2<<20,'Request proof too large')
        doc=json.loads(raw);summary=doc.get('summary',{})
        require(doc.get('schema')=='coarse1000-validation-request-v1' and doc.get('identity')==config['identity']
                and doc.get('stream_index')==index and summary.get('request_id')==row['id']
                and summary.get('category')==row['category'] and summary.get('source_trace_sha256')==row['trace_sha256']
                and summary.get('transient_a0_sha256')==record['transient_a0_sha256'], 'CPU request differs')
    return cpu,gpu,phase,oracle


def verified_inputs(config, *, guard):
    """Return verified source objects; do not read result CSVs before this returns."""
    from coarse1000_select_v2 import runner as select
    guard();launcher.verify_snapshot(config,launcher.BASE/('config_'+config['identity']+'.json'))
    launcher.verify_contract(config)
    require(config['mode']=='full','Full validation required')
    smoke_config=identity.current_config('smoke')
    smoke_cpu,smoke_gpu,_,oracle=_verified_peers(smoke_config,guard=guard)
    require(smoke_gpu.get('smoke_a0_bitwise_verified') is True, 'Two-request a0 smoke not verified')
    cpu,gpu,phase,_=_verified_peers(config,guard=guard)
    selected_config=select.read_config();receipt=select.verify_selection_receipt(selected_config)
    selection=Path(receipt['selection_path']);coverage=select.RESULT/'coverage.json.gz'
    require(not selection.is_symlink() and selection.is_file() and sha_file(selection)==receipt['selection_sha256']
            and not coverage.is_symlink() and coverage.is_file() and sha_file(coverage)==receipt['coverage_sha256'],
            'Selection or coverage differs')
    with gzip.open(coverage,'rt',encoding='utf-8') as source_file: cov=json.load(source_file)
    guard();return read_json(selection),cov,cpu,smoke_cpu,smoke_gpu,oracle,phase


def worker(job, config, config_path):
    from .worker import verify_runtime
    from .seal import publish
    identity.validate_job(job,config);launcher.verify_snapshot(config,config_path);verify_runtime('cpu')
    guard=lambda:check_lease(job['lease_path'])
    selection,coverage,cpu,smoke_cpu,smoke_gpu,oracle,phase=verified_inputs(config,guard=guard)
    # Both files were hashed as CPU output artifacts by verified_inputs.
    summaries=_rows(phase/'summary.csv');paired=_rows(phase/'paired.csv')
    text=render(selection,coverage,cpu,smoke_cpu,smoke_gpu,oracle,summaries,paired,study.budget())
    text+='\n## 来源身份与复现\n\n'
    for key in ('legacy_identity','continuation_identity','continuation_receipt_sha256',
                'selection_identity','selection_receipt_sha256','values_identity',
                'values_receipt_sha256','validation_manifest_sha256'):
        require(isinstance(config.get(key),str) and re.fullmatch('[0-9a-f]{64}',config[key]),
                'Missing source identity: '+key)
        text+=f'- {key}: `{config[key]}`\n'
    text+='\n生成命令：`python3 -m coarse1000_validation_v2.report report`。\n'
    path=study.ROOT/'report'/'RESULTS.zh.md'
    proof={'schema':'coarse1000-validation-report-v2','identity':config['identity'],
           'passed':True,'report_sha256':hashlib.sha256(text.encode()).hexdigest(),
           'full_owner_sha256':sha_file(phase/'owner_complete.json'),
           'full_recovery_sha256':sha_file(phase/'recovery_complete.json')}
    # Write exactly the generated UTF-8 document; publish uses JSON and cannot be used here.
    import os,tempfile
    guard();study.budget(len(text.encode())+65536);path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists() and not path.is_symlink(),'Existing report requires recovery')
    fd,tmp=tempfile.mkstemp(prefix='.report-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as out:out.write(text.encode());out.flush();os.fsync(out.fileno())
        guard();os.link(tmp,path,follow_symlinks=False)
    finally:os.unlink(tmp)
    require(sha_file(path)==proof['report_sha256'],'Report readback differs')
    publish(path.parent/'worker_complete.json',proof,budget=study.budget,guard=guard)
    return proof


def run_report():
    """Run only the bounded CPU report owner; never launch a model."""
    from moe_am.history_prediction import configure
    from moe_am.cpu_incremental_cpu_guard import cpu_monitor_type
    from moe_am.c4_guarded_docker_v1 import run_cpu_container
    from moe_am.speculating_experts import usable
    import uuid
    with study.controller_lock():
        config,path=launcher.prepare('full');launcher.verify_contract(config)
        launcher._verify_recovered(config,study.ROOT/'validation_v2/full')
        launcher._verify_recovered(identity.current_config('smoke'),study.ROOT/'validation_v2/smoke')
        report=study.ROOT/'report/RESULTS.zh.md';receipt=study.ROOT/'report/owner_receipt.json'
        require(not report.exists() and not report.is_symlink() and
                not receipt.exists() and not receipt.is_symlink(), 'Existing report requires recovery')
        with study.guarded() as guard:
            cls=cpu_monitor_type(study.monitor_type(guard.GammaBudgetMonitor))
            with cls(output=study.ROOT,execution=study.EX,poll=1) as monitor:
                configure(monitor,study.ROOT,study.MODEL)
                job=launcher.make_job(config,monitor.path,phase=study.ROOT/'validation_v2/full')
                job_path=study.EX/'jobs'/('validation_report_'+uuid.uuid4().hex+'.json')
                study.budget(65536);atomic_json(job_path,job)
                argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                      'CUDA_VISIBLE_DEVICES=','python3','-m','coarse1000_validation_v2.report',
                      'worker','--job',str(job_path),'--config',str(path)]
                attempt=run_cpu_container(monitor,argv,label='coarse1000-validation-report')
        require(usable(attempt,False) and read_json(attempt/'complete.json').get('passed') is True,
                'Report owner failed or release unknown')
        launcher.verify_snapshot(config,path)
        proof=report.parent/'worker_complete.json';doc=read_json(proof)
        require(doc.get('passed') is True and doc.get('identity')==config['identity'] and
                doc.get('report_sha256')==sha_file(report),'Report proof differs')
        out={'schema':'coarse1000-validation-report-owner-v2','passed':True,'identity':config['identity'],
             'report_sha256':sha_file(report),'proof_sha256':sha_file(proof),'attempt':str(attempt),
             'terminal_sha256':sha_file(attempt/'terminal.json'),'release_sha256':sha_file(attempt/'release.json'),
             'complete_sha256':sha_file(attempt/'complete.json'),'job_sha256':sha_file(job_path),'job_path':str(job_path)}
        study.budget(65536);atomic_json(receipt,out)
        require(read_json(receipt)==out and sha_file(report)==out['report_sha256'],'Owner readback differs')
        return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('report','worker'))
    parser.add_argument('--job');parser.add_argument('--config')
    args=parser.parse_args()
    if args.command=='worker':
        require(bool(args.job) and bool(args.config),'Worker job/config required')
        config=read_json(args.config);job=read_json(args.job)
        worker(job,config,args.config)
    else:
        require(args.job is None and args.config is None,'Unexpected host arguments')
        print(json.dumps(run_report(),ensure_ascii=False,sort_keys=True),flush=True)


if __name__=='__main__':main()

