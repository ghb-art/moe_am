"""CPU-only cause completion over sealed all-prefetch readiness observations.

Does not run a model or change prediction/cache/transport policy. Native
selection is deliberately absent from classify(); never-started intentions
have a separate denominator from physically submitted copies.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import json
import shutil
import statistics
import unittest

from .common import atomic_json,read_json,sha_file,check_lease,now,BusinessBusy
from .prefetch_readiness import ROOT,EX,MODEL,freeze,budget,guarded

OUT=ROOT/'causes'
CATEGORIES=('ready','transfer_incomplete','residency_lost','unknown')


def classify(row,transfer):
    """Never equate completed-but-unavailable with proven eviction."""
    complete=row.get('copy_complete');reason=row.get('reason')
    if row.get('ready')is True:
        if complete is not True or reason!='ready':raise ValueError('Invalid ready evidence')
        return 'ready'
    if row.get('ready')is not False:return 'unknown'
    if complete is False:return 'transfer_incomplete'
    if complete is True:
        return 'residency_lost' if row.get('residency_lost_proven')is True else 'unknown'
    # A delayed registration is not sufficient to prove late H2D submission.
    # Only the actual transfer submit timestamp can establish this case.
    if (type(transfer.get('submit_ns'))is int and type(row.get('checkpoint_ns'))is int
            and transfer['submit_ns']>row['checkpoint_ns']):
        return 'transfer_incomplete'
    return 'unknown'


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def analyze(lease=None):
    cfg=freeze();budget(8<<20)
    if not read_json(ROOT/'final_complete.json')['passed']:raise RuntimeError('Parent diagnostic is not sealed')
    parent_files=('config.json','final_complete.json','report/complete.json')
    evidence={str(ROOT/p):sha_file(ROOT/p)for p in parent_files}
    detail_rows=[];request_rows=[];layer_rows=[];coverage=set();actions=Counter();counts=Counter()
    manifest=read_json(ROOT/'inputs.json');ids=manifest['request_ids']
    source_proof=read_json(ROOT/'gpu/pilot/complete.json')
    if source_proof['trials']!=15 or not source_proof['resources_closed']:raise RuntimeError('Expected complete5x3 diagnostic')
    for receipt in source_proof['trial_receipts']:
        if lease:check_lease(lease)
        path=Path(receipt['path']);proof=read_json(path);directory=path.parent
        evidence[str(path)]=sha_file(path)
        for name,field in (('trial.json','trial_sha256'),('events.json.gz','events_sha256')):
            digest=sha_file(directory/name)
            if digest!=proof[field]:raise RuntimeError('Sealed diagnostic payload changed')
            evidence[str(directory/name)]=digest
        raw=read_json(directory/'trial.json')
        with gzip.open(directory/'events.json.gz','rt') as stream:detail=json.load(stream)
        rid,iteration=raw['request_id'],raw['round'];key=rid,iteration
        if key in coverage:raise RuntimeError('Repeated request/round')
        coverage.add(key)
        transfers=[r for r in detail['transfers']if r['kind']=='prefetch' and r['phase']=='decode']
        physical={(r['step'],r['layer'],r['expert']):r for r in transfers}
        observations=raw['readiness']['events']
        if (len(physical)!=len(transfers) or len(observations)!=len(transfers)
                or set(physical)!={(r['step'],r['layer'],r['expert'])for r in observations}):
            raise RuntimeError('Actual-copy to snapshot bijection failed')
        group=Counter();by_layer=defaultdict(Counter);late=0
        for row in observations:
            coordinate=row['step'],row['layer'],row['expert'];transfer=physical[coordinate]
            category=classify(row,transfer);group[category]+=1;by_layer[row['layer']][category]+=1
            submitted_late=transfer['submit_ns']>row['checkpoint_ns'];late+=submitted_late
            detail_rows.append(dict(request_id=rid,round=iteration,step=row['step'],layer=row['layer'],
                expert=row['expert'],category=category,copy_complete=row['copy_complete'],
                original_reason=row['reason'],physical_submit_ns=transfer['submit_ns'],
                checkpoint_ns=row['checkpoint_ns'],started_after_checkpoint=submitted_late))
        logical=Counter(str(a)for g in detail['gate_events']for a in g['actions'].values())
        if logical['started']!=len(transfers) or sum(logical.values())!=64*25*6:
            raise RuntimeError('Physical-copy and intention counts disagree')
        actions.update(logical);counts.update(group)
        request_rows.append(dict(request_id=rid,round=iteration,physical_prefetches=len(transfers),
            **{c:group[c]for c in CATEGORIES},started_after_checkpoint=late,
            ready_fraction=group['ready']/len(transfers),
            never_started_cancelled_intentions=logical['deadline_before_start'],
            already_resident_or_inflight_intentions=sum(v for k,v in logical.items()if k.startswith('merged_'))))
        for layer in range(2,27):
            layer_rows.append(dict(request_id=rid,round=iteration,layer=layer,
                **{c:by_layer[layer][c]for c in CATEGORIES}))
    if coverage!={(rid,n)for rid in ids for n in range(3)}:raise RuntimeError('Incomplete5x3 panel')
    total=sum(counts.values());means={c:counts[c]/15 for c in CATEGORIES}
    request_equal=statistics.mean(statistics.mean(r['ready_fraction']for r in request_rows if r['request_id']==rid)for rid in ids)
    summary=dict(passed=True,at=now(),reused_GPU_diagnostic=True,new_GPU_runs=0,strategy_changed=False,
        trials=15,unique_requests=5,total_physical_prefetches=total,
        categories={c:counts[c]for c in CATEGORIES},mean_counts_per_request=means,
        fractions_by_physical_copy={c:counts[c]/total for c in CATEGORIES},
        request_equal_ready_fraction=request_equal,
        started_after_checkpoint=sum(r['started_after_checkpoint']for r in request_rows),
        intention_counts_separate_from_physical_copy_denominator=dict(actions),
        checkpoint=cfg['checkpoint'],selection_filter_used=False,
        limitation='An unavailable completed copy would be unknown unless eviction/overwrite is proven; no such ambiguous row occurred in this dataset. Incomplete Events do not separate queue wait from active DMA or measure GPU stall.')
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/'copy_causes.csv',detail_rows);write_csv(OUT/'by_request_round.csv',request_rows);write_csv(OUT/'by_layer.csv',layer_rows)
    atomic_json(OUT/'summary.json',summary)
    names={'ready':'已就绪','transfer_incomplete':'未就绪：搬运未完成','residency_lost':'未就绪：已失去驻留','unknown':'无法判定'}
    lines=['复用已完成的固定5题×3轮统一时点诊断，仅补齐原因统计；不重新启动GPU，不改变策略。','',
        '检查点：真实Top-6已传到CPU，完整需求批次已保护，尚未执行第一次按需获取。分母为全部实际启动的复制；不依据是否被Top-6选中筛选。','',
        '| 状态 | 15次请求总数 | 平均每请求 | 占实际复制 |','|---|---:|---:|---:|']
    for c in CATEGORIES:lines.append(f'| {names[c]} | {counts[c]} | {means[c]:.1f} | {counts[c]/total:.2%} |')
    lines+=['',f'检查点之后才启动：{summary["started_after_checkpoint"]}次；已经发起但未就绪的记录全部是复制完成Event未就绪。按请求等权的就绪率为{request_equal:.2%}。','',
        f'另有{actions["deadline_before_start"]}条曾排队但最终未启动、到截止后取消的预取意图，平均每请求{actions["deadline_before_start"]/15:.1f}条。它们没有发生物理预取复制，单列而不加入{total}次实际复制的分母。缓存已存在/在途合并的意图同样不重复计数。','',
        '本批证据指向搬运尚未完成，而非搬完后失去驻留。但Event未完成不能区分提交偏晚、H2D排队和实际复制各占多少时间；也不能直接等同于GPU停顿。0次失去驻留仅描述此批、此检查点，不代表其他时点永远不会淘汰。','',
        '原探针采用非阻塞Event查询，平均快照窗口11.85微秒、最大73.10微秒。本次为CPU复核，没有额外扰动模型。诊断不替代正式吞吐计时，旧LRU与预取的正式结果原样保留。','',
        '本轮不执行限量预取、保护驻留或理想ID对照。后续按当前原因优先考虑限量预取，是否保留仍以新的真实decode对照决定。','',
        '复现：python3 -m moe_am.prefetch_readiness_causes run']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    record=dict(passed=True,at=now(),parent_identity=cfg['identity'],inputs=evidence,
        sources={str(Path(__file__)):sha_file(__file__),str(Path('/opt/moe/project/tests/test_prefetch_readiness_causes.py')):sha_file('/opt/moe/project/tests/test_prefetch_readiness_causes.py')},
        outputs={p.name:sha_file(p)for p in OUT.iterdir()if p.name!='complete.json'},resources=budget())
    atomic_json(OUT/'complete.json',record);return record


def run():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    freeze();budget(8<<20)
    if (OUT/'complete.json').exists():
        old=read_json(OUT/'complete.json')
        for name,h in old['outputs'].items():
            if sha_file(OUT/name)!=h:raise RuntimeError('Sealed cause report changed')
        print(json.dumps(old));return
    for p in (Path(__file__),Path('/opt/moe/project/tests/test_prefetch_readiness_causes.py')):
        dest=EX/'cause_source'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(p,dest)
    with installed(evidence_path=EX/'causes_ownership.json'),guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','CUDA_VISIBLE_DEVICES=',
                  'python3','-m','moe_am.prefetch_readiness_causes','worker','--lease-path',str(monitor.path)]
            while True:
                try:attempt=run_cpu_container(monitor,argv,label='ready-causes');break
                except BusinessBusy:monitor.rearm()
    t,r=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    if t['ExitCode']!=0 or t['Running'] or t['Pid']!=0 or t['OOMKilled'] or not r['released']:
        raise RuntimeError('Cause analysis or CPU resource release failed')
    atomic_json(EX/'causes_release.json',dict(passed=True,attempt=str(attempt),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json'),
        report_sha256=sha_file(OUT/'complete.json')))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','worker'));p.add_argument('--lease-path');a=p.parse_args()
    if a.command=='run':run()
    else:
        check_lease(a.lease_path)
        tested=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_prefetch_readiness_causes'))
        if not tested.wasSuccessful()or tested.skipped:raise RuntimeError('Cause classification tests failed')
        result=analyze(a.lease_path);print(json.dumps(dict(passed=result['passed'],contracts=tested.testsRun)))


if __name__=='__main__':main()
