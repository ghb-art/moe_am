"""Real two-prompt comparison of first forecasting the next group one layer earlier."""
import argparse
from collections import Counter
from contextlib import ExitStack
from csv import DictWriter
from pathlib import Path
from statistics import fmean
from paper80_v2.resident import _derive
from . import projected_group_pilot as entry, paired_residual_6788 as measured
from .common import read_json, sha_file, atomic_json
from .cache_followup_live import require
from .gap80_probe import _offset, EVENT_RESOLUTION_NS

ROOT = entry.ROOT.with_name('deepseek_projected_group_early_live_v2')
EXECUTION = entry.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.projected_early_pilot'
UNIT = 'moe-projected-group-early-live-20261126-v2'
FILES = ('projected_early_pilot.py','projected_early_live.py','projected_group_early.py','projected_group_pilot.py')
METHODS = ('new6544','unbatched','early','lru')
ORDERS = (METHODS, METHODS[::-1], METHODS[2:]+METHODS[:2])
publish = _derive(measured.retained.publish, (), ROOT=ROOT)
budget = _derive(entry.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def command():
    return [f'--unit={UNIT}' if s.startswith('--unit=') else ENTRY if s==entry.ENTRY else s for s in entry.command()]


def deadlines(probe, result, labels):
    """Measure copy completion at actual target Gate entry; include wrong prefetches."""
    records=[r for r in result['transfers'] if r['phase']=='decode']
    counts=Counter()
    for rec, (observed, _, end, origin) in zip(records,probe.copies,strict=True):
        require(rec==observed,'Unaligned model and transfer stream ledgers')
        if origin is None: continue
        step,layer,expert=origin
        slack=_offset(probe.first,probe.gates[step,layer])-_offset(probe.first,end)
        before='uncertain' if abs(slack)<=EVENT_RESOLUTION_NS else ('before' if slack>0 else 'after')
        used=bool(expert in labels[step][layer-1]); counts[before]+=1
        if used: counts['used_'+before]+=1
    require(sum(counts[k] for k in ('before','after','uncertain'))==sum(r['kind']=='prefetch' for r in records),'Missing prefetch copy')
    return dict(counts)


def execute(ctx, arm, args, *, active, record, **options):
    from . import warm_block3_probe as device, warm_block_layer_probe as timeline, projected_early_live
    label=active['method']
    with ExitStack() as stack:
        layers=stack.enter_context(timeline.capture(ctx)) if active.get('diagnose') else None
        diag=stack.enter_context(device.capture(ctx)) if active.get('diagnose') and arm=='local' else None
        if label in ('unbatched','early'):
            result=projected_early_live.execute_request(ctx, arm, args, active=active,record=record,early=(label=='early'),**options)
        else:
            result=measured.execute_request(ctx,arm,args,active=active,record=record,**options)
        if layers is not None: result['_wait_probe']=layers
        if arm=='local':
            by_layer={l:[] for l in (6,10,14,18,22,26)}
            for event in result['gate_events']:
                if event['target'] in by_layer:
                    by_layer[event['target']].append((event['native_gate_cpu_ns']-event['cpu_ready_ns'])/1e6)
            result['_next_head_lead_ms']=fmean(fmean(v) for v in by_layer.values() if v)
        if diag is not None:
            result['_copy_deadlines']=deadlines(diag,result,record['expert_ids'][:result['decode_steps']].tolist())
    return result


def validate(item, expected):
    if item['method']=='early':
        require(all(str(item[k])==expected[k] for k in measured.NATIVE),'Earlier group changed native execution')
        require(int(item['history_lookups'])==int(item['decode_steps'])*7,'Wrong number of group lookups')
    else:
        entry.validate(item,expected)


def make_worker():
    def add(original, edits, **scope):
        extra=(
            ("'residual6788_' + job['attempt_nonce']", "'earlygroups_' + job['attempt_nonce']"),
            ("active['method'] in ('new6544', 'new6788') else ordinary", "active['method'] != 'lru' else ordinary"),
            ("size = PREFIX if stage == 'screen' else 80", "size = cfg['pilot_size']"),
            ('                    item = row_table(index, row, result, observed, phase, label, [])',
             "                    if '_early_core_timing' in result:\n                        result['_paper_core_timing'] = result['_early_core_timing']\n                    item = row_table(index, row, result, observed, phase, label, [])"),
            ("                    item.update(method=method, round=round_no + 1, native_id_source='cpu_dispatch')", "                    item.update(method=method, round=round_no + 1, native_id_source='cpu_dispatch', next_head_lead=result.get('_next_head_lead_ms'))"),
            ('                grouped = local', "                grouped = method == 'new6544'"),
            ("active.update(method=method, short=True, trace=False)", "active.update(method=method,short=True,trace=False,diagnose=False)"),
            ('                if round_no == 0:', '                if round_no < 0:'),
            ("                active.update(short=False, trace=False)",
             "                if method == 'early' and round_no == 0:\n"
             "                    active.update(short=True,trace=False,diagnose=False,early_equivalence=True)\n"
             "                    checks = []\n"
             "                    for j in range(2):\n"
             "                        item, test = measured(j,seq[j],smoke_refs[j],'smoke')\n"
             "                        require({k:item[k] for k in NATIVE} == old_smoke[j]['native'], 'Incorrect native smoke')\n"
             "                        checks.append(test['_early_equivalence'])\n"
             "                        del test\n"
             "                    atomic_json(folder/'equivalence.json',checks)\n"
             "                    files['equivalence.json']=sha_file(folder/'equivalence.json')\n"
             "                    active.pop('_early_shadow',None); active.pop('_early_audit_state',None)\n"
             "                    reset()\n"
             "                active.update(short=(round_no==2),trace=False,diagnose=(round_no==2),early_equivalence=False)"),
            ("item, result = measured(index, row, full_refs[index], stage)","item, result = measured(index,row,smoke_refs[index] if round_no==2 else full_refs[index], 'smoke' if round_no==2 else stage)\n                    if round_no==2:\n                        save_short(folder,index,method,item,result,files,old_smoke)"),
        )
        scope.update(ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, schedule=entry.schedule,compare_formal=validate,
                     execute_request=execute,save_short=save_short,require=require,NATIVE=measured.NATIVE)
        return _derive(original, (*edits,*extra), **scope)
    def wrap(original, edits, **scope): return _derive(original,edits,_derive=add,**scope)
    return _derive(measured.make_worker,(), _derive=wrap)()


def save_short(folder,index,method,item,result,files,expected):
    e=expected[index]
    require({k:item[k] for k in measured.NATIVE}==e['native'],'Short native outputs differ')
    if method in ('unbatched','new6544'): require(item['anchor_metadata_sha256']==e['anchor_sha256'],'Unexpected anchor change')
    name=f'deadlines{index}.json'; data=dict(id=item['id'],steps=item['decode_steps'],counts=result.get('_copy_deadlines',{}))
    trace=result.pop('_wait_probe').resolve(result,result['shared_copy'])
    data['explicit_weight_wait_ms_per_token']=fmean(sum(layer[2] for layer in layers)/1e6 for _,_,layers in trace['tokens'])
    atomic_json(folder/name,data); files[name]=sha_file(folder/name)


def report(cfg):
    root=ROOT/'full'; entries=[]
    for run,method in entry.schedule(cfg,'full',None):
        _,rows=measured.retained.prior.read_cell(root,cfg,run,method,cfg['pilot_size'])
        for i,r in enumerate(rows):
            steps=int(r['decode_steps']); opportunities=sum(int(r.get(f'h{h}_main_events') or 0) for h in range(1,5))*6
            def quality(field):
                return 100*sum(int(r[f'h{h}_{field}']) for h in range(1,5))/opportunities if opportunities else None
            data=dict(method=method,run=run+1,id=r['id'],steps=steps,decode=float(r['decode_ms'])/steps,request=float(r['request_ms']),
                      demand=int(r['decode_demand_copies']),prefetch=int(r['decode_prefetch_copies']),recall=quality('top6_hits'),coverage=quality('prefix_hits'),
                      anchor_lead_ms=float(r['anchor_ID_lead_mean_us'])/1000 if r['anchor_ID_lead_mean_us'] else None,
                      ranking=r['prediction_sha256'],anchor=r['anchor_metadata_sha256'],next_head_lead=float(r['next_head_lead']) if r['next_head_lead'] else None)
            diagnosis=read_json(root/f'r{run}'/method/f'deadlines{i}.json') if run==2 else {}
            info=diagnosis.get('counts',{});data['weight_wait_ms']=diagnosis.get('explicit_weight_wait_ms_per_token')
            for k in ('before','after','uncertain','used_before','used_after','used_uncertain'): data[k]=info.get(k,0) if run==2 else None
            entries.append(data)
    for method in METHODS:
        for i in cfg['full_ids'][:cfg['pilot_size']]:
            paired=[r for r in entries if r['run']!=3 and r['id']==i and r['method']==method]
            require(len(paired)==2 and len({(r['ranking'],r['anchor']) for r in paired})==1,'Earlier forecast identities differ across repetitions')
    out=ROOT/'report';out.mkdir(exist_ok=True)
    with (out/'by_request.csv').open('w',newline='') as f:
        writer=DictWriter(f,fieldnames=entries[0]);writer.writeheader();writer.writerows(entries)
    lines=['# 在上一组倒数第二层预测下一组', '', '两道相同 WildChat 请求，保留原生生成长度。计时各两轮，反转执行顺序；独立的复制完成诊断各取两题前八个 decode 步。', '', '| 方法 | decode ms/Token | 完整请求 ms | Recall@6 % | 前缀覆盖 % | 第6及后续组首 ID 提前 ms | 按需／预取复制每题 | Gate 前完成且命中／启动 | 显式等权重 ms/Token |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        rows=[r for r in entries if r['method']==method and r['run']!=3]; short=[r for r in entries if r['method']==method and r['run']==3]
        def avg(k):return '—' if rows[0][k] is None else f'{fmean(r[k] for r in rows):.3f}'
        pre=sum(r['prefetch'] for r in short);use=sum(r['used_before'] for r in short)
        lines.append(f"| {method} | {avg('decode')} | {avg('request')} | {avg('recall')} | {avg('coverage')} | {avg('next_head_lead')} | {avg('demand')} / {avg('prefetch')} | {use}/{pre} | {fmean(r['weight_wait_ms'] for r in short):.3f} |")
    lines+=['','`new6544` 合并组内输入；`unbatched` 与 `early` 使用相同的逐层真实输入传输，前者等待真实组首，后者提前一层。`early` 保留相同预算 6/5/4/4 和七次检索。复制完成与命中仅涉及实际发起的预取；区间边界容差 4 μs，显式等待取模型流上可见的权重依赖区间并集。预测组使用同一组原生 Gate、分层 LRU、单笔 H2D 预取在途。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n');return {n:sha_file(out/n) for n in ('summary.md','by_request.csv')}


run=_derive(entry.run,(
    ("pilot_method='Delay only the existing begin to the first1 handoff; two identical full prompts per stream'", "pilot_method='One-layer early bridging, matched individual transport and grouped control'"),
    ("attempt('entry'", "attempt('earlygroup'"), ("['rows']==18", "['rows']==24"), ("owners/entry.json", "owners/earlygroup.json"),
),ROOT=ROOT,EXECUTION=EXECUTION,FILES=FILES,ORDERS=ORDERS,ENTRY=ENTRY,budget=budget,publish=publish,command=command,report=report)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('action',choices=('run','worker','status'));cli.add_argument('--job',type=Path)
    args=cli.parse_args()
    if args.action=='worker':make_worker()(args.job)
    elif args.action=='run':run()
    else:
        for p in (ROOT/'status.json',ROOT/'full/progress.json'):
            if p.exists(): print(p.read_text())
