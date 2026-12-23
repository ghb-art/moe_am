"""Compare a new snapshot of ReTrace B with the previously accepted five D1 runs."""
from . import d1_retrace_scores as scores, wc_d1_audit as audit
from statistics import fmean
from types import SimpleNamespace
from . import wc_retrace_d1 as own, wc_run as w, wc_report as r, wc_dashboard as dashboard
from .common import atomic_json, read_json, sha_file, digest
from .deepseek_grouped_13g import rebind

FAMILIES = ('deepseek','qwen')
LABELS = dict(r.METHOD_NAMES, retrace='ReTrace')
OUT = own.ROOT/'reports/d1'
METHODS = ('retrace', *w.METHODS)


def compare(rows, ref):
    check = ('index','id','category','source_input_sha256','model_input_sha256')
    if any(any(x[k] != y[k] for k in check) for x,y in zip(rows, ref, strict=True)):
        raise ValueError('Unpaired D1 input')
    full = [(x, y) for x,y in zip(rows,ref) if x['generated_tokens'] == y['generated_tokens'] == 65]
    us,them = (fmean(x['e2e_ms'] for x in group)/1000 for group in (rows,ref))
    ours79, theirs79 = (fmean(x['e2e_ms'] for x in group[1:])/1000 for group in (rows,ref))
    return dict(family=ref[0]["family"],baseline=ref[0]['method'],requests=len(rows),retrace_s=us,baseline_s=them,
                retrace_after_first_s=ours79,baseline_after_first_s=theirs79,
                after_first_change_pct=100*(ours79/theirs79-1),
                relative_time_change_pct=100*(us/them-1),
                retrace_faster=sum(x['e2e_ns']<y['e2e_ns'] for x,y in zip(rows,ref)),
                identical_output=sum(x['output_sha256']==y['output_sha256'] for x,y in zip(rows,ref)),
                both_65=len(full),
                retrace_65_s=fmean(x['e2e_ms'] for x,_ in full)/1000 if full else None,
                baseline_65_s=fmean(y['e2e_ms'] for _,y in full)/1000 if full else None,
                retrace_65_faster=sum(x['e2e_ns']<y['e2e_ns'] for x,y in full))


def prior_outputs(rows):
    # Independent post-run check. Earlier request times are never imported.
    root=w.ROOT.parent/('deepseek_retrace_prefill_wildchat1600_v1/full/B' if rows[0]['family']=='deepseek'
                        else 'deepseek_qwen36_retrace_unified1600_v1/qwen/ours')
    proof=read_json(root/'measurement.json')
    cfg=read_json(root/'config.json')
    if proof['binding'] != digest(cfg) or not proof['passed']:
        raise ValueError('Invalid historical ReTrace binding')
    equal=0
    for row in rows:
        i=cfg['request_ids'].index(row['id'])
        name=f'requests/{i:04d}.json'
        if sha_file(root/name)!=proof['files'][name]:
            raise ValueError('Invalid historical ReTrace output')
        other=read_json(root/name)
        if (other['id'],other['source_input_sha256'])!=(row['id'],row['source_input_sha256']):
            raise ValueError('Input mismatch')
        equal+=digest(other['generated_ids'])==row['output_sha256']
    return equal


def publish():
    summaries=[]
    categories=[]
    predictions=[]
    source=w.datasets()['d1']
    pairs,prior,all_rows,receipts=[],{},[],{}
    original=w.ROOT/'reports/d1'
    baseline=read_json(original/'receipts.json')
    for file,h in baseline['hashes'].items():
        if sha_file(original/file)!=h:
            raise ValueError(f'Baseline changed: {file}')
    for family in FAMILIES:
        groups={}
        receipt=read_json(own.ROOT/'receipts'/(family+'.json'))
        for m in METHODS:
            active=m=='retrace'
            artifacts=(own if active else w).accepted(family,m,'d1')
            meta=receipt if active else baseline['runs'][family+'/'+m]
            if (artifacts[1]!=meta['config'] or artifacts[2]!=meta['proof'] or not meta['gpu_release']
                    or artifacts[1]['input_stream']!=receipt['config']['input_stream']):
                raise ValueError('Different settings or receipt for '+m)
            rows=(own.read_requests if active else r._requests)(family,m,source,artifacts,'d1')
            if active:
                predictions.extend(scores.extract(family,artifacts))
            groups[m]=rows
            summaries.append(dict(r._summary(rows,'d1'),**r._memory(artifacts)))
            for tag in w.wc_data.TAGS:
                bucket=[row for row in rows if row['category']==tag]
                if len(bucket)!=10:
                    raise ValueError('Unexpected category')
                categories.append(dict(r._summary(bucket,'d1'),category=tag))
            receipts[family+'/'+m]=meta
            all_rows.extend(rows)
        pairs.extend(compare(groups['retrace'],groups[m]) for m in w.METHODS)
        prior[family]=prior_outputs(groups['retrace'])
    summary=sorted(summaries,key=lambda x:(x['family'],x['e2e_mean_ms']))
    report=dict(tier='d1',complete=True,measured_requests=960,accepted=12,total=12,missing=[],
                generated_tokens=sum(x['generated_tokens'] for x in summary),summary=summary)
    prediction_summary = list(scores.aggregate(predictions))
    md = rebind(r._markdown,METHOD_NAMES=LABELS)
    def markdown(info):
        text=md(info)
        title,_,rest = text.partition('\n')
        doc=title+'\n\n本轮新测 ReTrace 共 160 次请求，另 800 次取自已验收的五种方法历史记录。各组预热不同，未在同一时段重测。\n'+rest
        def seconds(n):
            return '—' if n is None else f'{n:.3f}'
        lines=['','## 本轮运行范围','',
               '两套 ReTrace 均使用 BF16。DeepSeek 用两条独立请求预热，每条最多生成 9 个 token。Qwen 用一条独立请求预热，最多生成 3 个 token。预热后清空专家缓存。',
               '', '- DeepSeek-V2-Lite Base 采用 13 GB、428 个专家槽。B 预填充按真实需求滚动加载，解码固定分成 3、3、3、3、3、3、4、4 层。',
               '- Qwen3.6-35B-A3B 采用 24 GB、2400 个专家槽。沿用 Qwen 正式版，首层单独一组，其余 39 层每 3 层一组。',
               '- 两者各使用 384 条离线记录和 64 条在线记录。独立初始化后按 D1 原顺序运行，保留组内跨请求状态。D1 曾用于分组实验。',
               '',f"测试结束后对照此前正式版 1600 题留档，DeepSeek 有 {prior['deepseek']}/80 题、Qwen 有 {prior['qwen']}/80 题的完整生成序列哈希一致。"
               '早期计时未纳入本轮。生成序列相同只表示复现情况。','',
               '## 同题比较','',
               '耗时变化以各对照方法的 80 题平均 E2E 为分母。负值表示 ReTrace 用时更短。第 5 列剔除双方首题，仅作对照。末三列仅统计两边都生成满 65 个 token 的同一道题。',
               '', '| 模型 | 对照方法 | ReTrace 耗时变化 | ReTrace 更快的题数 | 去掉首题后变化 | 两边满长题数 | ReTrace 秒 | 对照秒 |',
               '|---|---|---:|---:|---:|---:|---:|---:|']
        for p in sorted(pairs,key=lambda x:(x['family'],x['baseline_s'])):
            lines.append(f"| {p['family']} | {LABELS[p['baseline']]} | {p['relative_time_change_pct']:+.2f}% | {p['retrace_faster']}/80 | "
                         f"{p['after_first_change_pct']:+.2f}% | {p['both_65']} | {seconds(p['retrace_65_s'])} | {seconds(p['baseline_65_s'])} |")
        lines.extend(['','每组仅运行一次。首题计入统计，时段和冷启动开销可能影响均值。详见 [配对表](paired.csv)。',''])
        lines.extend(scores.table(prediction_summary))
        return doc+'\n'.join(lines)
    rebind(r._publish,_markdown=markdown)(OUT,report,all_rows,categories)
    scores.write_csv(OUT/'paired.csv', pairs)
    scores.write_csv(OUT/'prediction_requests.csv', predictions)
    scores.write_csv(OUT/'predictions.csv', prediction_summary)
    verified = rebind(audit.audit,METHODS=METHODS)(OUT)
    if not verified['complete'] or verified['tokens']!=report['generated_tokens']:
        raise ValueError('Offline check failed')
    view=SimpleNamespace(METHOD_NAMES=LABELS,TIERS=r.TIERS,wc_data=w.wc_data)
    html=(dashboard.TEMPLATE.replace(' / 10 组',' / 12 组')
          .replace('每个模型独立比较。','本轮评测 DeepSeek 固定八组 + B 和 Qwen 统一版 ReTrace，另五种方法沿用上轮同题结果。')
          .replace('WildChat @@tier@@ · 推理时延','WildChat @@tier@@ · ReTrace 双模型对比'))
    main=[x for x in prediction_summary if x["subset"]=="main"]
    details = ''.join(f"<tr><td>{'DeepSeek' if x['family']=='deepseek' else 'Qwen'}</td>"
                      f"<td>Top-{x['top_k']}</td><td>{x['valid_requests']}</td>"
                      f"<td>{x['mean_recall_pct']:.2f}%</td><td>{x['mean_exact_pct']:.2f}%</td></tr>" for x in main)
    panel = ('<section><h2>ReTrace 专家预测 · 全部 80 题</h2>'
             '<p>统计第二次解码起的有效请求，按题等权平均，不随上方筛选变化。</p>'
             '<div class="scroller"><table><thead><tr><th>模型</th><th>专家数</th><th>有效题数</th>'
             '<th>专家召回率</th><th>整组命中率</th></tr></thead><tbody>'+details+'</tbody></table></div>'
             '<p>DeepSeek 统计 26 个 MoE 层，Qwen 统计第 2 至 39 层（从 0 编号）。'
             '整组命中要求该层全部专家预测正确。</p></section>')
    html = (html.replace('<footer>',panel+'<footer>')
            .replace('<aside>', '<p>ReTrace 为本轮新测，其余五种方法取自上轮同题实测。预热和运行时段有差异。</p><aside>')
            .replace('<label>单题序号', '<label>首题处理<select id="skip"><option value="">保留首题</option>'
                     '<option value="1">去掉首题</option></select></label><label>单题序号')
            .replace("filter(i=>!cat||questions[i][1]===cat)", "filter(i=>(i>0||!$('skip').value)&&(!cat||questions[i][1]===cat))")
            .replace("$('category').disabled=", "$('skip').disabled=$('category').disabled=")
            .replace("'sort','index'", "'sort','index','skip'")
            .replace("$('index').value='';draw()", "$('index').value='';$('skip').value='';draw()")
            .replace("</style>", "tr.ours{background:#eef6ff} tr.ours td:first-child{color:#124795}</style>")
            .replace("content+='<tr><td>'+row.name", "content+=(row.name==='ReTrace'?'<tr class=ours>':'<tr>')+'<td>'+row.name"))
    rebind(dashboard.publish,wc_report=view,inputs=rebind(dashboard.inputs,wc_report=view),TEMPLATE=html)(
        OUT,OUT/'comparison.html','d1')
    files = ('per_request.csv', 'summary.csv', 'category.csv', 'paired.csv', 'prediction_requests.csv',
             'predictions.csv', 'comparison.html', 'report.md')
    hashes = {name:sha_file(OUT/name) for name in files}
    atomic_json(OUT/'receipts.json',dict(prior_identical_outputs=prior,runs=receipts,hashes=hashes,audit=verified))
    return report


if __name__=='__main__':
    for row in publish()['summary']:
        print(row['method'],round(row['e2e_mean_ms'],3),round(row['tpot_mean_ms'],3))
