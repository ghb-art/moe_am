"""Build a self-contained, offline D1 or D2 comparison from the accepted timing report."""
import argparse
import csv
import json
from html import escape
from pathlib import Path

from . import wc_report


def inputs(folder, tier='d2'):
    count = wc_report.TIERS[tier]
    def read(name):
        with (folder/(name+'.csv')).open(encoding='utf-8',newline='') as stream:
            return list(csv.DictReader(stream))
    groups = {}
    for r in read('summary'):
        key=r['family']+'/'+r['method']
        if key in groups:
            raise ValueError('Repeated group')
        if int(r['requests']) != count:
            raise ValueError('Wrong benchmark size')
        groups[key] = dict(model=escape(r['model']), name=wc_report.METHOD_NAMES[r['method']], rows=[])
        if tier == 'd1':
            groups[key]['peak'] = int(r['peak_sample_bytes']) / 1e9
    questions = {}
    for r in read('per_request'):
        key=r['family']+'/'+r['method']
        i=int(r['index'])
        sample = [r['id'], r['category'], r['source_input_sha256']]
        group=groups[key]['rows']
        if questions.setdefault(i,sample) != sample or len(group)!=i:
            raise ValueError('Unpaired request')
        group.append([float(r[k]) if r[k] else None for k in ('ttft_ms','tpot_ms','e2e_ms')]+[int(r['generated_tokens'])])
    if not groups or any(len(g['rows'])!=count for g in groups.values()) or len(questions)!=count:
        raise ValueError(f'{count} verified requests per group required')
    return dict(groups=list(groups.values()),questions=[questions[i][:2] for i in range(count)])


def publish(folder, target, tier='d2'):
    count = wc_report.TIERS[tier]
    html = (TEMPLATE.replace('@@tier@@', tier.upper()).replace('@@count@@', str(count))
            .replace('@@each@@', str(count // len(wc_report.wc_data.TAGS))))
    payload = json.dumps(inputs(folder, tier),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    target.write_text(html.replace('@@data@@',payload),encoding='utf-8')


TEMPLATE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WildChat @@tier@@ · 推理时延</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#162e43;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1120px,95%);margin:32px auto 52px}header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:clamp(23px,4vw,34px);margin:0;letter-spacing:-.025em}h2{margin:0;font-size:19px}
p{color:#536b7b;margin:6px 0}small{color:#526878;font-size:13px}aside{display:flex;flex-wrap:wrap;align-items:end;gap:15px;margin:26px 0 12px}
label{font-size:13px;color:#39576a}select,input{display:block;padding:9px;border:1px solid #c6d4dd;border-radius:7px;margin-top:4px;background:white;color:#163751;font:inherit;font-size:15px}
select{min-width:120px}input{width:150px}button{cursor:pointer;background:#15384d;color:white;border:none;font:inherit;padding:9px 20px;border-radius:7px}
section{background:white;border:1px solid #dde7ec;border-radius:14px;margin:18px 0;padding:20px 22px;box-shadow:0 2px 8px #0b4c6c04}
.scroller{overflow-x:auto}table{width:100%;min-width:780px;border-collapse:collapse;white-space:nowrap;text-align:right;margin-top:16px;font-size:14px}
th,td{padding:11px 12px;border-bottom:1px solid #e9eff3}th{font-size:13px;color:#536b7b;font-weight:500;background:#f6f9fb}tr:last-child td{border:0}
td:nth-child(1),th:nth-child(1){text-align:left;font-weight:600}td:nth-child(2){font-size:13px;color:#5d7384}
td:nth-child(3),td:nth-child(4),td:nth-child(5){min-width:125px;width:18%}
strong{color:#007867}.track{height:5px;display:block;background:#ecf1f5;border-radius:8px;margin-top:4px;overflow:hidden}.bar{display:block;height:100%;background:#779bbb}.best .bar{background:#008573}
#badge{font-size:14px;background:#ddf1ec;color:#006c5b;padding:6px 14px;border-radius:30px}footer{margin-top:24px;font-size:14px}
@media(max-width:600px){main{margin-top:16px}section{padding:14px}aside{gap:8px}table{font-size:13px}}
</style><main><header><h1>WildChat @@tier@@ · 推理时延</h1><span id="badge"></span></header>
<p>同一批 @@count@@ 题 · 八类各 @@each@@ 题 · 单请求 · 最多生成 65 个 token</p>
<aside>
<label>题目类别<select id="category"><option value="">全部类别</option></select></label>
<label>统计方式<select id="stat"><option value="mean">平均值</option><option value="p50">中位数 P50</option><option value="p95">P95</option></select></label>
<label>按耗时升序<select id="sort"><option value="2">E2E</option><option value="0">TTFT</option><option value="1">TPOT</option></select></label>
<label>单题序号（1–@@count@@）<input id="index" type="number" min="1" max="@@count@@" placeholder="留空查看汇总"></label>
<button id="reset">重置</button></aside><p id="detail"></p>
<div id="models"></div><footer><h2>如何读表</h2>
<p>每个模型独立比较。同一列条形越短，耗时越低。绿色标出该组最短耗时。输出长度取所选请求的平均值。选单题时显示实际输出长度。</p>
<p>TTFT 从输入 token 就绪到收到首个 token。TPOT 为首末 token 间隔除以输出数减一，只有一个输出时留空。E2E 截至收到末个 token，受实际生成长度影响。P50 和 P95 均采用线性插值。</p>
<p id="memory"></p><p>仅展示已完成且通过核验的分组。两模型的显存限制、各方法的权重精度和执行实现有差异。表中数据衡量整套方法的耗时，未评估生成内容的准确性。</p>
</footer></main>
<script id="payload" type="application/json">@@data@@</script>
<script>
const $=id=>document.getElementById(id);
const {groups,questions}=JSON.parse($('payload').textContent);
const hasPeak=groups.every(g=>Number.isFinite(g.peak));
if(hasPeak)$('memory').textContent='峰值取整组运行期间的整卡显存采样最大值，选择类别或单题时保持不变。';
const tags={knowledge:'知识问答',math:'数学',code:'代码',writing:'写作',summary:'摘要',translation:'翻译',planning:'规划',chat:'聊天'};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
function calc(values,s){
 const a=values.filter(x=>x!==null);
 if(!a.length)return null;
 if(s==='mean')return mean(a);
 a.sort((x,y)=>x-y);
 const pos=(a.length-1)*(s==='p50'?.50:.95), i=Math.floor(pos);
 return a[i]+(a[Math.ceil(pos)]-a[i])*(pos-i)
}
function draw(){
 const selected=$('index').value, cat=$('category').value, measure=$('stat').value, by=Number($('sort').value);
 const single=selected!==''; const ix=Number(selected)-1;
 $('category').disabled=$('stat').disabled=single;
 if(single&&(!Number.isInteger(ix)||ix<0||ix>=questions.length)){$('models').innerHTML='';$('detail').textContent='请输入 1 到 @@count@@ 之间的整数';return}
 const indexes=single?[ix]:questions.map((q,i)=>i).filter(i=>!cat||questions[i][1]===cat);
 $('detail').textContent=single?'第 '+(ix+1)+' 题 · '+tags[questions[ix][1]]+' · '+questions[ix][0]:'每组 '+indexes.length+' 题 · '+(tags[cat]||'全部类别');
 let content='';
 for(const model of [...new Set(groups.map(g=>g.model))]){
   const data=groups.filter(g=>g.model===model).map(g=>{
     const a=indexes.map(i=>g.rows[i]);
     return {name:g.name,peak:g.peak,valid:a.filter(r=>r[1]!==null).length, tokens:mean(a.map(r=>r[3])), metrics:[0,1,2].map(i=>calc(a.map(r=>r[i]),measure))}
   }).sort((a,b)=>(a.metrics[by]??Infinity)-(b.metrics[by]??Infinity));
   const ranges=[0,1,2].map(i=>data.map(r=>r.metrics[i]).filter(x=>x!==null));
   content+='<section><header><h2>'+model+'</h2><small>整卡显存上限 '+(model.startsWith('DeepSeek')?'13':'24')+' GB</small></header><div class="scroller"><table><thead><tr><th>方法</th><th>有效 TPOT</th><th>TTFT · ms</th><th>TPOT · ms</th><th>E2E · 秒</th><th>输出 token</th>'+(hasPeak?'<th>整组峰值 · GB</th>':'')+'</tr></thead><tbody>';
   for(const row of data){
     content+='<tr><td>'+row.name+'</td><td>'+row.valid+' / '+indexes.length+'</td>';
     row.metrics.forEach((x,i)=>{
      if(x===null){content+='<td>—</td>';return}
      const val=(i===2?x/1000:x).toFixed(i===2?3:2), best=x===Math.min(...ranges[i]);
      content+='<td class="'+(best?'best':'')+'">'+(best?'<strong>'+val+'</strong>':val)+'<span class="track"><span class="bar" style="width:'+100*x/Math.max(...ranges[i])+'%"></span></span></td>'
     });
     content+='<td>'+row.tokens.toFixed(single?0:2)+'</td>'+(hasPeak?'<td>'+row.peak.toFixed(2)+'</td>':'')+'</tr>'
   }
   content+='</tbody></table></div></section>'
 }
 $('models').innerHTML=content
}
$('category').innerHTML+=Object.entries(tags).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('');
$('badge').textContent=groups.length+' / 10 组已验收 · '+(groups.length*questions.length)+' 次请求';
for(const k of ['category','stat','sort','index'])$(k).oninput=draw;
$('reset').onclick=()=>{$('category').value='';$('stat').value='mean';$('sort').value='2';$('index').value='';draw()};
draw()
</script></html>"""


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target',type=Path)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--tier', choices=tuple(wc_report.TIERS), default='d2')
    args=parser.parse_args()
    report=wc_report.build(partial=args.partial, tier=args.tier)
    publish(Path(report['folder']),args.target,args.tier)
