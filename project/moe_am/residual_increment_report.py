"""Request-level paired summaries and figures for the residual study."""
import csv
import gzip
import xml.etree.ElementTree as ET

import numpy as np

from .common import atomic_json, read_json, sha_file
from .residual_increment_study import ROOT, budget

PRIMARY = slice(1,26)
SPANS = {'layers2_26':PRIMARY, **{f'layer{i}':slice(i-1,i) for i in range(1,27)}}
WEIGHTS = (35,40,45,50,55)
NAMES = {'anchor':'Only z','only_m':'z + m','only_a':'z + a','paired':'z + m + a',
         'old_state':'Historical state','hidden_cosine':'Hidden cosine','z_cosine':'z cosine',
         'uncentered_cosine':'Projected cosine','reprojected':'Centered projected cosine',
         'centered_dot':'Centered dot','uncentered_dot':'Projected dot','shuffle_mean':'Shuffled values',
         'paired_shuffle_subset':'Paired, same subset'}
ZH = {'anchor':'当前残差', 'only_m':'当前残差＋历史 m', 'only_a':'当前残差＋历史 a',
      'paired':'当前残差＋成对增量', 'old_state':'同一历史行的完整状态',
      'hidden_cosine':'原隐藏空间双键余弦', 'z_cosine':'目标 Gate 空间残差单键余弦',
      'uncentered_cosine':'目标 Gate 投影余弦，保留均值', 'reprojected':'重新投影并中心化的双键余弦',
      'centered_dot':'中心化投影点积', 'uncentered_dot':'投影点积，保留均值',
      'shuffle_mean':'五次错配平均', 'paired_shuffle_subset':'成对增量，限可错配事件'}
METRICS = ('recall','exact','same_row','fallback')
CONTRASTS = (
    ('m_alone','only_m','anchor'), ('a_alone','only_a','anchor'),
    ('m_given_a','paired','only_a'), ('a_given_m','paired','only_m'),
    ('paired_vs_anchor','paired','anchor'), ('current_vs_historical_state','paired','old_state'),
    ('deployed_vs_hidden','paired','hidden_cosine'), ('two_keys_vs_z','paired','z_cosine'),
    ('recomputed_vs_deployed','reprojected','paired'),
    ('projection_without_centering','uncentered_cosine','hidden_cosine'),
    ('centering_with_unitization','reprojected','uncentered_cosine'),
    ('centering_without_unitization','centered_dot','uncentered_dot'),
    ('unitization_with_centering','reprojected','centered_dot'),
    ('unitization_without_centering','uncentered_cosine','uncentered_dot'),
    ('aligned_vs_shuffled','paired_shuffle_subset','shuffle_mean'),
)


def save_csv(name,rows):
    with (ROOT/name).open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average_layer(num,den):
    value = np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0)
    count = np.isfinite(value).sum(axis=1)
    return np.divide(np.nansum(value,axis=1),count,out=np.full(len(value),np.nan),where=count>0)


def paired(values,cats):
    groups = [values[(cats==c)&np.isfinite(values)] for c in np.unique(cats)]
    groups = [g for g in groups if len(g)]
    if not groups:
        return (None,None,None,0)
    rng = np.random.default_rng(17)
    draws = np.mean([rng.choice(g,size=(2000,len(g)),replace=True).mean(axis=1) for g in groups],axis=0)
    return (float(np.mean([g.mean() for g in groups])),*map(float,np.quantile(draws,(.025,.975))),
            sum(map(len,groups)))


def describe_boundary(meta,data,bins):
    rows = []
    x = data['diagnostic']
    ri = data['diagnostic_request']
    cat = np.asarray(meta['categories'])
    def add(layer,part,axis,bin_index,low,high):
        sub = x[part]
        if not len(sub):
            return
        base = sub[:,5]; correction=sub[:,6]
        healthy = (2*sub[:,4]<sub[:,2]) & (sub[:,10]==0) & (sub[:,12]==0)
        result=dict(dataset=meta['phase'],layer=layer,binned_by=axis,bin=bin_index,low=low,high=high,
                    events=len(sub),certified=int(healthy.sum()),
                    certified_fail=int(np.sum(healthy&(sub[:,8]==0))),
                    logit_ties=int(sub[:,9].sum()),true_softmax_ties=int(sub[:,10].sum()),
                    pred_logit_ties=int(sub[:,11].sum()),pred_softmax_ties=int(sub[:,12].sum()))
        for name,v in dict(recovered_exact=(base<6)&(correction==6),lost_exact=(base==6)&(correction<6),
                          better=correction>base,worse=correction<base,tied=correction==base,
                          gamma_native_equal=sub[:,7],same_head_exact=sub[:,8]).items():
            n = np.bincount(ri[part],minlength=len(cat))
            total = np.bincount(ri[part],weights=v,minlength=len(cat))
            per_request = np.divide(total,n,out=np.full(len(cat),np.nan),where=n>0)
            result[name],result[name+'_ci_low'],result[name+'_ci_high'],result[name+'_requests'] = paired(per_request,cat)
        rows.append(result)
    for l in range(1,27):
        use = (x[:,0]>0)&(x[:,1]==l)
        add(l,use,'all',0,None,None)
        for axis,column,cuts in zip(('margin','similarity'),(2,3),bins[str(l)],strict=True):
            finite = np.isfinite(x[:,column])
            labels = np.searchsorted(cuts,x[:,column],side='right')
            edges = [None,*cuts,None]
            for i in range(4):
                add(l,use&finite&(labels==i),axis,i,edges[i],edges[i+1])
            add(l,use&~finite,axis,'invalid',None,None)
    return rows


def summarize(meta,data):
    cats = np.asarray(meta['categories'])
    quality,comparisons,errors = [],[],[]
    base = {k:data[k] for k in data.files if not k.startswith(('diagnostic','error_','shuffle'))}
    shuffle = [data[f'shuffle{i}'] for i in range(5)]
    for j,values in enumerate(shuffle):
        base[f'shuffle{j}'] = values
    base['shuffle_mean'] = np.mean(shuffle,axis=0)
    err = {k[6:]:data[k] for k in data.files if k.startswith('error_')}
    err['shuffle_mean'] = np.mean([err[f'shuffle{i}'] for i in range(5)],axis=0)
    for s,scope in enumerate(('main','cold')):
        for span,section in SPANS.items():
            by_metric = {}
            for arm,arr in base.items():
                sample = arr[:,s,section]
                n = sample[:,:,0]
                vals = [average_layer(sample[:,:,i]/(6 if i==1 else 1),n) for i in range(1,5)]
                if arm in ('paired','only_m','only_a','old_state','paired_shuffle_subset'):
                    vals[2] = average_layer(n-base['paired'][:,s,section,4],n)
                elif arm=='anchor':
                    vals[2] = np.full(len(n),np.nan)
                by_metric[arm] = vals
                q = dict(dataset=meta['phase'],scope=scope,span=span,arm=arm,events=int(n.sum()))
                for label,v in zip(METRICS,vals,strict=True):
                    q[label],q[label+'_ci_low'],q[label+'_ci_high'],q[label+'_requests'] = paired(v,cats)
                quality.append(q)
            contrasts = list(CONTRASTS)
            if 'natural' in base:
                contrasts.append(('selected_weight_vs_equal','natural','paired'))
            for w in WEIGHTS:
                if f'w{w}' in base:
                    contrasts.append((f'w{w}_vs_equal',f'w{w}','paired'))
            for metric,ix in (('recall',0),('exact',1)):
                def save(label,delta):
                    estimate,lower,upper,n = paired(delta,cats)
                    comparisons.append(dict(dataset=meta['phase'],scope=scope,span=span,metric=metric,
                        comparison=label,difference=estimate,ci_low=lower,ci_high=upper,paired_requests=n))
                for label,left,right in contrasts:
                    save(label,by_metric[left][ix]-by_metric[right][ix])
                save('interaction',by_metric['paired'][ix]-by_metric['only_a'][ix]
                     -by_metric['only_m'][ix]+by_metric['anchor'][ix])
            for arm,array in err.items():
                for i,component in enumerate(('m','a','sum')):
                    totals,den = np.moveaxis(array[:,s,section,i,:],-1,0)
                    q,lo,hi,n = paired(average_layer(totals,den),cats)
                    errors.append(dict(dataset=meta['phase'],scope=scope,span=span,arm=arm,component=component,
                        relative_l2=q,ci_low=lo,ci_high=hi,requests=n,valid=int(den.sum()),
                        zero_norm=int(base[arm][:,s,section,0].sum()-den.sum())))
    return quality,comparisons,errors


def figures(quality, diff, boundary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    q = {(r['dataset'],r['arm']):r for r in quality if r['span']=='layers2_26' and r['scope']=='main'}
    def finish(fig, name):
        path=ROOT/(name+'.svg')
        fig.savefig(path,format='svg')
        plt.close(fig)
        ET.parse(path)
    def bars(arms,name):
        fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
        for ax,key,title in zip(axes,('recall','exact'),('Recall@6','Exact Top-6'),strict=True):
            y = np.arange(len(arms))
            a = [q['development',k][key] for k in arms]
            b = [q['confirmation',k][key] for k in arms]
            ax.scatter(a,y-.13,label='Development 80',color='#426685')
            ax.scatter(b,y+.13,label='Confirmation 200',color='#b74e38')
            ax.set_yticks(y,[NAMES[k] for k in arms])
            ax.invert_yaxis()
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.set_title(title)
            ax.grid(axis='x',alpha=.25)
        axes[0].legend()
        finish(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,key,title in zip(axes,('recall','exact'),('Recall@6','Exact Top-6'),strict=True):
        points = [next(r for r in diff if r['dataset']=='development' and r['scope']=='main' and
                  r['span']=='layers2_26' and r['metric']==key and r['comparison']==f'w{w}_vs_equal') for w in WEIGHTS]
        d,lo,hi = (100*np.asarray([r[k] for r in points]) for k in ('difference','ci_low','ci_high'))
        ax.errorbar(WEIGHTS,d,yerr=[d-lo,hi-d],marker='o',capsize=4)
        ax.axhline(0,color='0.6',ls='--')
        ax.set(title=title,xlabel='Attention retrieval weight (%)',ylabel='Difference vs. 50:50 (pp)',xticks=WEIGHTS)
    finish(fig,'weight_grid')
    bars(['anchor','only_m','only_a','paired','old_state'],'paired_increments')
    bars(['paired','hidden_cosine','z_cosine','reprojected','uncentered_cosine','centered_dot',
          'uncentered_dot','paired_shuffle_subset','shuffle_mean'],'retrieval_controls')
    fig,axes = plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    for ax,dimension in zip(axes,('margin','similarity'),strict=True):
        for metric,label in (('recovered_exact','Recovered Top-6'),('lost_exact','Lost Top-6')):
            grouped = []
            for k in range(4):
                rows = [r[metric] for r in boundary if r['dataset']=='confirmation' and
                        r['layer']>=2 and r['binned_by']==dimension and r['bin']==k and r[metric] is not None]
                grouped.append(float(np.mean(rows)) if rows else np.nan)
            ax.plot(range(1,5),grouped,marker='o',label=label)
        ax.set(xlabel=f'Layer-wise development {dimension} quartile',xticks=range(1,5))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend()
    finish(fig,'routing_boundaries')


def request_csv(writer,meta,data):
    for arm in data.files:
        if arm.startswith(('error_','diagnostic')):
            continue
        for request,cat,arr in zip(meta['requests'],meta['categories'],data[arm],strict=True):
            for scope,grid in zip(('main','cold'),arr,strict=True):
                for layer,values in enumerate(grid,1):
                    writer.writerow((meta['phase'],request,cat,scope,layer,arm,*values))


def report():
    budget(16<<20)
    quality, diff, errors, boundaries = [],[],[],[]
    bins = read_json(ROOT/'bins.json')
    with gzip.open(ROOT/'by_request_layer.csv.gz','wt',newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('dataset','request_id','category','scope','layer','arm','events','hits','exact','same_row','fallback'))
        for stage in ('development','confirmation'):
            meta = read_json(ROOT/(stage+'.json'))
            path = ROOT/(stage+'.npz')
            if meta['data_sha256']!=sha_file(path) or meta['bins_sha256']!=sha_file(ROOT/'bins.json'):
                raise ValueError('Replay and bins must match sealed data')
            with np.load(path,allow_pickle=False) as data:
                request_csv(writer,meta,data)
                q,d,e = summarize(meta,data)
                quality.extend(q); diff.extend(d); errors.extend(e)
                boundaries.extend(describe_boundary(meta,data,bins))
    for name,rows in (('quality.csv',quality),('contrasts.csv',diff),('contribution_error.csv',errors),
                      ('routing_boundaries.csv',boundaries)):
        save_csv(name,rows)
    figures(quality,diff,boundaries)
    selected = read_json(ROOT/'development.json')['selected_attention_percent']
    text = ['# DeepSeek 残差增量预测完整性实验','',
            f'开发集选出的 attention 检索权重为 {selected}%。主结果覆盖第 2–26 层并排除首 decode。按层、请求和类别等权，整请求类内配对 bootstrap 2,000 次。200 题此前用于缓存研究，本轮仅复核冻结的方法。','',
            '| 对照 | 开发 Recall@6 | 复核 Recall@6 | 开发完整命中 | 复核完整命中 |',
            '|---|---:|---:|---:|---:|']
    q = {(r['dataset'],r['arm']):r for r in quality if r['span']=='layers2_26' and r['scope']=='main'}
    for k,label in ZH.items():
        a,b = (q[stage,k] for stage in ('development','confirmation'))
        text.append('| '+label+' | '+' | '.join(f'{100*v:.3f}%' for v in
                    (a['recall'],b['recall'],a['exact'],b['exact']))+' |')
    text.extend(['','## 复核集的配对差值','',
                 '| 对照 | 指标 | 百分点 | 95% 区间 |','|---|---|---:|---:|'])
    for r in diff:
        if r['dataset']=='confirmation' and r['span']=='layers2_26' and r['scope']=='main':
            text.append(f"| {r['comparison']} | {r['metric']} | {100*r['difference']:+.3f} | [{100*r['ci_low']:+.3f}, {100*r['ci_high']:+.3f}] |")
    text.extend(['','权重中间结果、逐层点估计和区间见 CSV。历史两个分支始终按同一行取值，负对照在合法来源内成对移动。Gate 贡献误差使用未知分支的中心化投影为分母。路由边界公式按同一预测头 logits 检查，并单列浮点边界同分。'])
    (ROOT/'summary.md').write_text('\n'.join(text)+'\n')
    artifacts = ('summary.md','quality.csv','contrasts.csv','contribution_error.csv','routing_boundaries.csv',
                 'by_request_layer.csv.gz','weight_grid.svg','paired_increments.svg','retrieval_controls.svg','routing_boundaries.svg')
    atomic_json(ROOT/'report.json',{'selected_attention_percent':selected,
                'files':{name:sha_file(ROOT/name) for name in artifacts}})
