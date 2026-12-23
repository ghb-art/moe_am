"""Make time locality visible using only the existing100-request cosine table.

The extra different-Token-ID subset is explicitly separate from the original
population. Existing vectors, statistics, figures and bootstrap draws are not
modified. No model, CUDA, new generation or new trajectory is required.
"""
import argparse
import copy
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file, BusinessBusy

SOURCE=Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
ROOT=SOURCE/'report_evidence_v1'
EXECUTION=Path('/opt/moe/data/execution/deepseek_temporal_evidence_v1')
FONT=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
LAGS=(1,2,4,8,16,32)
MODES=('all','different_id')
BRANCHES=('attention','moe')


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>16<<20:
        raise RuntimeError('New temporal-evidence files exceed16MiB')
    used=tree_bytes(Path('/opt/moe/data/results'))+tree_bytes(Path('/opt/moe/data/execution'))
    if used+additional>32<<30:
        raise RuntimeError('Existing32GiB total result allowance reached')
    if shutil.disk_usage(SOURCE).free<(20<<30)+additional:
        raise RuntimeError('Existing20GiB free-space reserve reached')


def csv_file(path,rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def _curve(result,mode,branch,lag):
    return next(r for r in result['summary_rows'] if r['mode']==mode and r['branch']==branch
                and r['kind']=='curve' and r['lag']==lag)


def _delta(result,mode,branch):
    return next(r for r in result['summary_rows'] if r['mode']==mode and r['branch']==branch
                and r['kind']=='paired_delta')


def draw(result):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize
    from .temporal_report import _save,choose_font
    font_path=choose_font(FONT);font_manager.fontManager.addfont(str(font_path))
    font=font_manager.FontProperties(fname=str(font_path))
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    labels={'attention':'Attention 输出 a','moe':'MoE 输出 m'}
    mode_labels={'all':'原始共同位置','different_id':'不同 Token ID 的共同位置'}
    ids=sorted({r['request_id'] for r in result['request_rows']})
    lookup={(r['mode'],r['branch'],r['request_id'],r['lag']):r['mean_cosine']
            for r in result['request_rows']}
    finite=[float(v) for v in lookup.values() if v is not None and math.isfinite(float(v))]
    if not finite:
        raise ValueError('No time-locality evidence to plot')
    low=min(0.,math.floor(min(finite)*10)/10)
    high=max(1.,math.ceil(max(finite)*10)/10)
    cmap=copy.copy(plt.get_cmap('RdYlBu_r'));cmap.set_bad('#d9d9d9')
    norm=Normalize(vmin=low,vmax=high,clip=False)
    files=[]
    fig,axes=plt.subplots(2,2,figsize=(12,13),squeeze=False,constrained_layout=True)
    for mi,mode in enumerate(MODES):
        for bi,branch in enumerate(BRANCHES):
            ax=axes[mi,bi]
            matrix=np.asarray([[np.nan if lookup.get((mode,branch,rid,k)) is None
                                else lookup[mode,branch,rid,k] for k in LAGS] for rid in ids])
            image=ax.imshow(np.ma.masked_invalid(matrix),aspect='auto',interpolation='nearest',
                            cmap=cmap,norm=norm)
            ax.set_xticks(range(6),[str(k) for k in LAGS])
            positions=[0,19,39,59,79,99]
            ax.set_yticks(positions,[f'R{i+1:03d}' for i in positions])
            ax.set(xlabel='Token 间隔 k（从近到远）',ylabel='请求（按原始 ID 排序）',
                   title=f'{labels[branch]} · {mode_labels[mode]}')
    bar=fig.colorbar(image,ax=axes.ravel().tolist(),fraction=.025,pad=.02)
    bar.set_label('原始输出余弦相似度（各请求内对1–26层等权）',fontproperties=font)
    fig.suptitle('DeepSeek-V2-Lite / GSM8K / 已有100请求\n每行观察同一请求：向右距离增大；灰色表示没有合格共同位置',
                 fontproperties=font,fontsize=14)
    files+=_save(fig,ROOT/'request_lag_heatmaps',plt)

    # Each connector is one request. Neither Tokens nor layers are counted as
    # separate independent samples; the CI uses the original request draws.
    fig,axes=plt.subplots(2,2,figsize=(12,10),squeeze=False,constrained_layout=True)
    rng=np.random.default_rng(17)
    offsets={rid:float(x) for rid,x in zip(ids,rng.uniform(-.08,.08,len(ids)))}
    for mi,mode in enumerate(MODES):
        for bi,branch in enumerate(BRANCHES):
            ax=axes[mi,bi];count=0
            for rid in ids:
                near=lookup.get((mode,branch,rid,1));far=lookup.get((mode,branch,rid,32))
                if near is None or far is None:
                    continue
                x=offsets[rid]
                ax.plot([x,1+x],[near,far],color='#9ca3af',alpha=.40,linewidth=.65,zorder=1)
                ax.scatter([x],[near],s=12,color='#d95f02',alpha=.55,zorder=2)
                ax.scatter([1+x],[far],s=12,color='#2166ac',alpha=.55,zorder=2)
                count+=1
            for pos,k in enumerate((1,32)):
                row=_curve(result,mode,branch,k)
                if row['mean_cosine'] is not None:
                    mean=row['mean_cosine'];bounds=[mean-row['ci_low'],row['ci_high']-mean]
                    ax.errorbar([pos],[mean],yerr=np.asarray(bounds)[:,None],fmt='D',
                        color='black',markersize=7,capsize=5,linewidth=2,zorder=4)
            d=_delta(result,mode,branch)
            text=f"近 > 远：{d['positive_requests']}/{d['valid_requests']} 请求"
            if d['mean_delta'] is not None:
                text+=f"\n近−远均值：{d['mean_delta']:+.3f}\n95% 区间 [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
            ax.text(.97,.96,text,transform=ax.transAxes,ha='right',va='top',fontsize=10,
                    bbox={'facecolor':'white','alpha':.85,'edgecolor':'#dddddd'})
            ax.set_xticks([0,1],['相邻 Token\nk=1','远隔 Token\nk=32'])
            ax.set_xlim(-.25,1.25);ax.set_ylim(low,high)
            ax.set(ylabel='原始输出余弦（请求内全层等权）',
                   title=f'{labels[branch]} · {mode_labels[mode]}（n={count}）')
            ax.grid(axis='y',alpha=.2)
    fig.suptitle('时间邻近是否更相似？同一请求的相邻／远隔配对\n连线：同一请求；黑色菱形：请求均值与95%区间；差值区间采用整请求配对',
                 fontproperties=font,fontsize=14)
    files+=_save(fig,ROOT/'near_far_paired',plt)
    return files,{'heatmap_color_range':[low,high],'paired_plot_y_range':[low,high],
        'request_order':ids,'request_jitter_seed':17,'all_raw_cosines_preserved':True,
        'missing_color':'#d9d9d9'}


def worker():
    import unittest
    from .temporal_evidence_stats import analyze
    tests=unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('tests.test_temporal_evidence_stats'))
    if not tests.wasSuccessful() or tests.skipped:
        raise ValueError('Time-evidence support and paired-bootstrap tests failed')
    ROOT.mkdir(parents=True,exist_ok=True);budget(8<<20)
    result=analyze(SOURCE)
    for name,rows in (('request_curves.csv',result['request_rows']),
                      ('summary.csv',result['summary_rows']),('support.csv',result['support_rows'])):
        csv_file(ROOT/name,rows)
    figures,style=draw(result)
    csv_file(ROOT/'request_index.csv',[{'display_id':f'R{i+1:03d}','request_id':rid}
                                       for i,rid in enumerate(style['request_order'])])
    lines=['# a/m时间相似性的直接证据','','本补充只使用已保存的原始余弦和实际消费Token ID，不重新生成轨迹或运行模型。',
        '每个请求、每层取能构造所有六个间隔的共同当前位置，先在请求内对层等权，再对请求等权。',
        '不同ID子集进一步要求当前位置Token ID不同于六个历史端点中每一个的ID；整个当前位置一并保留或排除，避免各间隔使用不同位置。',
        '该子集不能消除所有模板/语义重复或长期公共方向；近远差值是时间局部性的描述性证据，不证明因果、专家预测准确率或推理加速。','',
        '| 位置集合 | 分支 | 有效请求 | 相邻余弦 | 远隔余弦 | 近−远及配对95%区间 | 近>远请求 |',
        '|---|---|---:|---:|---:|---|---:|']
    for mode in MODES:
        for branch in BRANCHES:
            near=_curve(result,mode,branch,1);far=_curve(result,mode,branch,32);d=_delta(result,mode,branch)
            label='原共同位置' if mode=='all' else '不同TokenID共同位置'
            delta='未定义' if d['mean_delta'] is None else f"{d['mean_delta']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"
            lines.append(f"| {label} | {branch} | {d['valid_requests']} | {near['mean_cosine']:.4f} | {far['mean_cosine']:.4f} | {delta} | {d['positive_requests']} |")
    lines+=['','原始曲线的数值已逐请求核对；配对区间复用原分析保存的2000×100整请求重采样索引，不重新抽取。',
        '这些请求来自同一模型、GSM8K与固定生成长度；只据此描述本批时间关系，不将高余弦写成预测或系统收益。','']
    (ROOT/'summary.md').write_text('\n'.join(lines))
    outputs=[*figures,*(ROOT/name for name in ('request_curves.csv','summary.csv','support.csv','request_index.csv','summary.md'))]
    atomic_json(ROOT/'publication.json',{'passed':True,'at':now(),'scope':'new contrasts from sealed cosine tables',
        'binding':result['binding'],'tests':tests.testsRun,'style':style,
        'source_sha256':sha_file(__file__),
        'stats_source_sha256':sha_file(Path(__file__).with_name('temporal_evidence_stats.py')),
        'outputs':{p.name:sha_file(p) for p in outputs},'new_collection':False,'GPU_used':False})
    budget()


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old=base.ROOT,base.EXECUTION,base.space
    base.ROOT,base.EXECUTION,base.space=ROOT,EXECUTION,budget
    try:
        with base.guarded() as guard:
            yield guard
    finally:
        base.ROOT,base.EXECUTION,base.space=old


def run():
    import shutil
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .temporal_spec import MODEL
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    files=(Path(__file__),Path(__file__).with_name('temporal_evidence_stats.py'),
           Path('/opt/moe/project/tests/test_temporal_evidence_stats.py'))
    before={str(p):sha_file(p) for p in files}
    budget(8<<20)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,ROOT,MODEL);monitor.extra_mounts.append((str(FONT),str(FONT),True))
            (EXECUTION/'mplconfig').mkdir(exist_ok=True)
            argv=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                  'OPENBLAS_NUM_THREADS=1','MPLCONFIGDIR='+str(EXECUTION/'mplconfig'),
                  'python3','-m','moe_am.temporal_evidence','--worker']
            while True:
                try:
                    attempt=run_cpu_container(monitor,argv,label='temporal-evidence')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if {str(p):sha_file(p) for p in files}!=before:
        raise ValueError('Temporal-evidence code changed during the CPU run')
    snapshot=EXECUTION/'source';snapshot.mkdir(exist_ok=True)
    for p in files:shutil.copyfile(p,snapshot/p.name)
    atomic_json(ROOT/'release.json',{'passed':True,'at':now(),'attempt':str(attempt),
                'sources':before,'publication_sha256':sha_file(ROOT/'publication.json')})
    print(ROOT,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');args=p.parse_args()
    if args.worker:worker()
    else:run()
