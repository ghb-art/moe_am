"""Presentation-only redraw of the sealed DeepSeek100 temporal statistics.

No model, trace, estimator or bootstrap is rerun. Original figures and their
publication hashes remain intact; this revision has its own output receipt.
"""
import argparse
import copy
from contextlib import contextmanager
import math
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file, BusinessBusy

SOURCE = Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
OUTPUT = SOURCE/'report_style_v2'
EXECUTION = Path('/opt/moe/data/execution/deepseek_temporal_style_v2')
FONT = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    used = tree_bytes(Path('/opt/moe/data/results')) + tree_bytes(Path('/opt/moe/data/execution'))
    if used+additional > 32<<30:
        raise RuntimeError('Existing32GiB total allowance reached')
    if tree_bytes(OUTPUT)+tree_bytes(EXECUTION)+additional > 16<<20:
        raise RuntimeError('Presentation revision16MiB allowance reached')
    if shutil.disk_usage(SOURCE).free < (20<<30)+additional:
        raise RuntimeError('Existing20GiB free-space reserve reached')


def display_rows(rows):
    return [r for r in rows if r['layer'] in (None,2,12,25)]


def curve_bounds(rows):
    """One common focused scale, including every shown confidence interval."""
    values = [float(row[key]) for row in display_rows(rows)
              for key in ('mean_cosine','ci_low','ci_high') if row[key] is not None]
    if not values:
        return 0.,1.
    low,high = min(values),max(values)
    margin = max(.015,.025*(high-low))
    lower = max(-1.,math.floor((low-margin)*10)/10)
    upper = min(1.,math.ceil((high+margin)*10)/10)
    if lower >= upper:
        return max(-1.,low-.05),min(1.,high+.05)
    return lower,upper


def mean_audit(rows):
    """Algebraic cross-check of already saved layer estimates, not new statistics."""
    records = []
    for branch in ('attention','moe'):
        for lag in (1,2,4,8,16,32):
            layers = {r['layer']:r['mean_cosine'] for r in rows
                      if r['branch']==branch and r['lag']==lag and r['scope']=='physical_layer'}
            overall = next(r['mean_cosine'] for r in rows if r['branch']==branch
                           and r['lag']==lag and r['scope']=='all_layers')
            if set(layers)!=set(range(1,27)) or any(v is None for v in layers.values()):
                raise ValueError('This redraw requires the original complete26layer estimates')
            check = math.fsum(layers.values())/26
            if abs(check-overall)>1e-12:
                raise ValueError('Saved all-layer mean differs from the26equal layer means')
            records.append({'branch':branch,'lag':lag,'all_layer_mean':overall,
                'mean_of26saved_layer_means':check,'absolute_error':abs(check-overall),
                'layer2':layers[2],'layer12':layers[12],'layer25':layers[25],
                'layer_min':min(layers.values()),'layer_max':max(layers.values()),
                'layers_above_layer2':sum(v>layers[2] for v in layers.values()),
                'layers_above_layer12':sum(v>layers[12] for v in layers.values())})
    return records


def draw(analysis,data,rows,font_path):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize
    from .temporal_report import _save, BRANCH_LABELS

    font_manager.fontManager.addfont(str(font_path))
    font = font_manager.FontProperties(fname=str(font_path))
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    cmap = copy.copy(plt.get_cmap('RdYlBu_r'))
    cmap.set_bad('#d9d9d9')
    norm = Normalize(vmin=-.1,vmax=1,clip=False)
    finite_heat = data['heatmap'][np.isfinite(data['heatmap'])]
    example_finite = [m[np.isfinite(m)] for m in data['sample_matrices'].values()]
    extrema = [float(finite_heat.min()),float(finite_heat.max())]
    extrema += [float(f(x)) for x in example_finite if len(x) for f in (np.min,np.max)]
    if min(extrema)<-.1 or max(extrema)>1+1e-12:
        raise ValueError('Shared color bounds would hide actual saved cosine values')
    files = []

    def colorbar(fig,image,axes):
        bar = fig.colorbar(image,ax=axes.ravel().tolist(),fraction=.022,pad=.02,
                           ticks=[-.1,0,.25,.5,.75,1])
        bar.set_label('真实余弦相似度（蓝：低；红：高）',fontproperties=font)

    fig,axes = plt.subplots(6,2,figsize=(12,20),squeeze=False,constrained_layout=True)
    for ki,lag in enumerate((1,2,4,8,16,32)):
        for bi,branch in enumerate(('attention','moe')):
            ax = axes[ki,bi]
            image = ax.imshow(np.ma.masked_invalid(data['heatmap'][bi,:,ki,:]),
                aspect='auto',interpolation='nearest',cmap=cmap,norm=norm,
                extent=(-.5,63.5,26.5,.5))
            ax.set(title=f'{BRANCH_LABELS[branch]}：间隔 k={lag}',
                   xlabel='当前 decode 位置 t',ylabel='物理层编号')
            ax.set_xticks([0,16,32,48,63]);ax.set_yticks([1,2,6,12,18,25,26])
    colorbar(fig,image,axes)
    fig.suptitle('DeepSeek-V2-Lite / GSM8K / 100 请求\n层 × decode 时间相似性；灰色：无合法配对；全部子图共享色标',
                 fontproperties=font,fontsize=14)
    files += _save(fig,OUTPUT/'temporal_heatmaps',plt)

    fig,axes = plt.subplots(2,3,figsize=(14,8),squeeze=False,constrained_layout=True)
    steps = data['sample_steps'];d = len(steps)
    for bi,branch in enumerate(('attention','moe')):
        for ci,layer in enumerate((2,12,25)):
            ax = axes[bi,ci]
            matrix = data['sample_matrices'][f'{branch}_{layer}']
            image = ax.imshow(np.ma.masked_invalid(matrix),cmap=cmap,norm=norm,
                              interpolation='nearest',aspect='equal')
            positions = np.unique(np.linspace(0,d-1,min(d,5)).round().astype(int))
            ax.set_xticks(positions,[str(int(steps[x])) for x in positions])
            ax.set_yticks(positions,[str(int(steps[x])) for x in positions])
            ax.set(title=f'{BRANCH_LABELS[branch]}，第 {layer} 层',
                   xlabel='decode 位置',ylabel='decode 位置')
    colorbar(fig,image,axes)
    rid = analysis['sample']['request_id']
    fig.suptitle(f'DeepSeek-V2-Lite / GSM8K / 固定示例 {rid}\nToken × Token；灰色：首 decode / 自身比较；保留实际负余弦',
                 fontproperties=font,fontsize=13)
    files += _save(fig,OUTPUT/'example_token_matrices',plt)

    ylim = curve_bounds(rows)
    fig,axes = plt.subplots(1,2,figsize=(12,4.6),squeeze=False,constrained_layout=True)
    for bi,branch in enumerate(('attention','moe')):
        ax = axes[0,bi]
        for layer,color in zip((None,2,12,25),('#222222','#2166ac','#ef8a24','#b2182b')):
            part = sorted((r for r in rows if r['branch']==branch and r['layer']==layer),
                          key=lambda r:r['lag'])
            xs = [r['lag'] for r in part]
            ys = [r['mean_cosine'] for r in part]
            low = [r['ci_low'] for r in part];high = [r['ci_high'] for r in part]
            label = '1–26层等权均值' if layer is None else f'第 {layer} 层'
            ax.plot(xs,ys,'o-',color=color,label=label,linewidth=1.8,markersize=5)
            ax.fill_between(xs,low,high,color=color,alpha=.14)
        ax.set_xscale('log',base=2);ax.set_xlim(.9,35.2)
        ax.set_xticks([1,2,4,8,16,32],['1','2','4','8','16','32'])
        ax.set_ylim(*ylim)
        ax.set(title=BRANCH_LABELS[branch],xlabel='Token 间隔 k',ylabel='真实余弦相似度')
        ax.grid(alpha=.22);ax.legend(prop=font,loc='best',fontsize=8)
    fig.suptitle('DeepSeek-V2-Lite / GSM8K / 100 请求\n相同共同当前位置；阴影：请求 bootstrap 95% 区间；两图共享聚焦纵轴',
                 fontproperties=font,fontsize=13)
    files += _save(fig,OUTPUT/'common_position_curves',plt)
    return files,{'heatmap_color_bounds':[-.1,1.],
                  'heatmap_actual_extrema':[min(extrema),max(extrema)],
                  'curve_shared_y_bounds':list(ylim),'colormap':'RdYlBu_r',
                  'missing_color':'#d9d9d9','all_values_and_intervals_preserved':True}


def worker():
    from .temporal_report import checked_analysis,checked_plot_data,read_curve_rows,choose_font
    from .temporal_stats import write_csv
    OUTPUT.mkdir(parents=True,exist_ok=True)
    budget(8<<20)
    previous = read_json(SOURCE/'report/publication.json')
    original_files = {name:sha_file(SOURCE/'report'/name) for name in previous['outputs']}
    if original_files!=previous['outputs']:
        raise ValueError('Original publication files changed')
    analysis,_ = checked_analysis(SOURCE)
    data = checked_plot_data(SOURCE,analysis)
    rows = read_curve_rows(SOURCE)
    mean_check = mean_audit(rows)
    figures,style = draw(analysis,data,rows,choose_font(FONT))
    path = OUTPUT/'layer_mean_check.csv'
    write_csv(path,list(mean_check[0]),mean_check)
    files = [*figures,path]
    if any(sha_file(SOURCE/'report'/name)!=expected for name,expected in original_files.items()):
        raise ValueError('Presentation revision modified the original report')
    atomic_json(OUTPUT/'publication.json',{'passed':True,'at':now(),'scope':'presentation only',
        'source_analysis_sha256':sha_file(SOURCE/'analysis_complete.json'),
        'original_publication_sha256':sha_file(SOURCE/'report/publication.json'),
        'source_sha256':sha_file(__file__),'original_files_unchanged':True,
        'statistics_and_bootstrap_rerun':False,'outputs':{p.name:sha_file(p) for p in files},**style})
    budget()


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old = base.ROOT,base.EXECUTION,base.space
    base.ROOT,base.EXECUTION,base.space = OUTPUT,EXECUTION,budget
    try:
        with base.guarded() as guard:
            yield guard
    finally:
        base.ROOT,base.EXECUTION,base.space = old


def run():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .temporal_spec import MODEL
    OUTPUT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    source_hash = sha_file(__file__)
    budget(8<<20)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=OUTPUT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,OUTPUT,MODEL)
            monitor.extra_mounts.append((str(FONT),str(FONT),True))
            (EXECUTION/'mplconfig').mkdir(exist_ok=True)
            argv = ['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                'OPENBLAS_NUM_THREADS=1','MPLCONFIGDIR='+str(EXECUTION/'mplconfig'),
                'python3','-m','moe_am.temporal_replot','--worker']
            while True:
                try:
                    attempt = run_cpu_container(monitor,argv,label='temporal-style-v2')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if sha_file(__file__)!=source_hash:
        raise ValueError('Presentation code changed during rendering')
    atomic_json(OUTPUT/'release.json',{'passed':True,'at':now(),'attempt':str(attempt),
        'publication_sha256':sha_file(OUTPUT/'publication.json'),'source_sha256':source_hash})
    print(OUTPUT,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        run()
