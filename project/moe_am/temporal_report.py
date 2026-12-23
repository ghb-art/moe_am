"""Three fixed-layout figures for the sealed raw-branch temporal analysis."""
from pathlib import Path
import csv
import copy

from .common import atomic_json, now, read_json, sha_file
from . import temporal_spec as spec
from .temporal_stats import BRANCHES, REASONS, STEPS, plain, write_csv

FONT_CANDIDATES=(
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
)
BRANCH_LABELS={'attention':'Attention 分支 a','moe':'MoE 分支 m'}


def choose_font(font=None):
    """Use an existing mounted font; never fetch an external font."""
    candidates=(str(font),) if font is not None else FONT_CANDIDATES
    for candidate in candidates:
        path=Path(candidate)
        if path.is_file():return path
    raise FileNotFoundError('No readable Chinese font; pass font= with an existing local font path')


def checked_analysis(root):
    """The report can only consume an intact complete analysis, never partial CSVs."""
    root=Path(root);seal=read_json(root/'analysis_complete.json');tables=root/'tables'
    if seal.get('passed') is not True:raise ValueError('Temporal analysis has no accepted completion receipt')
    required=('analysis.json','arrays.npz','example.npz','curves.csv','source_manifest.csv',
              'common_support.csv','all_legal_summary.csv','all_legal_pairs.csv.gz',
              'request_curves.csv','heatmap_cells.csv')
    for name in required:
        expected=seal.get('outputs',{}).get(name)
        if not expected or sha_file(tables/name)!=expected:raise ValueError('Analysis output SHA differs: '+name)
    analysis=read_json(tables/'analysis.json')
    if (analysis.get('passed') is not True or analysis.get('model_key')!='deepseek'
            or analysis.get('model_revision')!=spec.REVISION or analysis.get('requests')!=100
            or analysis.get('layers')!=list(spec.LAYERS) or analysis.get('lags')!=list(spec.LAGS)
            or analysis.get('panels')!=list(spec.PANELS) or analysis.get('branches')!=list(BRANCHES)
            or analysis.get('identity')!=seal.get('identity')):
        raise ValueError('Temporal scientific scope differs from the sealed configuration')
    return analysis,seal


def checked_plot_data(root,analysis):
    """Assert masking and coverage instead of making missing observations look like zero."""
    import numpy as np
    root=Path(root);tables=root/'tables'
    with np.load(tables/'arrays.npz',allow_pickle=False) as archive:
        heat=np.array(archive['heatmap_mean'],copy=True)
        counts=np.array(archive['heatmap_valid_requests'],copy=True)
        reasons=np.array(archive['heatmap_reason_counts'],copy=True)
        common=np.array(archive['common_counts'],copy=True)
        resamples=np.array(archive['bootstrap_request_indices'],copy=True)
    shape=(len(BRANCHES),len(spec.LAYERS),len(spec.LAGS),STEPS)
    if (heat.shape!=shape or counts.shape!=shape or reasons.shape!=(*shape,len(REASONS))
            or common.shape!=(100,len(BRANCHES),len(spec.LAYERS)) or resamples.shape!=(2000,100)):
        raise ValueError('Unexpected sealed temporal grid shape')
    if ((counts<0).any() or (counts>100).any() or (common<0).any() or (common>31).any()
            or (reasons<0).any() or not (reasons.sum(axis=-1)==100).all()
            or not (reasons[...,0]==counts).all()
            or (resamples<0).any() or (resamples>=100).any()):
        raise ValueError('Coverage or shared bootstrap coordinates are invalid')
    if not np.array_equal(np.isfinite(heat),counts>0):raise ValueError('Missing heatmap cells were filled or lost')
    for ki,lag in enumerate(spec.LAGS):
        if np.isfinite(heat[:,:,ki,:lag+1]).any() or counts[:,:,ki,:lag+1].any():
            raise ValueError('Initial decode or unavailable lag endpoint was included in the heatmap')
    with np.load(tables/'example.npz',allow_pickle=False) as archive:
        steps=np.array(archive['decode_steps'],copy=True)
        matrices={}
        sample=analysis.get('sample')
        if sample is None:
            if len(steps):raise ValueError('Sample coordinates exist without a fixed sample identity')
        else:
            if steps.tolist()!=sample['decode_steps']:raise ValueError('Example request coordinates changed')
            if len(steps)>1 and (np.diff(steps)<=0).any():raise ValueError('Example decode positions were renumbered')
            for branch in BRANCHES:
                for layer in spec.PANELS:
                    name=f'{branch}_{layer}';matrix=np.array(archive[name],copy=True)
                    if matrix.shape!=(len(steps),len(steps)):raise ValueError('Example matrix shape differs')
                    if np.isfinite(np.diag(matrix)).any():raise ValueError('Example diagonal must stay white')
                    initial=np.flatnonzero(steps==0)
                    if len(initial) and (np.isfinite(matrix[initial,:]).any() or np.isfinite(matrix[:,initial]).any()):
                        raise ValueError('Example first decode row/column must stay white')
                    if not np.allclose(matrix,matrix.T,rtol=0,atol=1e-12,equal_nan=True):
                        raise ValueError('Same-request example cosine matrix is not symmetric')
                    matrices[name]=matrix
    return {'heatmap':heat,'counts':counts,'reason_counts':reasons,'common_counts':common,
            'sample_steps':steps,'sample_matrices':matrices}


def read_curve_rows(root):
    rows=[]
    with (Path(root)/'tables'/'curves.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            row=dict(row);row['lag']=int(row['lag'])
            row['layer']=int(row['layer']) if row['layer'] else None
            for field in ('mean_cosine','ci_low','ci_high'):
                row[field]=float(row[field]) if row[field] else None
            row['valid_requests']=int(row['valid_requests'])
            rows.append(row)
    expected={(scope,branch,layer,lag) for branch in BRANCHES for lag in spec.LAGS
        for scope,layer in [('all_layers',None),*(('physical_layer',l) for l in spec.LAYERS)]}
    if len(rows)!=len(expected) or {(row['scope'],row['branch'],row['layer'],row['lag']) for row in rows}!=expected:
        raise ValueError('Main common-current-position curve is incomplete')
    return rows


def curve_findings(curve_rows):
    """Describe the frozen estimates without selecting a new analysis population."""
    findings=[]
    for branch in BRANCHES:
        by_layer={layer:sorted((r for r in curve_rows if r['branch']==branch and
            r['scope']==('all_layers' if layer is None else 'physical_layer') and r['layer']==layer),
            key=lambda r:r['lag']) for layer in (None,*spec.LAYERS)}
        lag1=[];changes=[];scopes=[]
        for layer,rows in by_layer.items():
            vals={r['lag']:r['mean_cosine'] for r in rows}
            first,last=vals[spec.LAGS[0]],vals[spec.LAGS[-1]]
            delta=None if first is None or last is None else last-first
            rises=[]
            for a,b in zip(spec.LAGS,spec.LAGS[1:]):
                if vals[a] is not None and vals[b] is not None and vals[b]>vals[a]:
                    rises.append({'from_lag':a,'to_lag':b,'delta':vals[b]-vals[a]})
            scopes.append({'layer':layer,'lag1':first,'lag32':last,'lag32_minus_lag1':delta,
                'mean_increase_segments':rises})
            if layer is not None and first is not None:lag1.append((first,layer))
            if layer is not None and delta is not None:changes.append((abs(delta),layer,delta))
        lag1.sort(key=lambda x:(-x[0],x[1]));changes.sort(key=lambda x:(-x[0],x[1]))
        findings.append({'branch':branch,'scopes':scopes,
            'highest_lag1_layers':[{'layer':layer,'lag1':value} for value,layer in lag1[:3]],
            'largest_endpoint_change_layers':[{'layer':layer,'absolute_change':size,
                'lag32_minus_lag1':delta} for size,layer,delta in changes[:3]]})
    return findings


def write_example_csv(path,analysis,data):
    sample=analysis.get('sample');steps=data['sample_steps']
    def rows():
        if sample is None:return
        for branch in BRANCHES:
            for layer in spec.PANELS:
                matrix=data['sample_matrices'][f'{branch}_{layer}']
                for i,current in enumerate(steps):
                    for j,previous in enumerate(steps):
                        value=plain(matrix[i,j])
                        reason=('initial_decode' if int(current)==0 or int(previous)==0 else
                            'diagonal' if i==j else 'invalid_vector_or_nonfinite_cosine' if value is None else 'valid')
                        yield {'request_id':sample['request_id'],'branch':branch,'layer':layer,
                            'current_decode':int(current),'previous_decode':int(previous),
                            'cosine':value,'mask_reason':reason}
    write_csv(path,['request_id','branch','layer','current_decode','previous_decode','cosine','mask_reason'],rows())


def example_findings(analysis,data):
    """Distant values belong to one fixed example, not the population estimate."""
    import numpy as np
    steps=data['sample_steps'];sample=analysis.get('sample');rows=[]
    if sample is None:return rows
    distance=steps[:,None]-steps[None,:]
    for branch in BRANCHES:
        for layer in spec.PANELS:
            matrix=data['sample_matrices'][f'{branch}_{layer}']
            valid=np.isfinite(matrix)&(distance>=max(spec.LAGS))
            locations=np.argwhere(valid)
            if len(locations):
                best=max(locations.tolist(),key=lambda p:(float(matrix[tuple(p)]),-int(steps[p[0]]),-int(steps[p[1]])))
                current,previous=map(int,best)
                rows.append({'request_id':sample['request_id'],'branch':branch,'layer':layer,
                    'minimum_lag':max(spec.LAGS),'valid_pairs':int(valid.sum()),
                    'largest_cosine':float(matrix[current,previous]),
                    'current_decode':int(steps[current]),'previous_decode':int(steps[previous])})
            else:
                rows.append({'request_id':sample['request_id'],'branch':branch,'layer':layer,
                    'minimum_lag':max(spec.LAGS),'valid_pairs':0,'largest_cosine':None,
                    'current_decode':None,'previous_decode':None})
    return rows


def findings_text(findings,examples):
    lines=['', '实测曲线的变化：', '']
    for item in findings:
        branch=BRANCH_LABELS[item['branch']]
        for row in item['scopes']:
            if row['layer'] is not None and row['layer'] not in spec.PANELS:continue
            name='全层' if row['layer'] is None else f"第 {row['layer']} 层"
            delta=row['lag32_minus_lag1']
            if delta is None:
                lines.append(f'- {branch}，{name}：lag 1／32 缺少有效共同样本，端点变化未定义。');continue
            direction='上升' if delta>0 else '下降' if delta<0 else '不变'
            line=f'- {branch}，{name}：lag 1={row["lag1"]:.4f}，lag 32={row["lag32"]:.4f}，差值 {delta:+.4f}（{direction}）。'
            rises=row['mean_increase_segments']
            if rises:
                line+=' 均值未保持单调下降，上升区间为 '+ '、'.join(
                    f"{x['from_lag']}→{x['to_lag']}（{x['delta']:+.4f}）" for x in rises)+'；这是点估计变化，不代表显著反弹。'
            else:line+=' 在有效的相邻间隔之间没有观察到均值上升段。'
            lines.append(line)
        best=item['highest_lag1_layers'];change=item['largest_endpoint_change_layers']
        if best:
            lines.append(f'- {branch} 的短程连续性（以 lag 1 均值定义）最高层：'+
                '、'.join(f"第 {x['layer']} 层（{x['lag1']:.4f}）" for x in best)+'。')
        if change:
            lines.append(f'- {branch} 的端点变化绝对值 |lag 32−lag 1| 最大层：'+
                '、'.join(f"第 {x['layer']} 层（差值 {x['lag32_minus_lag1']:+.4f}）" for x in change)+'。')
        if not best:lines.append(f'- {branch} 没有可用于层间连续性排名的共同样本。')
    lines.extend(['','固定示例的远距离关系（仅该请求，不作总体结论）：',''])
    for row in examples:
        label=f"{BRANCH_LABELS[row['branch']]}，第 {row['layer']} 层"
        if row['largest_cosine'] is None:
            lines.append(f"- {label}：实际轨迹中没有间距至少 {row['minimum_lag']} 的有效配对。")
        else:
            lines.append(f"- {label}：间距至少 {row['minimum_lag']} 的 {row['valid_pairs']} 个有效配对中，最高余弦为 {row['largest_cosine']:.4f}，位置 {row['previous_decode']} 与 {row['current_decode']}。这只定位示例中的相似输出，不据此断言普遍存在远距离复现。")
    if not examples:lines.append('- 没有有效固定示例，未进行示例远距离描述。')
    return lines


def _save(fig,path,plt):
    paths=[]
    for suffix in ('.png','.pdf'):
        target=Path(path).with_suffix(suffix)
        partial=target.with_suffix(target.suffix+'.partial')
        fig.savefig(partial,format=suffix[1:],dpi=180,bbox_inches='tight')
        partial.replace(target);paths.append(target)
    plt.close(fig)
    return paths


def draw_figures(output_dir,analysis,data,curve_rows,font_path):
    """Exactly 6x2, 2x3 and 1x2. Display bounds never alter saved statistics."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize
    font_manager.fontManager.addfont(str(font_path));font=font_manager.FontProperties(fname=str(font_path))
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42})
    cmap=copy.copy(plt.get_cmap('viridis'));cmap.set_bad('white')
    norm=Normalize(vmin=-1,vmax=1,clip=True)
    out=Path(output_dir);paths=[]

    fig,axes=plt.subplots(6,2,figsize=(12,20),squeeze=False,constrained_layout=True)
    image=None
    for ki,lag in enumerate(spec.LAGS):
        for bi,branch in enumerate(BRANCHES):
            ax=axes[ki,bi]
            values=np.ma.masked_invalid(data['heatmap'][bi,:,ki,:])
            image=ax.imshow(values,aspect='auto',interpolation='nearest',cmap=cmap,norm=norm,
                extent=(-.5,STEPS-.5,spec.LAYERS[-1]+.5,spec.LAYERS[0]-.5))
            ax.set_title(f'{BRANCH_LABELS[branch]}：间隔 k={lag}',fontproperties=font)
            ax.set_xlabel('当前 decode 位置 t',fontproperties=font);ax.set_ylabel('物理层编号',fontproperties=font)
            ax.set_xticks([0,16,32,48,63]);ax.set_yticks([1,2,6,12,18,25,26])
    fig.colorbar(image,ax=axes.ravel().tolist(),fraction=.018,pad=.02,label='有符号余弦相似度')
    fig.suptitle('DeepSeek-V2-Lite / GSM8K / 100 请求\n各位置的时间相似性：同请求配对，请求等权；白色为无效或无样本',fontproperties=font,fontsize=14)
    paths.extend(_save(fig,out/'temporal_heatmaps',plt))

    fig,axes=plt.subplots(2,3,figsize=(14,8),squeeze=False,constrained_layout=True)
    image=None;steps=data['sample_steps'];d=len(steps)
    for bi,branch in enumerate(BRANCHES):
        for ci,layer in enumerate(spec.PANELS):
            ax=axes[bi,ci]
            matrix=data['sample_matrices'].get(f'{branch}_{layer}')
            if matrix is None or not d:
                values=np.ma.masked_all((1,1));image=ax.imshow(values,cmap=cmap,norm=norm)
                ax.text(.5,.5,'没有可展示的有效请求',transform=ax.transAxes,ha='center',fontproperties=font)
                ax.set_xticks([]);ax.set_yticks([])
            else:
                image=ax.imshow(np.ma.masked_invalid(matrix),cmap=cmap,norm=norm,interpolation='nearest',aspect='equal')
                tick_rows=np.unique(np.linspace(0,d-1,min(d,5)).round().astype(int))
                ax.set_xticks(tick_rows,[str(int(steps[x])) for x in tick_rows])
                ax.set_yticks(tick_rows,[str(int(steps[x])) for x in tick_rows])
                if not np.isfinite(matrix).any():
                    ax.text(.5,.5,'该自然短轨迹没有有效非对角配对',transform=ax.transAxes,ha='center',fontproperties=font)
            ax.set_title(f'{BRANCH_LABELS[branch]}，第 {layer} 层',fontproperties=font)
            ax.set_xlabel('decode 位置',fontproperties=font);ax.set_ylabel('decode 位置',fontproperties=font)
    fig.colorbar(image,ax=axes.ravel().tolist(),fraction=.022,pad=.02,label='有符号余弦相似度')
    sample=analysis.get('sample');rid=sample['request_id'] if sample else '无'
    fig.suptitle(f'DeepSeek-V2-Lite / GSM8K / 100 请求中的固定示例\n请求 {rid}：Token × Token；首 decode 与对角线留白',fontproperties=font,fontsize=13)
    paths.extend(_save(fig,out/'example_token_matrices',plt))

    fig,axes=plt.subplots(1,2,figsize=(12,4.6),squeeze=False,constrained_layout=True)
    for bi,branch in enumerate(BRANCHES):
        ax=axes[0,bi]
        for layer,color in zip((None,*spec.PANELS),('#222222','#126a9b','#d77914','#138765')):
            scope='all_layers' if layer is None else 'physical_layer'
            rows=sorted((x for x in curve_rows if x['branch']==branch and x['scope']==scope
                and x['layer']==layer),key=lambda x:x['lag'])
            xs=[x['lag'] for x in rows]
            ys=np.asarray([np.nan if x['mean_cosine'] is None else x['mean_cosine'] for x in rows])
            lo=np.asarray([np.nan if x['ci_low'] is None else x['ci_low'] for x in rows])
            hi=np.asarray([np.nan if x['ci_high'] is None else x['ci_high'] for x in rows])
            label='全层等权' if layer is None else f'第 {layer} 层'
            ax.plot(xs,ys,'o-',color=color,label=label)
            ax.fill_between(xs,lo,hi,color=color,alpha=.13)
        # An all-NA curve has no positive data-derived bounds for the log locator.
        ax.set_xlim(min(spec.LAGS)*.9,max(spec.LAGS)*1.1)
        ax.set_xscale('log',base=2);ax.set_xticks(spec.LAGS,[str(k) for k in spec.LAGS]);ax.set_ylim(-1,1)
        ax.axhline(0,color='.65',linewidth=.6);ax.grid(alpha=.2)
        ax.set_title(BRANCH_LABELS[branch],fontproperties=font);ax.set_xlabel('Token 间隔 k',fontproperties=font)
        ax.set_ylabel('共同当前位置上的有符号余弦',fontproperties=font)
        ax.legend(prop=font,loc='best',fontsize=8)
    fig.suptitle('DeepSeek-V2-Lite / GSM8K / 100 请求\n主曲线：同一组共同当前位置，阴影为请求 bootstrap 95% 区间',fontproperties=font,fontsize=13)
    paths.extend(_save(fig,out/'common_position_curves',plt))
    return paths


def _fmt(value):
    return '未定义（没有有效样本）' if value is None else f'{float(value):.4f}'


def report(output_dir,font=None):
    root=Path(output_dir);analysis,_seal=checked_analysis(root)
    spec.budget(32<<20)
    data=checked_plot_data(root,analysis);curves=read_curve_rows(root);font_path=choose_font(font)
    out=root/'report';out.mkdir(parents=True,exist_ok=True)
    figures=draw_figures(out,analysis,data,curves,font_path)
    write_example_csv(out/'example_token_matrices.csv',analysis,data)
    findings=curve_findings(curves);examples=example_findings(analysis,data)
    origins={}
    for origin in analysis['request_origins']:origins[origin]=origins.get(origin,0)+1
    reason_counts=data['reason_counts'].sum(axis=(0,1,2,3)).tolist()
    summary={'passed':True,'model_key':'deepseek','model_revision':spec.REVISION,'requests':100,
        'decode_steps_total':analysis['decode_steps_total'],'origins':origins,'layers':list(spec.LAYERS),
        'lags':list(spec.LAGS),'panels':list(spec.PANELS),'curves':curves,'sample':analysis.get('sample'),
        'curve_findings':findings,'fixed_example_findings':examples,
        'missing_reason_grid_counts':dict(zip(REASONS,reason_counts)),
        'valid_common_request_layers':analysis['valid_common_request_layers'],
        'no_common_request_layers':analysis['no_common_request_layers'],'gapped_requests':analysis['gapped_requests'],
        'cosine_roundoff_overshoot_count':analysis['cosine_roundoff_overshoot_count'],
        'analysis_sha256':sha_file(root/'tables'/'analysis.json'),'analysis_complete_sha256':sha_file(root/'analysis_complete.json'),
        'identity':analysis.get('identity'),'font_path':str(font_path),'font_sha256':sha_file(font_path),'at':now()}
    atomic_json(out/'summary.json',summary)
    lines=[
        '# DeepSeek 原始分支输出的时间关系',
        '',
        f"固定 DeepSeek-V2-Lite revision `{spec.REVISION}`；共 100 个请求、{analysis['decode_steps_total']} 次真实单 Token decode。来源分布："+
        '；'.join(f'{name} {count} 条' for name,count in sorted(origins.items()))+'。',
        '',
        '分析直接读取原生 BF16 的 attention 输出 a 与完整 MoE 输出 m，转换为 FP32 后以 FP64 计算点积、范数和归约；未读取量化历史。物理层 1–26 分别分析，第 0 层 dense FFN 排除。',
        '',
        '每个配对都来自同一请求、同一分支、同一物理层的实际 decode 位置 t 与 t−k；两端均排除 decode 0。保留符号，不以绝对值或截断值替代原始统计。零范数、非有限值、缺失位置分别计数；缺失结果保留为空。',
        '',
        '三幅图的口径：',
        '',
        '- 6×2 热力图：每个固定当前位置、层和间隔内，对有效请求等权。每个间隔最前 k+1 个位置留白；白色表示无效或没有样本，有效余弦 0 使用色图中的对应颜色。',
        '- 2×3 示例图：按请求 ID 排序固定首个字段完整且 D>0 的请求，不按相似度或轨迹长度挑选；第 2／12／25 层展示 Token×Token 关系。首 decode 整行整列及对角线均留白。自然短轨迹不会被替换。',
        '- 1×2 主曲线：各分支分别展示第 2／12／25 层及全层四条曲线。每请求、分支、层先取所有六个间隔共同有效的当前位置，再平均 Token；先在请求内对有效层等权，再跨请求等权。完整 D=64 时共同位置为 33–63，共 31 个。2000 次整请求重采样使用同一组索引覆盖全部分支、层和间隔，保留相关结构。',
        '',
        '热力图与主曲线采用不同的有效位置集合，不能直接把两者的数值差异归因于输出机制。各间隔全部合法配对和未采用共同位置限制的副表保存在 `tables/all_legal_pairs.csv.gz` 与 `tables/all_legal_summary.csv`。',
        '',
        '图 2 的逐格数值保存为 `report/example_token_matrices.csv`，空余弦保持空字段，`mask_reason` 区分首 decode、对角线与无效向量／余弦。',
        '',
        '| 分支 | 层范围 | 间隔 k | 请求等权余弦 | 请求 bootstrap 95% 区间 | 有效请求数 |',
        '|---|---|---:|---:|---|---:|',
    ]
    for row in curves:
        if row['layer'] is not None and row['layer'] not in spec.PANELS:continue
        interval='未定义' if row['ci_low'] is None else f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
        layer='全层' if row['layer'] is None else str(row['layer'])
        lines.append(f"| {BRANCH_LABELS[row['branch']]} | {layer} | {row['lag']} | {_fmt(row['mean_cosine'])} | {interval} | {row['valid_requests']} |")
    lines.extend(findings_text(findings,examples))
    lines.extend([
        '',
        f"共同位置有数据的请求×分支×层单元：{analysis['valid_common_request_layers']}；没有共同位置的单元：{analysis['no_common_request_layers']}；实际 decode 存在间断的请求：{analysis['gapped_requests']}。未将无效请求补成 0。",
        '',
        '缺失原因按预设 64 位置网格、分支、层、间隔完整计数，见 `summary.json` 与 `tables/heatmap_cells.csv`。这些网格计数不是独立样本数；文档统计上的独立单位仍是请求。浮点归约导致的极小越界仅记录，图像色标固定为 [−1,1]，原始数值不修改。',
        '',
        '这些结果只描述本批真实输出的时间关系。单请求图仅作展示；高相似度不等于已验证可预测性、因果关系或推理加速。',
        '',
        f"本地中文字体：`{font_path}`。原始文件、数据版本和 SHA 见 `tables/source_manifest.csv`、`tables/analysis.json` 与 `analysis_complete.json`。",
    ])
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    outputs=[*figures,out/'example_token_matrices.csv',out/'summary.json',out/'summary.md']
    publication={'passed':True,'identity':analysis.get('identity'),'analysis_complete_sha256':sha_file(root/'analysis_complete.json'),
        'source_sha256':sha_file(Path(__file__)),'outputs':{p.name:sha_file(p) for p in outputs},
        'figure_layouts':[[6,2],[2,3],[1,2]],'font_path':str(font_path),'font_sha256':sha_file(font_path),'at':now()}
    atomic_json(out/'publication.json',publication)
    return publication
