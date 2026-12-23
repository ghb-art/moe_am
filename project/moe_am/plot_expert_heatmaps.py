"""Plot audited same-token adjacent-layer expert matrices for the completed campaign."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .joint_spec import DEFAULT_RUN, RESULTS_ROOT

DATASETS = ('c4', 'gsm8k', 'mbpp')
MODELS = ('deepseek', 'qwen3')
LAYERS = {'deepseek': (3, 20), 'qwen3': (3, 30)}
NAMES = {'deepseek': 'DeepSeek-V2-Lite', 'qwen3': 'Qwen3-30B-A3B'}


def load_panels(root, lease):
    import numpy as np
    panels, sources = {}, {}
    for dataset in DATASETS:
        for model in MODELS:
            base = root / dataset / model
            panel = read_json(base / 'complete.json')
            analysis = read_json(base / 'routing_analysis' / 'complete.json')
            if (panel.get('passed') is not True or panel.get('dataset') != dataset
                    or panel.get('model_key') != model or panel.get('request_count') != 64
                    or analysis.get('passed') is not True or analysis.get('actual_checkpoint_run') is not True
                    or panel.get('phase_complete_sha256', {}).get('routing_analysis') != sha_file(base / 'routing_analysis' / 'complete.json')):
                raise ValueError('Incomplete or mismatched audited panel: ' + str(base))
            for layer in LAYERS[model]:
                check_lease(lease)
                name = f'L{layer:02d}_to_L{layer+1:02d}_matrices.npz'
                path = base / 'routing_analysis' / name
                actual = sha_file(path)
                if analysis.get('output_sha256', {}).get(name) != actual:
                    raise ValueError('Source matrix hash mismatch: ' + str(path))
                sources[str(path)] = actual
                with np.load(path, allow_pickle=False) as values:
                    probability = values['all__original_all__probability'].copy()
                    difference = values['all__original_all__delta_heat'].copy()
                    covered = values['all__original_all__covered'].astype(bool)
                    source_requests = values['all__original_all__source_requests'].copy()
                    source_tokens = values['all__original_all__source_tokens'].copy()
                size, target_k = (64, 6) if model == 'deepseek' else (128, 8)
                if probability.shape != (size,size) or difference.shape != probability.shape or covered.shape != (size,):
                    raise ValueError('Native expert matrix shape differs from fixed checkpoint')
                if (not np.isfinite(probability[covered]).all() or not np.isfinite(difference[covered]).all()
                        or ((probability[covered] < 0) | (probability[covered] > 1)).any()
                        or not np.allclose(probability[covered].sum(axis=1),target_k,atol=1e-10)):
                    raise ValueError('Covered probability rows do not satisfy native Top-K contract')
                if not np.array_equal(covered,(source_requests >= 16) & (source_tokens >= 64)):
                    raise ValueError('Coverage mask differs from the registered thresholds')
                probability[~covered,:] = np.nan
                difference[~covered,:] = np.nan
                panels[(dataset,model,layer)] = dict(probability=probability,difference=difference,
                    covered_rows=int(covered.sum()),source_rows=size,source_path=str(path),source_sha256=actual)
    return panels, sources


def save_figure(fig, output, stem, lease):
    for ext in ('png','pdf'):
        check_lease(lease)
        temporary = output / (stem + '.' + ext + '.tmp')
        fig.savefig(temporary, format=ext, dpi=180)
        temporary.replace(output / (stem + '.' + ext))


def render(root, output, lease):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from .joint_pipeline import global_budget

    root, output = Path(root).resolve(), Path(output).resolve()
    if root != DEFAULT_RUN.resolve() or output.parent != root or output.name in (*DATASETS, 'prompts', 'jobs'):
        raise ValueError('Heatmap output must be a distinct directory in the verified joint run')
    check_lease(lease)
    if read_json(root / 'complete.json').get('passed') is not True:
        raise ValueError('Complete all datasets before creating this comparison')
    global_budget(64 << 20)
    output.mkdir(parents=True, exist_ok=True)
    panels,sources = load_panels(root,lease)
    delta_limit = max(float(np.nanmax(np.abs(p['difference']))) for p in panels.values()
                      if np.isfinite(p['difference']).any())
    if not delta_limit > 0:
        delta_limit = 1.
    probability_cmap = plt.get_cmap('Reds_r').copy(); probability_cmap.set_bad('#bdbdbd')
    delta_cmap = plt.get_cmap('RdBu_r').copy(); delta_cmap.set_bad('#bdbdbd')
    prob_norm = Normalize(vmin=0.,vmax=1.)
    delta_norm = TwoSlopeNorm(vmin=-delta_limit,vcenter=0.,vmax=delta_limit)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    outputs=[]

    def draw(ax, dataset, model, layer, measure):
        data=panels[(dataset,model,layer)][measure]
        image=ax.imshow(np.ma.masked_invalid(data),origin='upper',interpolation='nearest',aspect='equal',
                        cmap=probability_cmap if measure=='probability' else delta_cmap,
                        norm=prob_norm if measure=='probability' else delta_norm)
        size=data.shape[0]
        ticks=np.arange(0,size,max(1,size//4))
        ax.set_xticks(ticks);ax.set_yticks(ticks)
        ax.set_xlabel(f'Target expert ID (layer {layer+1})')
        ax.set_ylabel(f'Source expert ID (layer {layer})')
        ax.set_title(f'{NAMES[model]}: layer {layer} → {layer+1}')
        return image

    for dataset in DATASETS:
        check_lease(lease)
        fig,axes=plt.subplots(2,2,figsize=(11.5,10),layout='constrained')
        for row,model in enumerate(MODELS):
            for col,layer in enumerate(LAYERS[model]):
                im=draw(axes[row,col],dataset,model,layer,'probability')
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.82,label='P(target expert selected | source expert selected)')
        fig.suptitle(f'{dataset.upper()} — adjacent-layer expert choices\n64 requests; request-equal; grey = low coverage',fontsize=14)
        stem=dataset+'_model_comparison';save_figure(fig,output,stem,lease);plt.close(fig);outputs.append(stem)
        for model in MODELS:
            check_lease(lease)
            fig,axes=plt.subplots(2,2,figsize=(11.5,10),layout='constrained')
            for col,layer in enumerate(LAYERS[model]):
                p=draw(axes[0,col],dataset,model,layer,'probability')
                d=draw(axes[1,col],dataset,model,layer,'difference')
            fig.colorbar(p,ax=axes[0,:].tolist(),shrink=.85,label='Conditional selection probability')
            fig.colorbar(d,ax=axes[1,:].tolist(),shrink=.85,label='Conditional probability − matched target popularity')
            fig.suptitle(f'{dataset.upper()} — {NAMES[model]}\n64 requests; request-equal; grey = low coverage',fontsize=14)
            stem=dataset+'_'+model+'_heatmap';save_figure(fig,output,stem,lease);plt.close(fig);outputs.append(stem)
        global_budget()

    index=['# 相邻层专家选择热力图','','三个任务各有一张两模型条件概率对比图，',
           '另有六张数据集与模型分别展示的图；每张上排为条件概率，下排为减去匹配目标热度后的差值。','',
           '横轴为目标层专家ID，纵轴为来源层专家ID；同数字ID在不同层代表不同专家。',
           '使用完整64请求的请求等权统计；灰色为源专家覆盖不足16请求或64次激活。',
           '每行条件概率之和为目标Top-K（DeepSeek为6、Qwen3为8），并非1。',
           '差值反映条件关联，不证明因果或预测效果。所有差值图共用同一色阶。','',
           '预先固定示例层对：两模型都展示3→4；DeepSeek还展示20→21，Qwen3还展示30→31。',
           '其余物理相邻层的原图和独立确认结果见各模型的完整报告。','']
    for dataset in DATASETS:
        index += [f'## {dataset.upper()}','',f'- [两模型条件概率对比]({dataset}_model_comparison.png)']
        for model in MODELS:
            index += [f'- [{NAMES[model]} 条件概率与热度差]({dataset}_{model}_heatmap.png)',
                      f'- [{NAMES[model]} 所有层的统计和图](../{dataset}/{model}/routing_analysis/report_zh.md)']
        index += ['']
    (output/'index.md').write_text('\n'.join(index),encoding='utf-8')
    inventory={stem+'.'+ext:sha_file(output/(stem+'.'+ext)) for stem in outputs for ext in ('png','pdf')}
    inventory['index.md']=sha_file(output/'index.md')
    metadata={'passed':True,'created_at':now(),'datasets':list(DATASETS),'models':list(MODELS),
              'layers':LAYERS,'request_count_per_dataset':64,'aggregation':'request_equal',
              'source_variant':'all__original_all','coverage_min_requests':16,'coverage_min_tokens':64,
              'probability_color_limits':[0.,1.],'delta_color_limits':[-delta_limit,delta_limit],
              'panels':{f'{d}/{m}/{l}->{l+1}':{k:v for k,v in p.items() if k not in ('probability','difference')}
                        for (d,m,l),p in panels.items()},'source_sha256':sources,'output_sha256':inventory,
              'predictive_or_causal_claim':False}
    check_lease(lease);global_budget();atomic_json(output/'complete.json',metadata)
    print(json.dumps({'passed':True,'output_dir':str(output),'figures':len(outputs),
                      'source_matrices':len(sources),'delta_limit':delta_limit}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_RUN/'expert_heatmaps_20261030')
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path')
    args=parser.parse_args()
    if args.worker:
        if not args.lease_path:raise ValueError('Worker requires a live private lease')
        try:render(args.run_root,args.output_dir,args.lease_path)
        except BusinessBusy:raise SystemExit(75)
    else:
        from .guard import retry_container
        from .joint_guard import Monitor
        with Monitor() as monitor:
            retry_container(monitor,['python','-m','moe_am.plot_expert_heatmaps','--worker',
                '--run-root',str(args.run_root),'--output-dir',str(args.output_dir),
                '--lease-path',str(monitor.path)],label='completed-expert-heatmaps')


if __name__=='__main__':main()
