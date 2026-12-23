"""Audited adjacent-layer conditional expert choices, without model inference."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .joint_spec import ADDITIONAL_ROUTING_LIMIT, MODELS
from .routing_metrics import (aggregate_requests, apply_panel_by, confirm_candidates,
    coverage_mask, request_record, select_candidates, validate_topk)

PROTOCOL = 'native-routing-conditional-request-split-v1'
THRESHOLDS = {'all': (16, 64), 'discovery': (8, 32), 'confirmation': (8, 32)}


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def safe_chunk(root, name):
    relative = Path(name)
    path = root / relative
    if relative.is_absolute() or not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError('Routing chunk path escapes its committed collection')
    return path


def budget(path, budget_root, additional=0):
    if shutil.disk_usage(path).free < (20 << 30)+additional:
        raise RuntimeError('Global disk reserve reached')
    used = sum(p.stat().st_size for p in budget_root.rglob('*') if p.is_file()) if budget_root.exists() else 0
    if used+additional > 12 << 30:
        raise RuntimeError('Retained old plus new results exceed global12GiB budget')


def routing_analysis_budget(run_root, stage=None, additional=0, limit=ADDITIONAL_ROUTING_LIMIT):
    """Bound all model/task routing summaries in this replacement campaign."""
    used=0
    for directory in Path(run_root).glob('*/*/routing_analysis'):
        used+=sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
    if stage is not None:
        used+=sum(p.stat().st_size for p in Path(stage).rglob('*') if p.is_file())
    if used+additional>limit:
        raise RuntimeError('Additional routing analyses exceed the shared2GiB limit')
    return used


def safe_output(collection, output):
    collection, output = Path(collection).resolve(), Path(output).resolve()
    protected=[collection,Path('/opt/moe/project/models').resolve()]
    protected.extend(Path(v['path']).resolve() for v in MODELS.values())
    if any(source.is_relative_to(output) or output.is_relative_to(source) for source in protected):
        raise ValueError('Routing analysis output overlaps collection/model storage')
    if output.exists() and any(output.iterdir()) and not (output/'complete.json').is_file():
        raise ValueError('Use an empty or completed dedicated routing analysis directory')
    if (output/'complete.json').exists():
        old = read_json(output/'complete.json')
        if old.get('protocol') != PROTOCOL:
            raise ValueError('Existing output belongs to another analysis')
        allowed = set(old.get('output_sha256', {})) | {'complete.json'}
        if any(Path(n).name != n for n in allowed) or any(p.name not in allowed or not p.is_file() for p in output.iterdir()):
            raise ValueError('Untracked or unsafe output inventory')
    return collection, output


def validate_panel(collection, split_path, seed, lease_path):
    check_lease(lease_path)
    complete = read_json(collection/'complete.json')
    metadata = read_json(collection/'metadata.json')
    if (complete.get('passed') is not True or complete.get('mode') != 'collect'
            or complete.get('actual_official_checkpoint') is not True
            or complete.get('actual_CUDA') is not True or complete.get('engineering_fixture')
            or complete.get('native_router_expert_arguments_equal') is not True
            or not complete.get('identity')):
        raise ValueError('Only a completed real official CUDA joint collection is accepted')
    dataset, model = complete['dataset'], complete['model_key']
    if (metadata['dataset'] != dataset or metadata['model_key'] != model
            or metadata.get('identity')!=complete['identity']):
        raise ValueError('Collection and metadata identities differ')
    registry = {'deepseek':(27,range(1,27),64,6),'qwen3':(48,range(48),128,8)}
    if model not in registry:
        raise ValueError('Unrequested routing model; legacy Qwen3.5 is read-only history')
    expected=MODELS[model]
    binding=complete['identity'].get('binding',{})
    proof=metadata.get('official_asset_verification',{})
    if (metadata.get('revision')!=expected['revision'] or binding.get('revision')!=expected['revision']
            or proof.get('repo')!=expected['repo'] or proof.get('revision')!=expected['revision']
            or binding.get('official_asset_verification')!=proof):
        raise ValueError('Joint routing identity differs from the pinned official repository/revision')
    layer_count,route_layers,experts,top_k=registry[model]
    layers=metadata['layers']
    if len(layers)!=layer_count or {r['layer'] for r in layers}!=set(range(layer_count)):
        raise ValueError('Physical text layer registry is incomplete or duplicated')
    routed=[r for r in layers if r['ffn_type']=='moe']
    if ({r['layer'] for r in routed}!=set(route_layers)
            or any(r.get('num_experts')!=experts or r.get('top_k')!=top_k for r in routed)):
        raise ValueError('Native routed expert registry differs from the fixed checkpoint')
    if complete.get('metadata_sha256') != sha_file(collection/'metadata.json'):
        raise ValueError('Joint metadata changed after completion')
    receipts = sorted((collection/'requests').glob('*/complete.json'))
    if complete['request_count'] != 64 or len(receipts) != 64:
        raise ValueError('Formal conditional panel requires64 complete requests')
    split = read_json(split_path)
    if (split.get('passed') is not True or split.get('seed') != seed or split.get('dataset') != dataset
            or split.get('requests_sha256') != complete['requests_sha256']):
        raise ValueError('Discovery/confirmation split identity differs')
    groups = {key:list(map(str, split.get(key+'_ids', []))) for key in ('discovery', 'confirmation')}
    if any(len(ids) != 32 or len(set(ids)) != 32 for ids in groups.values()) or set(groups['discovery']) & set(groups['confirmation']):
        raise ValueError('Split must contain32 disjoint requests in each half')
    source = {str(collection/n):sha_file(collection/n) for n in ('complete.json','metadata.json')}
    source[str(Path(split_path).resolve())] = sha_file(split_path)
    return complete, metadata, receipts, groups, source


def audit_request_indices(collection, receipt, sources, lease_path=None):
    for name in ('samples_index','pairs_index'):
        check_lease(lease_path)
        ref=receipt.get(name)
        if not isinstance(ref,dict) or not isinstance(ref.get('path'),str) or not isinstance(ref.get('sha256'),str):
            raise ValueError('Committed joint request has no complete sample/pair index reference')
        path=safe_chunk(collection,ref['path'])
        if not path.is_file() or sha_file(path)!=ref['sha256']:
            raise ValueError('Committed joint sample/pair index SHA differs')
        sources[str(path)]=ref['sha256']


def load_request_routes(collection, receipt_path, metadata, complete, sources, lease_path):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    check_lease(lease_path)
    receipt = read_json(receipt_path)
    if (receipt.get('passed') is not True or receipt.get('mode') != 'collect'
            or receipt.get('dataset') != complete['dataset'] or receipt.get('model_key') != complete['model_key']
            or receipt.get('identity') != complete.get('identity')
            or receipt.get('native_router_expert_arguments_equal') is not True):
        raise ValueError('Joint request does not belong to this completed collection')
    sources[str(receipt_path)] = sha_file(receipt_path)
    audit_request_indices(collection,receipt,sources,lease_path)
    count = receipt['n_decode']
    if type(count) is not int or count < 0 or len(receipt['input_token_ids']) != count:
        raise ValueError('Invalid committed decode count')
    generated = receipt.get('generated_token_ids')
    if not isinstance(generated, list) or len(generated) != count+1 or generated[:-1] != receipt['input_token_ids']:
        raise ValueError('Routing positions are not a real generated continuation')
    prompt_length = receipt.get('prompt_length', len(receipt.get('prefill_token_ids', [])))
    if prompt_length != len(receipt.get('prefill_token_ids', [])):
        raise ValueError('Prompt length differs from native prefill identity')
    layers = {r['layer']:r for r in metadata['layers'] if r['ffn_type']=='moe'}
    if receipt.get('routing_checks')!=len(layers)*count:
        raise ValueError('Native Gate-to-experts check count differs from decode states')
    keys = {'decode_steps','input_token_ids','logical_positions'}
    keys |= {f'expert_ids.{l}' for l in layers} | {f'expert_weights.{l}' for l in layers}
    chunks = {l:[] for l in layers}
    cursor = 0
    for chunk in receipt['routing_chunks']:
        check_lease(lease_path)
        path = safe_chunk(collection, chunk['path'])
        if sha_file(path) != chunk['sha256']:
            raise ValueError('Native routing chunk SHA differs')
        sources[str(path)] = chunk['sha256']
        length = chunk['count']
        if chunk['start_step'] != cursor or type(length) is not int or length <= 0:
            raise ValueError('Routing chunk decode interval is not contiguous')
        values = load_file(str(path), device='cpu')
        if set(values) != keys:
            raise ValueError('Routing chunk keys differ from the native layer registry')
        for field in ('decode_steps','input_token_ids','logical_positions'):
            if values[field].dtype != torch.int64 or values[field].shape != (length,):
                raise ValueError('Routing position identities must be int64 vectors')
        if not torch.equal(values['decode_steps'], torch.arange(cursor,cursor+length)):
            raise ValueError('Routing decode steps are reordered or missing')
        if values['input_token_ids'].tolist() != receipt['input_token_ids'][cursor:cursor+length]:
            raise ValueError('Routing input Token IDs differ from request commit')
        if not torch.equal(values['logical_positions'], values['decode_steps']+prompt_length):
            raise ValueError('Routing logical positions do not equal prompt_length+decode_step')
        for layer, row in layers.items():
            ids, weights = values[f'expert_ids.{layer}'],values[f'expert_weights.{layer}']
            shape = (length,int(row['top_k']))
            if ids.dtype != torch.int64 or tuple(ids.shape) != shape or tuple(weights.shape) != shape:
                raise ValueError('Native routing Top-K shapes differ')
            if weights.dtype not in (torch.bfloat16,torch.float16,torch.float32) or not torch.isfinite(weights).all() or (weights<0).any():
                raise ValueError('Native routing weights are nonfinite, negative or unsupported')
            chunks[layer].append(validate_topk(ids.numpy(),int(row['num_experts']),int(row['top_k'])))
        cursor += length
    if cursor != count:
        raise ValueError('Routing chunk count differs from committed decode count')
    routes = {l:np.concatenate(xs) if xs else np.empty((0,int(layers[l]['top_k'])),np.int64)
              for l,xs in chunks.items()}
    return receipt, routes


def array_inventory(summaries):
    import numpy as np
    arrays = {}
    for subset, variants in summaries.items():
        for view, summary in variants.items():
            for key,value in summary.items():
                arrays[f'{subset}__{view}__{key}'] = np.asarray(value)
            docs,tokens = THRESHOLDS[subset]
            arrays[f'{subset}__{view}__covered'] = coverage_mask(summary,min_requests=docs,min_tokens=tokens)
    return arrays


def plot_pair(path, stage, output, dataset, model, source, target, candidates, delta_limit, lease_path):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    check_lease(lease_path)
    values = np.load(path, allow_pickle=False)
    red = plt.get_cmap('Reds_r').copy();red.set_bad('#d9d9d9')
    signed = plt.get_cmap('RdBu_r').copy();signed.set_bad('#d9d9d9')
    norm = TwoSlopeNorm(vmin=-delta_limit,vcenter=0.,vmax=delta_limit)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    def axes_labels(ax, data):
        nr,nc=data.shape
        sx=max(1,nc//8);sy=max(1,nr//8)
        ax.set_xticks(range(0,nc,sx));ax.set_yticks(range(0,nr,sy))
        ax.set_xlabel(f'Target expert ID (layer {target})')
        ax.set_ylabel(f'Source expert ID (layer {source})')
    def draw(ax,key,title,signed_value=False):
        data=values[key].copy()
        subset,view=key.split('__')[:2]
        covered=values[f'{subset}__{view}__covered']
        data[~covered,:]=np.nan
        image=ax.imshow(np.ma.masked_invalid(data),aspect='equal',interpolation='nearest',origin='upper',
                        **({'cmap':signed,'norm':norm} if signed_value else {'cmap':red,'vmin':0.,'vmax':1.}))
        axes_labels(ax,data);ax.set_title(title)
        return image
    fig,axes=plt.subplots(1,4,figsize=(18,5.3),layout='constrained')
    options=[('probability','Conditional P(target | source)',False),('matched_heat','Matched target popularity',False),
             ('delta_heat','P minus matched popularity',True),('delta_shuffle','P minus mean of 5 shuffles',True)]
    for ax,(key,title,is_signed) in zip(axes,options):
        im=draw(ax,'all__comparable__'+key,title,is_signed)
        fig.colorbar(im,ax=ax,shrink=.70,pad=.02)
    fig.suptitle(f'{dataset.upper()} | {model} | native MoE layers {source} -> {target}\nRequest-equal; full Top-K membership; low-coverage rows grey; expert IDs are layer-local')
    stems=[f'L{source:02d}_to_L{target:02d}_conditional']
    for suffix in ('png','pdf'):
        check_lease(lease_path);fig.savefig(stage/(stems[0]+'.'+suffix),dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,5.1),layout='constrained')
    for ax,subset,title in [(axes[0],'discovery','Discovery: P minus popularity'),(axes[1],'confirmation','Confirmation: P minus popularity')]:
        im=draw(ax,f'{subset}__comparable__delta_heat',title,True)
        fig.colorbar(im,ax=ax,shrink=.75,pad=.02)
    shape=values['all__comparable__probability'].shape
    accepted=np.zeros(shape,np.float64)
    for c in candidates:
        if c['src_layer']==source and c['confirmed']:
            accepted[c['source_expert'],c['target_expert']]=c['direction']
    covered=values['discovery__comparable__covered'] & values['confirmation__comparable__covered']
    accepted[~covered,:]=np.nan
    im=axes[2].imshow(np.ma.masked_invalid(accepted),cmap=signed,vmin=-1,vmax=1,aspect='equal',interpolation='nearest',origin='upper')
    axes_labels(axes[2],accepted);axes[2].set_title('Independent confirmation (BY q <= 0.05)')
    fig.colorbar(im,ax=axes[2],shrink=.75,pad=.02,ticks=[-1,0,1])
    fig.suptitle(f'{dataset.upper()} | {model} | layers {source} -> {target}\n32 discovery / 32 confirmation; zero means no confirmed edge, not no conditional probability')
    stems.append(f'L{source:02d}_to_L{target:02d}_confirmation')
    for suffix in ('png','pdf'):
        check_lease(lease_path);fig.savefig(stage/(stems[1]+'.'+suffix),dpi=160)
    plt.close(fig);values.close()
    return [dict(dataset=dataset,model=model,src_layer=source,dst_layer=target,kind=stem.rsplit('_',1)[-1],
                 png=str(output/(stem+'.png')),pdf=str(output/(stem+'.pdf'))) for stem in stems]


def analyze(collection_dir, output_dir, split_path, *, seed=42, lease_path=None,
            budget_root='/opt/moe/data/results'):
    import numpy as np
    collection,output=safe_output(collection_dir,output_dir)
    campaign_root=collection.parent.parent.parent
    budget_root=Path(budget_root).resolve()
    complete,metadata,receipt_paths,split,sources=validate_panel(collection,Path(split_path).resolve(),seed,lease_path)
    dataset,model=complete['dataset'],complete['model_key']
    implementation={p.name:sha_file(p) for p in [Path(__file__),Path(__file__).with_name('routing_metrics.py'),Path(__file__).with_name('metrics.py')]}
    if (output/'complete.json').exists():
        previous=read_json(output/'complete.json')
        if previous.get('collection_dir')!=str(collection) or previous.get('implementation_sha256')!=implementation or previous.get('seed')!=seed:
            raise ValueError('Routing analysis identity changed; use a new output directory')
        if previous.get('collection_complete_sha256')!=sources[str(collection/'complete.json')] or previous.get('split_sha256')!=sha_file(split_path):
            raise ValueError('Routing analysis belongs to different collection/split')
        for name,digest in previous['output_sha256'].items():
            check_lease(lease_path)
            if sha_file(output/name)!=digest:raise ValueError('Completed routing analysis artifact changed')
        for name,digest in previous['source_sha256'].items():
            check_lease(lease_path)
            if sha_file(name)!=digest:raise ValueError('Completed routing source artifact changed')
        return previous
    ids=[];route_requests=[];decode_total=0
    for path in receipt_paths:
        receipt,routes=load_request_routes(collection,path,metadata,complete,sources,lease_path)
        if receipt['id'] in ids:raise ValueError('Duplicate request ID in joint collection')
        ids.append(receipt['id']);route_requests.append((receipt['id'],routes));decode_total+=receipt['n_decode']
    if set(ids)!=(set(split['discovery'])|set(split['confirmation'])) or decode_total!=complete['n_decode_total']:
        raise ValueError('Split or decode total does not match joint routing panel')
    layers={int(r['layer']):r for r in metadata['layers'] if r['ffn_type']=='moe'}
    physical=[(l,l+1) for l in sorted(layers) if l+1 in layers]
    if not physical:raise ValueError('No physical adjacent MoE layers')
    output.parent.mkdir(parents=True,exist_ok=True)
    budget(output.parent,budget_root)
    with tempfile.TemporaryDirectory(prefix='.routing-analysis-',dir=output.parent) as folder:
        stage=Path(folder);summaries_rows=[];coverage_rows=[];candidates=[];pair_paths=[];figures=[]
        unavailable=0;repeat_controls=0;delta_limit=1e-6
        with gzip.open(stage/'shuffle_audit.jsonl.gz','wt') as audit_file:
            for source,target in physical:
                check_lease(lease_path)
                ns,nt=int(layers[source]['num_experts']),int(layers[target]['num_experts'])
                records=[]
                for rid,routes in route_requests:
                    record,audit=request_record(rid,routes[source],routes[target],ns,nt,
                        seed=seed,identity=[dataset,model,rid,source,target])
                    records.append(record)
                    unavailable+=not audit['available'];repeat_controls+=audit['available'] and audit['unique_permutations']<5
                    audit_file.write(json.dumps(dict(dataset=dataset,model=model,request_id=rid,src_layer=source,dst_layer=target,**audit),allow_nan=False)+'\n')
                summaries={}
                for subset,selected in [('all',ids),('discovery',split['discovery']),('confirmation',split['confirmation'])]:
                    summaries[subset]={}
                    for view,is_comparable in [('original_all',False),('comparable',True)]:
                        s=aggregate_requests(records,selected,comparable=is_comparable);summaries[subset][view]=s
                        nd,na=THRESHOLDS[subset];covered=coverage_mask(s,min_requests=nd,min_tokens=na)
                        base=dict(dataset=dataset,model=model,src_layer=source,dst_layer=target,
                            src_attention_type=layers[source]['attention_type'],dst_attention_type=layers[target]['attention_type'],
                            subset=subset,view=view,n_requests=s['request_count'],requested_requests=s['requested_request_count'],
                            n_source_experts=ns,n_target_experts=nt,target_top_k=s['target_top_k'])
                        summaries_rows.append(base|dict(covered_source_experts=int(covered.sum()),source_experts_with_any_activation=int((s['source_requests']>0).sum()),
                            minimum_source_requests=nd,minimum_source_tokens=na))
                        for i in range(ns):
                            coverage_rows.append(base|dict(source_expert=i,source_tokens=int(s['source_tokens'][i]),
                                source_requests=int(s['source_requests'][i]),covered=bool(covered[i])))
                picked=select_candidates(summaries['discovery']['comparable'])
                confirmed=confirm_candidates(picked,summaries['confirmation']['comparable'],records,split['confirmation'],
                    seed=seed,identity=[dataset,model,source,target])
                candidates.extend(dict(dataset=dataset,model=model,src_layer=source,dst_layer=target,**r) for r in confirmed)
                arrays=array_inventory(summaries)
                arrays.update(source_layer=np.asarray(source),target_layer=np.asarray(target),
                              source_expert_ids=np.arange(ns),target_expert_ids=np.arange(nt))
                name=f'L{source:02d}_to_L{target:02d}_matrices.npz';path=stage/name
                upper_bound=sum(a.nbytes for a in arrays.values())+(64<<10)
                check_lease(lease_path);budget(stage,budget_root,upper_bound)
                routing_analysis_budget(campaign_root,stage,upper_bound)
                np.savez_compressed(path,**arrays);pair_paths.append((source,target,path))
                check_lease(lease_path);budget(stage,budget_root)
                routing_analysis_budget(campaign_root,stage)
                # The same signed scale covers every actually displayed full,
                # discovery and confirmation cell. Low-coverage rows are grey,
                # so their noisy values do not flatten the visible contrast.
                for subset in ('all','discovery','confirmation'):
                    shown=summaries[subset]['comparable']
                    nd,na=THRESHOLDS[subset]
                    visible=coverage_mask(shown,min_requests=nd,min_tokens=na)
                    for field in ('delta_heat','delta_shuffle'):
                        a=shown[field][visible]
                        finite=a[np.isfinite(a)]
                        if finite.size:delta_limit=max(delta_limit,float(np.abs(finite).max()))
                print(json.dumps(dict(phase='routing_layer_statistics',dataset=dataset,model=model,source=source,target=target,candidates=len(confirmed))),flush=True)
        apply_panel_by(candidates)
        candidate_fields=list(candidates[0]) if candidates else ['dataset','model','src_layer','dst_layer','source_expert','target_expert','direction','sign_test_p','by_q_value','confirmed','status']
        write_csv(stage/'candidates.csv',candidates,candidate_fields)
        write_csv(stage/'source_coverage.csv',coverage_rows)
        for row in summaries_rows:
            chosen=[c for c in candidates if c['src_layer']==row['src_layer']]
            row.update(exploration_candidates=len(chosen),confirmed_candidates=sum(c['confirmed'] for c in chosen))
        write_csv(stage/'layer_summary.csv',summaries_rows)
        atomic_json(stage/'split_provenance.json',dict(dataset=dataset,model=model,seed=seed,
            split_sha256=sha_file(split_path),discovery_ids=split['discovery'],confirmation_ids=split['confirmation'],
            confirmation_did_not_select_candidates=True))
        for source,target,path in pair_paths:
            check_lease(lease_path);budget(stage,budget_root)
            routing_analysis_budget(campaign_root,stage)
            figures+=plot_pair(path,stage,output,dataset,model,source,target,candidates,delta_limit,lease_path)
            check_lease(lease_path);budget(stage,budget_root)
            routing_analysis_budget(campaign_root,stage)
        write_csv(stage/'figures.csv',figures)
        n_confirmed=sum(c['confirmed'] for c in candidates)
        timestamp=datetime.fromisoformat(now()).astimezone(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        lines=[f'# {dataset}／{model}：相邻层专家选择的条件倾向','',f'生成时间（北京时间）：{timestamp}。',
            f'完整真实请求：64；有效 decode：{decode_total}；物理相邻 MoE 层对：{len(physical)}。','',
            '## 统计口径','',
            '- 固定请求和真实decode位置，只统计物理层l→l+1；不跨Token、不跨请求，不把同数字专家ID当同一个跨层专家。',
            '- 完整原生Top-K是多标签选择。先在每请求计算共同入选次数／源专家入选次数，再只在源专家出现的请求上等权平均。路由权重不代替计数。',
            '- 每行条件概率之和为目标Top-K而非1。matched_heat只在相同源专家出现的请求内平均目标热度。',
            '- original_all保留全部原始请求；comparable只保留同请求内可构造目标整套Top-K derangement的请求。五次控制分别保存，重复不增加独立请求数。',
            '- 各NPZ包含all／discovery／confirmation及original_all／comparable，保留全量条件概率、匹配热度、两类差值、五次控制、source覆盖、低覆盖mask及Token汇总。无激活为NaN，不是0。','',
            '## 独立确认','',
            '- 每任务固定32请求探索、32请求确认。半组覆盖门槛8请求／32源激活，全量展示门槛16请求／64源激活。',
            '- 探索每源最多3正向、3负向候选，要求相对匹配热度与全部五次控制同向；按差值排名，并列按目标ID。确认集不重新选边。',
            '- 确认按source出现请求的差值方向做单侧精确二项检验，零差值不计支持；全部预选候选在本模型／任务内一并BY校正，未检验候选按p=1计入校正。',
            '- 未通过预定覆盖／确认均值方向／全部五次对照方向门槛的候选，先将BY输入p置为1，再对完整预选集合统一校正；保留原始sign_test_p与by_input_p，不在BY拒绝集合之后另行筛选并继承其保证。',
            '- 通过确认需覆盖达标、均值方向及全部五次对照方向保持且BY q≤0.05。bootstrap为2000次source出现确认请求重采样，CI仅描述条件概率减匹配热度的均值效应。',
            '- BY q仅针对“源专家出现请求中的经验差值方向支持概率是否超过1/2”，不检验总体条件均值差为0或路由条件独立。稀疏离散计数可造成方向偏斜；通过确认表示独立请求经验方向复核通过，不能据此宣称已排除这种效应。五次控制方向门槛是额外描述条件，不将方向检验转换为均值／独立性检验。',
            f'- 锁定候选：{len(candidates)}；通过独立确认：{n_confirmed}。未通过与证据不足均保留。','',
            f'不可打乱请求／层对单元：{unavailable}；不足五种独特排列单元：{repeat_controls}。详见shuffle_audit.jsonl.gz。','',
            '## 结果边界','',
            '只描述条件关联，不能据此认定上游专家造成下游选择，也不验证预测器、路由准确率或推理性能。低覆盖行在图中置灰；确认图0表示无通过确认的边，不表示条件概率为0。','',
            '## 图表入口','']
        lines += [f"- 层{f['src_layer']}→{f['dst_layer']} {f['kind']}：[PNG](<{f['png']}>)／[PDF](<{f['pdf']}>)" for f in figures]
        (stage/'report_zh.md').write_text('\n'.join(lines)+'\n')
        for name,digest in sources.items():
            check_lease(lease_path)
            if sha_file(name)!=digest:raise ValueError('Routing source changed before publication')
        check_lease(lease_path);budget(stage,budget_root)
        routing_analysis_budget(campaign_root,stage)
        result=dict(passed=True,protocol=PROTOCOL,completed_at=now(),dataset=dataset,model_key=model,
            collection_dir=str(collection),collection_complete_sha256=sources[str(collection/'complete.json')],
            split_sha256=sha_file(split_path),request_count=64,n_decode_total=decode_total,seed=seed,
            actual_checkpoint_run=True,actual_official_checkpoint=True,actual_CUDA=True,
            layer_pair_count=len(physical),candidate_count=len(candidates),confirmed_candidate_count=n_confirmed,
            unavailable_shuffle_cells=unavailable,repeated_shuffle_cells=repeat_controls,
            implementation_sha256=implementation,source_sha256=sources,source_am_trace_read=False,
            source_experts_perturbed=False,predictor_trained=False,thresholds=THRESHOLDS,
            confirmation_alpha=.05,confirmation_multiple_testing='BY_with_all_preselected_candidates',
            confirmation_gate_order='failed_predetermined_gates_p_to_one_before_full_family_BY',
            confirmation_null='source_present_request_empirical_direction_support_probability_at_most_one_half',
            confirmation_is_not_population_mean_or_conditional_independence_test=True,
            bootstrap_repetitions=2000,shuffle_repeats=5,primary_aggregation='source_present_request_equal',
            additional_routing_analysis_limit=ADDITIONAL_ROUTING_LIMIT,
            output_sha256={p.name:sha_file(p) for p in stage.iterdir() if p.is_file()})
        old=read_json(output/'complete.json').get('output_sha256',{}) if (output/'complete.json').exists() else {}
        output.mkdir(parents=True,exist_ok=True);(output/'complete.json').unlink(missing_ok=True)
        for p in stage.iterdir():p.replace(output/p.name)
        for name in set(old)-set(result['output_sha256']):
            if Path(name).name!=name:raise ValueError('Unsafe old output inventory')
            (output/name).unlink()
        atomic_json(output/'complete.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--split-path',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--lease-path',required=True)
    parser.add_argument('--budget-root',type=Path,default=Path('/opt/moe/data/results'))
    args=parser.parse_args()
    try:
        result=analyze(args.collection_dir,args.output_dir,args.split_path,seed=args.seed,
                       lease_path=args.lease_path,budget_root=args.budget_root)
        print(json.dumps({k:result[k] for k in ('passed','dataset','model_key','layer_pair_count','candidate_count','confirmed_candidate_count')}),flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__=='__main__':main()
