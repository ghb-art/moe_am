"""The replacement campaign: native branch vectors and adjacent expert choices."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
from types import SimpleNamespace

from .common import atomic_json, digest, load_requests, now, read_json, sha_file
from .guard import DATA, retry_container
from .joint_guard import Monitor
from .joint_spec import (ACTIVE_MODELS, DATASETS, DATASET_ORDER, DEFAULT_RUN, GLOBAL_RESULT_LIMIT,
                         MODELS, PARENT_RUN, RESULTS_ROOT, TOKENIZER_MODELS)
from .joint_setup import command as asset_command
from .pipeline import configure_mounts, guard_probe, save_job, validate_model_results


def status(root, monitor=None, **fields):
    value=dict(updated_at=now(),registry='joint-qwen3-v2',**fields)
    if monitor is not None:value['lease_path']=str(monitor.path)
    atomic_json(Path(root)/'status.json',value)
    print(json.dumps(fields,ensure_ascii=False),flush=True)


def global_budget(additional=0):
    used=0
    for p in RESULTS_ROOT.rglob('*'):
        try:
            if p.is_file():used+=p.stat().st_size
        except FileNotFoundError:pass
    if used+additional>GLOBAL_RESULT_LIMIT or shutil.disk_usage(RESULTS_ROOT).free<(20<<30)+additional:
        raise RuntimeError('Global old+new12GiB results budget or20GiB reserve reached')
    return used


def model_paths(args):
    paths={k:v['path'] for k,v in MODELS.items()}
    for entry in getattr(args,'model_path',[]) or []:
        key,path=entry.split('=',1)
        if key not in MODELS:raise ValueError('Unknown replacement model alias: '+key)
        paths[key]=str(Path(path).expanduser().resolve())
    return paths


def setup_mounts(monitor,args,root):
    values=model_paths(args)
    for path in values.values():
        p=Path(path).resolve()
        if p.is_relative_to(Path(root).resolve()) or Path(root).resolve().is_relative_to(p):
            raise ValueError('Result directory overlaps preserved model storage')
    configure_mounts(monitor,SimpleNamespace(model_path=[k+'='+v for k,v in values.items()],
        output_dir=Path(root),output=None,requests=getattr(args,'requests',None),
        collection_dir=getattr(args,'collection_dir',None)))
    return values


def prepare(monitor,root,dataset,args):
    output=root/'prompts'/DATASETS[dataset]['filename'].replace('_64.jsonl',f'_{args.num_requests}.jsonl')
    command=['python','-m','moe_am.joint_prompts','--dataset',dataset,'--output',str(output),
        '--num-requests',str(args.num_requests),'--max-input-tokens',str(args.max_input_tokens),
        '--seed',str(args.seed),'--lease-path',str(monitor.path)]
    if getattr(args,'requests',None):
        command=['python','-m','moe_am.joint_requestcheck','--dataset',dataset,'--input',str(args.requests),
            '--output',str(output),'--num-requests',str(args.num_requests),'--max-input-tokens',str(args.max_input_tokens),
            '--lease-path',str(monitor.path)]
        for key,value in model_paths(args).items():command+=['--model-path',key+'='+value]
        retry_container(monitor,command,label='joint-custom-requests-'+dataset)
        if not output.is_file() or not Path(str(output)+'.manifest.json').is_file():
            raise RuntimeError('Custom common JSONL did not commit')
        return output
    for key,value in model_paths(args).items():command+=['--model-path',key+'='+value]
    parent=DATA/'prompts'/DATASETS[dataset]['filename'].replace('_64.jsonl',f'_{args.num_requests}.jsonl')
    if parent.is_file() and Path(str(parent)+'.manifest.json').is_file():
        command+=['--parent-prompts',str(parent)]
    attempt=retry_container(monitor,command,label='joint-prepare-'+dataset)
    for line in reversed((attempt/'worker.log').read_text().splitlines()):
        try:value=json.loads(line)
        except ValueError:continue
        if value.get('prepared_jsonl'):
            path=Path(value['prepared_jsonl'])
            if path.is_file() and Path(str(path)+'.manifest.json').is_file():return path
    raise RuntimeError('Joint prompt worker did not commit its actual common JSONL')


def split_requests(requests_path,path,dataset,seed):
    rows=load_requests(requests_path)
    if len(rows)%2:raise ValueError('Discovery and confirmation require an even request count')
    if len({r['prompt'] for r in rows})!=len(rows):
        raise ValueError('Independent-request confirmation requires distinct prompt texts')
    ids=[r['id'] for r in rows]
    ordered=sorted(ids,key=lambda rid:(hashlib.sha256(f'{seed}\0{dataset}\0{rid}'.encode()).digest(),rid))
    half=len(ids)//2
    result={'passed':True,'dataset':dataset,'seed':seed,'requests_sha256':sha_file(requests_path),
        'discovery_ids':ordered[:half],'confirmation_ids':ordered[half:],
        'rule':'SHA256(seed,NUL,dataset,NUL,request_id), first half discovery; no output access',
        'same_split_for_both_models':True}
    path=Path(path)
    if path.exists() and read_json(path)!=result:raise RuntimeError('Frozen request split changed')
    atomic_json(path,result)
    return result


def reusable_vectors(parent,dataset,model,requests_path,args):
    if model!='deepseek':return None
    manifest=read_json(str(requests_path)+'.manifest.json')
    if manifest.get('old_trace_reuse_eligible') is not True or manifest.get('parent_reused_unmodified') is not True:
        return None
    base=Path(parent)/dataset/model
    if not (base/'collect/complete.json').is_file():return None
    if not (base/'analysis/complete.json').is_file():raise RuntimeError('Existing parent vectors lack completed analysis')
    checked=validate_model_results(parent,dataset,model,args.num_requests)
    complete=checked['collect'];meta=read_json(base/'collect/metadata.json')
    if (complete.get('metadata_sha256')!=sha_file(base/'collect/metadata.json') or meta.get('dataset')!=dataset
            or meta.get('model_key')!=model or meta.get('requests_sha256')!=complete.get('requests_sha256')
            or meta.get('identity')!=complete.get('identity')):
        raise RuntimeError('Parent vector metadata identity changed')
    if complete['requests_sha256']!=sha_file(requests_path):raise RuntimeError('Parent input bytes changed')
    if meta.get('revision')!=MODELS[model]['revision'] or meta.get('dtype')!='bfloat16':
        raise RuntimeError('Parent native checkpoint/precision differs')
    binding=complete.get('identity',{}).get('binding',{})
    for field in ['num_requests','max_input_tokens','max_new_tokens','seed','gpu_memory_gib','cpu_memory_gib']:
        expected=getattr(args,field,34 if field=='gpu_memory_gib' else 48 if field=='cpu_memory_gib' else None)
        if binding.get(field)!=expected:raise RuntimeError('Parent decode configuration differs: '+field)
    return base/'collect'


def verify_artifacts(directory,receipt):
    directory=Path(directory).resolve()
    inventory=receipt.get('output_sha256',{})
    if not inventory:raise RuntimeError('No audited analysis output inventory')
    for name,expected in inventory.items():
        path=directory/name
        if not path.resolve().is_relative_to(directory) or not path.is_file() or sha_file(path)!=expected:
            raise RuntimeError('Analysis artifact changed: '+name)


def validate_panel(root,dataset,model,expected_requests):
    base=Path(root)/dataset/model
    parts={name:read_json(base/name/'complete.json') for name in ['smoke','collect','analysis','routing_analysis']}
    smoke,collection,analysis,routing=(parts[x] for x in ['smoke','collect','analysis','routing_analysis'])
    for name,value in parts.items():
        if not value.get('passed'):raise RuntimeError('Incomplete joint phase: '+name)
    for name,value in [('smoke',smoke),('collect',collection)]:
        if (value.get('dataset')!=dataset or value.get('model_key')!=model or value.get('mode')!=name
                or value.get('actual_CUDA') is not True or value.get('actual_official_checkpoint') is not True
                or value.get('native_router_expert_arguments_equal') is not True):
            raise RuntimeError('A joint collection lacks actual native checkpoint evidence')
        metadata=read_json(base/name/'metadata.json')
        if (value.get('metadata_sha256')!=sha_file(base/name/'metadata.json')
                or metadata.get('dataset')!=dataset or metadata.get('model_key')!=model
                or metadata.get('identity')!=value.get('identity')
                or metadata.get('requests_sha256')!=value.get('requests_sha256')
                or metadata.get('revision')!=MODELS[model]['revision']):
            raise RuntimeError('Joint phase metadata is stale or belongs to a different checkpoint')
    if smoke.get('requests_sha256')!=collection.get('requests_sha256'):
        raise RuntimeError('Smoke and collection use different common inputs')
    if not smoke.get('hook_generation_equal') or not smoke.get('residual_checks_passed'):
        raise RuntimeError('Native joint smoke has not passed')
    if collection.get('request_count')!=expected_requests or analysis.get('request_count')!=expected_requests:
        raise RuntimeError('Joint panel request count is incomplete')
    if collection.get('n_decode_total')!=analysis.get('n_decode_total'):
        raise RuntimeError('Vector analysis decode count differs')
    if analysis.get('dataset')!=dataset or analysis.get('model_key')!=model or analysis.get('actual_checkpoint_run') is not True or analysis.get('engineering_fixture'):
        raise RuntimeError('Vector analysis is not a complete actual panel')
    vector_dir=Path(collection['vector_collection_dir']).resolve()
    if analysis.get('collection_complete_sha256')!=sha_file(vector_dir/'complete.json'):
        raise RuntimeError('Vector analysis belongs to a different vector source')
    if (routing.get('dataset')!=dataset or routing.get('model_key')!=model
            or routing.get('request_count')!=expected_requests
            or routing.get('n_decode_total')!=collection.get('n_decode_total')
            or routing.get('actual_checkpoint_run') is not True
            or routing.get('actual_official_checkpoint') is not True
            or routing.get('actual_CUDA') is not True or routing.get('engineering_fixture')
            or routing.get('collection_complete_sha256')!=sha_file(base/'collect/complete.json')
            or routing.get('collection_dir')!=str((base/'collect').resolve())
            or routing.get('split_sha256')!=sha_file(Path(root)/dataset/'request_split.json')):
        raise RuntimeError('Routing analysis is incomplete or belongs to another collection/split')
    required_vectors={'statistics.csv','request_statistics.csv','pair_counts.csv','control_pairings.jsonl.gz','input_sha256.json','report.md'}
    required_routing={'candidates.csv','source_coverage.csv','layer_summary.csv','split_provenance.json','shuffle_audit.jsonl.gz','report_zh.md'}
    for name,value,required in [('analysis',analysis,required_vectors),('routing_analysis',routing,required_routing)]:
        inventory=value.get('output_sha256',{})
        if not required.issubset(inventory) or not any(n.endswith('.png') for n in inventory) or not any(n.endswith('.pdf') for n in inventory):
            raise RuntimeError('Required statistics/figures/report missing: '+name)
    expected_pairs=25 if model=='deepseek' else 47
    if routing.get('layer_pair_count')!=expected_pairs:raise RuntimeError('Physical adjacent MoE layer coverage incomplete')
    layers=range(1,26) if model=='deepseek' else range(47)
    matrices={f'L{layer:02d}_to_L{layer+1:02d}_matrices.npz' for layer in layers}
    if not matrices.issubset(routing['output_sha256']):raise RuntimeError('Full expert matrix layer inventory is incomplete')
    source_inventory=routing.get('source_sha256',{})
    required_sources={str((base/'collect/complete.json').resolve()),str((base/'collect/metadata.json').resolve()),
                      str((Path(root)/dataset/'request_split.json').resolve())}
    if not required_sources.issubset(source_inventory):raise RuntimeError('Routing source audit inventory missing')
    for name,expected in source_inventory.items():
        path=Path(name).resolve()
        if not path.is_relative_to(Path(root).resolve()) or not path.is_file() or sha_file(path)!=expected:
            raise RuntimeError('Registered routing source changed: '+name)
    verify_artifacts(base/'analysis',analysis)
    verify_artifacts(base/'routing_analysis',routing)
    return parts


def commit_panel(root,dataset,model,number):
    parts=validate_panel(root,dataset,model,number)
    base=Path(root)/dataset/model
    result={'passed':True,'dataset':dataset,'model_key':model,'request_count':number,
        'n_decode_total':parts['collect']['n_decode_total'],'requests_sha256':parts['collect']['requests_sha256'],
        'phase_complete_sha256':{name:sha_file(base/name/'complete.json') for name in parts},'completed_at':now()}
    atomic_json(base/'complete.json',result)
    return result


def commit_dataset(root,dataset,number):
    models={m:commit_panel(root,dataset,m,number) for m in ACTIVE_MODELS}
    if len({v['requests_sha256'] for v in models.values()})!=1:
        raise RuntimeError('Joint models did not use identical common prompt bytes')
    lines=[f'# {dataset}: DeepSeek / Qwen3 联合输出与路由统计','',
        '四类输出邻接关系与同Token相邻层专家条件选择分别报告。旧Qwen3.5结果不计入本阶段。','']
    for m in ACTIVE_MODELS:
        base=Path(root)/dataset/m
        for name in ['analysis','routing_analysis']:
            for report in ['report_zh.md','report.md']:
                p=base/name/report
                if p.exists():lines += [f'## {m} / {name}','',p.read_text(),''];break
    report=Path(root)/dataset/'report.md';report.write_text('\n'.join(lines))
    result={'passed':True,'dataset':dataset,'models':models,'report_sha256':sha_file(report),'completed_at':now()}
    atomic_json(Path(root)/dataset/'complete.json',result)
    return result


def validate_dataset(root,dataset,number):
    directory=Path(root)/dataset;marker=read_json(directory/'complete.json')
    if marker.get('passed') is not True or marker.get('dataset')!=dataset or set(marker.get('models',{}))!=set(ACTIVE_MODELS):
        raise RuntimeError('Predecessor replacement dataset marker is invalid')
    if marker.get('report_sha256')!=sha_file(directory/'report.md'):
        raise RuntimeError('Predecessor dataset report changed')
    for model in ACTIVE_MODELS:
        parts=validate_panel(root,dataset,model,number)
        expected=marker['models'][model]
        if expected.get('phase_complete_sha256')!={name:sha_file(directory/model/name/'complete.json') for name in parts}:
            raise RuntimeError('Predecessor phase binding changed')
    return marker


def audit_cached_panel(monitor,root,dataset,model,args):
    """Revalidate immutable raw sources under CPU caps before resume/advance."""
    base=Path(root)/dataset/model;info=read_json(base/'collect/complete.json')
    retry_container(monitor,['python','-m','moe_am.joint_vector_analysis','--collection-dir',info['vector_collection_dir'],
        '--output-dir',str(base/'analysis'),'--seed',str(args.seed),'--lease-path',str(monitor.path)],label='joint-audit-vector-sources')
    retry_container(monitor,['python','-m','moe_am.routing_analysis','--collection-dir',str(base/'collect'),
        '--output-dir',str(base/'routing_analysis'),'--split-path',str(Path(root)/dataset/'request_split.json'),
        '--seed',str(args.seed),'--lease-path',str(monitor.path),'--budget-root',str(RESULTS_ROOT)],label='joint-audit-routing-sources')


def run(args):
    root=Path(args.output_dir).resolve();parent=Path(args.parent_run).resolve()
    if root==parent or not root.is_relative_to(RESULTS_ROOT.resolve()):
        raise ValueError('Use a distinct replacement run below the global results root')
    datasets=args.datasets.split(',')
    if datasets!=[d for d in DATASET_ORDER if d in datasets] or not datasets:
        raise ValueError('Require unique ordered C4 then GSM8K then MBPP datasets')
    if args.models.split(',')!=list(ACTIVE_MODELS):
        raise ValueError('Future model execution is deepseek,qwen3 only; Qwen3.5 is historical')
    if getattr(args,'requests',None) and len(datasets)!=1:
        raise ValueError('Custom common requests require exactly one dataset')
    root.mkdir(parents=True,exist_ok=True)
    config=dict(registry='joint-qwen3-v2',datasets=datasets,models=list(ACTIVE_MODELS),
        model_sources=MODELS,dataset_sources=DATASETS,parent_run=str(parent),num_requests=args.num_requests,
        model_paths=model_paths(args),custom_requests=str(args.requests) if getattr(args,'requests',None) else None,
        seed=args.seed,max_input_tokens=args.max_input_tokens,max_new_tokens=args.max_new_tokens,
        chunk_steps=16,gpu_memory_gib=34,cpu_memory_gib=48,global_result_limit=GLOBAL_RESULT_LIMIT,
        routing_relation='same_token_physical_adjacent_moe_layers',shuffle_repeats=5,
        coverage_half={'requests':8,'activations':32},coverage_all={'requests':16,'activations':64},
        candidate_per_source_per_direction=3,by_q=.05,bootstrap_repeats=2000)
    path=root/'configuration.json'
    if path.exists() and read_json(path)!=config:raise RuntimeError('Joint configuration changed; use a new run')
    atomic_json(path,config)
    with Monitor() as monitor:
        paths=setup_mounts(monitor,args,root)
        status(root,monitor,phase='checking_joint_CPU_contracts')
        retry_container(monitor,['python','-m','moe_am.joint_environment','--output',str(root/'environment.json'),
            '--lease-path',str(monitor.path)],label='joint-environment-audit')
        retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests','-v'],label='joint-all-cpu-tests')
        status(root,monitor,phase='ensuring_joint_tokenizers')
        retry_container(monitor,asset_command(monitor,list(TOKENIZER_MODELS),'metadata',DATA/'execution/joint-tokenizers.complete.json',paths),
                        label='joint-tokenizer-assets',models_writable=True)
        guard_probe(monitor)
        for dataset in datasets:
            for previous in DATASET_ORDER[:DATASET_ORDER.index(dataset)]:
                marker=root/previous/'complete.json'
                if not marker.exists() or read_json(marker).get('passed') is not True or set(read_json(marker).get('models',{}))!=set(ACTIVE_MODELS):
                    raise RuntimeError('Previous replacement dataset not complete: '+previous)
                for model in ACTIVE_MODELS:audit_cached_panel(monitor,root,previous,model,args)
                validate_dataset(root,previous,args.num_requests)
            global_budget()
            if (root/dataset/'complete.json').exists():
                for model in ACTIVE_MODELS:audit_cached_panel(monitor,root,dataset,model,args)
                validate_dataset(root,dataset,args.num_requests)
                continue
            status(root,monitor,phase='preparing_joint_requests',dataset=dataset)
            requests_path=prepare(monitor,root,dataset,args)
            split=root/dataset/'request_split.json';split_requests(requests_path,split,dataset,args.seed)
            for model in ACTIVE_MODELS:
                base=root/dataset/model
                if (base/'complete.json').exists():
                    audit_cached_panel(monitor,root,dataset,model,args)
                    commit_panel(root,dataset,model,args.num_requests);continue
                status(root,monitor,phase='ensuring_official_BF16_weights',dataset=dataset,model=model)
                retry_container(monitor,asset_command(monitor,[model],'weights',DATA/'execution'/f'joint-{model}-weights.complete.json',paths),
                                label='joint-'+model+'-weights',models_writable=True)
                reuse=reusable_vectors(parent,dataset,model,requests_path,args)
                for mode in ['smoke','collect']:
                    output=base/mode
                    if (output/'complete.json').exists():
                        prior=read_json(output/'complete.json')
                        if not prior.get('passed') or prior.get('requests_sha256')!=sha_file(requests_path):
                            raise RuntimeError('Existing joint phase belongs to different input')
                        continue
                    status(root,monitor,phase=mode,dataset=dataset,model=model,reuse_vectors=bool(reuse))
                    job=dict(dataset=dataset,model_key=model,model_path=paths[model],revision=MODELS[model]['revision'],
                        requests_path=str(requests_path),output_dir=str(output),run_root=str(root),mode=mode,
                        num_requests=args.num_requests,max_input_tokens=args.max_input_tokens,
                        max_new_tokens=9 if mode=='smoke' else args.max_new_tokens,seed=args.seed,chunk_steps=16,
                        lease_path=str(monitor.path),gpu_memory_gib=34,cpu_memory_gib=48,budget_root=str(RESULTS_ROOT),
                        reuse_collection_dir=str(reuse) if reuse else None)
                    job_path=root/'jobs'/f'{dataset}_{model}_{mode}.json';save_job(job_path,job)
                    retry_container(monitor,['python','-m','moe_am.joint_collector','--job',str(job_path)],
                                    gpu=True,label=f'joint-{dataset}-{model}-{mode}')
                    if not (output/'complete.json').is_file():raise RuntimeError('Joint worker did not commit completion')
                collection=base/'collect';info=read_json(collection/'complete.json')
                vector_dir=Path(info['vector_collection_dir'])
                status(root,monitor,phase='analyzing_branch_outputs',dataset=dataset,model=model)
                command=['python','-m','moe_am.joint_vector_analysis','--collection-dir',str(vector_dir),
                    '--output-dir',str(base/'analysis'),'--seed',str(args.seed),'--lease-path',str(monitor.path)]
                if reuse:command+=['--reuse-analysis-dir',str(reuse.parent/'analysis')]
                retry_container(monitor,command,label=f'joint-{dataset}-{model}-vector-analysis')
                status(root,monitor,phase='analyzing_conditional_expert_choices',dataset=dataset,model=model)
                retry_container(monitor,['python','-m','moe_am.routing_analysis','--collection-dir',str(collection),
                    '--output-dir',str(base/'routing_analysis'),'--split-path',str(split),'--seed',str(args.seed),
                    '--lease-path',str(monitor.path),'--budget-root',str(RESULTS_ROOT)],label=f'joint-{dataset}-{model}-routing-analysis')
                global_budget();commit_panel(root,dataset,model,args.num_requests)
            commit_dataset(root,dataset,args.num_requests)
            status(root,monitor,phase='dataset_complete',dataset=dataset)
        atomic_json(root/'complete.json',{'passed':True,'registry':'joint-qwen3-v2','datasets':datasets,
            'models':list(ACTIVE_MODELS),'completed_at':now(),'causal_or_prediction_claim':False})
        status(root,monitor,phase='complete',datasets=datasets,models=list(ACTIVE_MODELS))


def diagnostics(args):
    root=Path(args.output_dir).resolve()
    if args.command=='analyze':
        if args.collection_dir is None:raise ValueError('analyze requires --collection-dir')
        collection=Path(args.collection_dir).resolve();info=read_json(collection/'complete.json')
        if info.get('schema')!='native-joint-am-routing-v1' or info.get('model_key') not in ACTIVE_MODELS:
            raise ValueError('Use legacy analyze for historical non-joint collections')
        base=collection.parent if root==DEFAULT_RUN.resolve() else root
        split=Path(args.split_path).resolve() if args.split_path else collection.parent.parent/'request_split.json'
        if not split.is_file():raise ValueError('analyze requires the frozen --split-path')
        with Monitor() as monitor:
            setup_mounts(monitor,args,base)
            retry_container(monitor,['python','-m','moe_am.joint_vector_analysis','--collection-dir',info['vector_collection_dir'],
                '--output-dir',str(base/'analysis'),'--seed',str(args.seed),'--lease-path',str(monitor.path)],label='joint-vector-analysis')
            retry_container(monitor,['python','-m','moe_am.routing_analysis','--collection-dir',str(collection),
                '--output-dir',str(base/'routing_analysis'),'--split-path',str(split),'--seed',str(args.seed),
                '--lease-path',str(monitor.path),'--budget-root',str(RESULTS_ROOT)],label='joint-routing-analysis')
        return
    if not root.is_relative_to(RESULTS_ROOT.resolve()) or root==Path(args.parent_run).resolve():
        raise ValueError('Diagnostics require a distinct results run')
    selected=args.models.split(',')
    if not selected or len(set(selected))!=len(selected) or any(m not in ACTIVE_MODELS for m in selected):
        raise ValueError('Only deepseek/qwen3 diagnostics are supported')
    with Monitor() as monitor:
        paths=setup_mounts(monitor,args,root)
        status(root,monitor,phase='preparing_joint_diagnostics',dataset=args.dataset)
        retry_container(monitor,asset_command(monitor,list(TOKENIZER_MODELS),'metadata',DATA/'execution/joint-tokenizers.complete.json',paths),
                        label='joint-tokenizer-assets',models_writable=True)
        requests=prepare(monitor,root,args.dataset,args)
        split_requests(requests,root/args.dataset/'request_split.json',args.dataset,args.seed)
        if args.command=='prepare-prompts':
            print(json.dumps({'prepared_jsonl':str(requests)}),flush=True);return
        guard_probe(monitor)
        for model in selected:
            retry_container(monitor,asset_command(monitor,[model],'weights',DATA/'execution'/f'joint-{model}-weights.complete.json',paths),
                            label='joint-'+model+'-weights',models_writable=True)
            reuse=reusable_vectors(args.parent_run,args.dataset,model,requests,args)
            output=root/args.dataset/model/'smoke'
            job=dict(dataset=args.dataset,model_key=model,model_path=paths[model],revision=MODELS[model]['revision'],
                requests_path=str(requests),output_dir=str(output),run_root=str(root),mode='smoke',
                num_requests=args.num_requests,max_input_tokens=args.max_input_tokens,max_new_tokens=9,
                seed=args.seed,chunk_steps=16,lease_path=str(monitor.path),gpu_memory_gib=34,cpu_memory_gib=48,
                budget_root=str(RESULTS_ROOT),reuse_collection_dir=str(reuse) if reuse else None)
            path=root/'jobs'/f'{args.dataset}_{model}_smoke.json';save_job(path,job)
            status(root,monitor,phase='smoke',dataset=args.dataset,model=model)
            retry_container(monitor,['python','-m','moe_am.joint_collector','--job',str(path)],gpu=True,
                            label=f'joint-{args.dataset}-{model}-smoke')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['run','prepare-prompts','smoke','analyze','status'])
    p.add_argument('--output-dir',type=Path,default=DEFAULT_RUN)
    p.add_argument('--parent-run',type=Path,default=PARENT_RUN)
    p.add_argument('--datasets',default=','.join(DATASET_ORDER));p.add_argument('--models',default=','.join(ACTIVE_MODELS))
    p.add_argument('--dataset',choices=DATASET_ORDER,default='c4')
    p.add_argument('--requests',type=Path);p.add_argument('--model-path',action='append',default=[])
    p.add_argument('--collection-dir',type=Path);p.add_argument('--split-path',type=Path)
    p.add_argument('--num-requests',type=int,default=64);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-input-tokens',type=int,default=512);p.add_argument('--max-new-tokens',type=int,default=65)
    a=p.parse_args()
    if a.command=='status':
        from .joint_status import snapshot_status
        print(json.dumps(snapshot_status(a.output_dir),ensure_ascii=False,indent=2));return
    if a.num_requests!=64:raise ValueError('The confirmed32/32 protocol requires64 requests')
    signal.signal(signal.SIGTERM,lambda *unused:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        if a.command=='run':run(a)
        else:diagnostics(a)
    except BaseException as exc:
        status(a.output_dir,phase='stopped_error',error=repr(exc));raise


if __name__=='__main__':main()
