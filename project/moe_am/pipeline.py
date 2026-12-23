"""Host orchestration: C4 then GSM8K then MBPP, site always has priority."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import time

from .common import atomic_json, read_json, now, sha_file, digest
from .guard import DATA, Monitor, retry_container, run_container
from .spec import MODELS, DATASETS

def status(root, **fields):
    atomic_json(root / 'status.json', dict(updated_at=now(), **fields))
    print(json.dumps(fields, ensure_ascii=False), flush=True)

def result_budget(root):
    import shutil
    used = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if used > 12 << 30 or shutil.disk_usage(root).free < 20 << 30:
        raise RuntimeError('Results budget/reserve reached; preserve data and stop')

def save_job(path, job):
    path=Path(path)
    if path.exists():
        previous=read_json(path)
        stable=lambda x:{k:v for k,v in x.items() if k!='lease_path'}
        if stable(previous)!=stable(job):raise RuntimeError('Scientific job configuration changed on resume')
        if previous!=job:
            archive=path.parent/'operational_lease_history'/(path.stem+'_'+digest(previous)+'.json')
            atomic_json(archive,previous)
    atomic_json(path,job)

def model_overrides(args):
    return {key:str(Path(value).expanduser().resolve()) for key,value in (x.split('=',1) for x in args.model_path)}

def asset_command(monitor, keys, overrides, kind, receipt):
    command = ['python', '-m', 'moe_am.assets', '--kind', kind, '--models', ','.join(keys),
               '--lease-path', str(monitor.path), '--receipt', str(receipt)]
    for key, path in overrides.items():command += ['--model-path', key + '=' + path]
    endpoint = os.environ.get('MOE_AM_DOWNLOAD_ENDPOINT')
    if endpoint is not None:
        from .assets import normalize_download_endpoint
        command += ['--download-endpoint', normalize_download_endpoint(endpoint)]
    no_proxy = os.environ.get('MOE_AM_DOWNLOAD_NO_PROXY')
    if no_proxy not in {None, '0', '1'}:
        raise ValueError('MOE_AM_DOWNLOAD_NO_PROXY must be 0 or 1')
    if no_proxy == '1':command += ['--download-no-proxy']
    return command

def ensure_metadata(monitor, overrides):
    receipt = DATA / 'execution' / 'tokenizers.complete.json'
    retry_container(monitor, asset_command(monitor, list(MODELS), overrides, 'metadata', receipt),
                    label='tokenizer-assets', models_writable=True)

def prepare_dataset(monitor, dataset, args, overrides):
    filename = DATASETS[dataset]['filename'].replace('_64.jsonl', f'_{args.num_requests}.jsonl')
    requested = args.output if args.command == 'prepare-prompts' and args.output else DATA / 'prompts' / filename
    command = ['python', '-m', 'moe_am.prompts', '--dataset', dataset, '--output', str(requested),
        '--num-requests', str(args.num_requests), '--seed', str(args.seed),
        '--max-input-tokens', str(args.max_input_tokens), '--lease-path', str(monitor.path)]
    for key, path in overrides.items():command += ['--model-path', key + '=' + path]
    attempt = retry_container(monitor, command, label='prepare-' + dataset)
    for line in reversed((attempt / 'worker.log').read_text().splitlines()):
        try:value = json.loads(line)
        except ValueError:continue
        if value.get('prepared_jsonl'):
            path = Path(value['prepared_jsonl'])
            if path.is_file() and Path(str(path) + '.manifest.json').is_file():return path
    raise RuntimeError('Prompt worker did not publish its actual prepared path')

def guard_probe(monitor):
    path = DATA / 'execution' / 'guard_probe.complete.json'
    sources = {p.name: sha_file(p) for p in [Path(__file__).with_name('guard.py'), Path(__file__).with_name('bootstrap.py')]}
    if path.exists() and read_json(path).get('sources') == sources:return
    # Real CUDA context belongs only to this labelled probe. No business
    # requests, model loads, service changes or throughput measurements.
    ready = DATA/'execution'/f'probe_cuda_ready_{time.time_ns()}.json'
    code = ('import torch,time,json,pathlib; x=torch.ones(1024,device="cuda");torch.cuda.synchronize();'
            f'pathlib.Path({str(ready)!r}).write_text("ready");'
            'print(json.dumps({"own_probe_cuda_initialized":True}),flush=True);time.sleep(60)')
    while True:
        attempt = run_container(monitor, ['python', '-u', '-c', code], gpu=True,
                                label='guard-preemption-probe', simulate_busy_after=2,
                                simulate_busy_ready_file=ready, expect_revoke=True)
        receipt = read_json(attempt / 'complete.json')
        if receipt.get('revoke_reason') == 'private_test_signal':break
        monitor.rearm()
        if ready.exists():ready.unlink()
    text = (attempt / 'worker.log').read_text()
    if 'own_probe_cuda_initialized' not in text:
        raise RuntimeError('GPU preemption probe did not initialize its own CUDA context')
    if not receipt['business_revoked']:raise RuntimeError('Probe was not reclaimed')
    atomic_json(path, {'passed': True, 'sources': sources, 'attempt': str(attempt), 'GPU_context_released': True,
        'business_requests_injected': False, 'business_services_modified': False, 'time': now()})
    monitor.rearm()

def run_analysis(monitor, collection, output, seed):
    return retry_container(monitor, ['python', '-m', 'moe_am.analysis', '--collection-dir', str(collection),
        '--output-dir', str(output), '--seed', str(seed), '--lease-path', str(monitor.path)], label='analyze-' + collection.parent.name)

def validate_model_results(root, dataset, model, expected_requests=None):
    base=Path(root)/dataset/model
    values={part:read_json(base/part/'complete.json') for part in ['smoke','collect','analysis']}
    for part,value in values.items():
        if not value.get('passed') or value.get('dataset')!=dataset or value.get('model_key')!=model:
            raise RuntimeError('Invalid real model completion: '+part)
    smoke,collection,analysis=(values[p] for p in ['smoke','collect','analysis'])
    for value,mode in [(smoke,'smoke'),(collection,'collect')]:
        if value.get('mode')!=mode or value.get('actual_official_checkpoint') is not True or value.get('actual_CUDA') is not True:
            raise RuntimeError('Engineering or incomplete data cannot complete a task')
    if smoke.get('residual_checks_passed') is not True or smoke.get('hook_generation_equal') is not True:
        raise RuntimeError('Actual hook smoke has not passed')
    if analysis.get('actual_checkpoint_run') is not True or analysis.get('engineering_fixture'):
        raise RuntimeError('Engineering analysis cannot complete a task')
    if analysis['request_count']!=collection['request_count'] or analysis['n_decode_total']!=collection['n_decode_total']:
        raise RuntimeError('Analysis sample counts differ from collection')
    if expected_requests is not None and collection['request_count']!=expected_requests:
        raise RuntimeError('Requested task panel is not complete')
    if analysis.get('collection_complete_sha256')!=sha_file(base/'collect'/'complete.json'):
        raise RuntimeError('Analysis belongs to a different collection')
    expected={'statistics.csv','request_statistics.csv','pair_counts.csv','control_pairings.jsonl.gz','report.md','input_sha256.json'}
    inventory=analysis.get('output_sha256',{})
    if not expected.issubset(inventory) or not any(x.endswith('.png') for x in inventory) or not any(x.endswith('.pdf') for x in inventory):
        raise RuntimeError('Required actual statistics/plots/report are incomplete')
    for name,expected in analysis['output_sha256'].items():
        path=base/'analysis'/name
        if path.resolve().parent!=(base/'analysis').resolve() or sha_file(path)!=expected:
            raise RuntimeError('Analysis output changed or escaped its directory')
    return values

def dataset_report(root, dataset, models, expected_requests=None):
    directory = root / dataset
    lines = [f'# {dataset}: native decode attention/MoE adjacent relations', '',
             'Descriptive output statistics only. Each model uses the same task JSONL. No prediction, task accuracy or throughput experiment.', '']
    completions = {}
    shared_sha=set()
    for model in models:
        base = directory / model
        values=validate_model_results(root,dataset,model,expected_requests)
        shared_sha.add(values['collect']['requests_sha256'])
        summary=values['analysis']
        completions[model] = {'request_count': summary['request_count'], 'n_decode_total': summary['n_decode_total'],
            'analysis_complete_sha256': sha_file(base / 'analysis' / 'complete.json')}
        lines += [f'## {model}', '', (base / 'analysis' / 'report.md').read_text(), '']
    if len(shared_sha)!=1:raise RuntimeError('Models did not use the same shared request JSONL')
    (directory / 'report.md').write_text('\n'.join(lines))
    atomic_json(directory / 'complete.json', {'passed': True, 'dataset': dataset, 'models': completions,
        'report_sha256': sha_file(directory / 'report.md'), 'time': now()})

def run(args):
    root = Path(args.output_dir).resolve()
    if (root/'superseded_by.json').exists():
        raise ValueError('This campaign was superseded by the user; do not resume Qwen3.5')
    if root == Path('/opt/moe/project') or root.is_relative_to(Path('/opt/moe/project/models').resolve()):
        raise ValueError('Use a dedicated results directory outside preserved models and project root')
    root.mkdir(parents=True, exist_ok=True)
    datasets = args.datasets.split(',');models = args.models.split(',');overrides = model_overrides(args)
    if any(x not in DATASETS for x in datasets) or any(x not in ['deepseek', 'qwen35'] for x in models):
        raise ValueError('Unknown dataset or unrequested model; Mixtral is tokenizer-only')
    if datasets != [x for x in ['c4','gsm8k','mbpp'] if x in datasets]:
        raise ValueError('Dataset order must be C4 then GSM8K then MBPP')
    if models != ['deepseek', 'qwen35']:
        raise ValueError('Formal protocol runs both models in order; use smoke for one-model diagnostics')
    if args.requests and len(datasets) != 1:raise ValueError('Custom JSONL requires exactly one --datasets entry')
    configuration = dict(datasets=datasets, models=models, num_requests=args.num_requests,
        seed=args.seed, max_input_tokens=args.max_input_tokens, max_new_tokens=args.max_new_tokens,
        chunk_steps=16, model_overrides=overrides, custom_requests=str(args.requests) if args.requests else None,
        model_sources=MODELS, dataset_sources=DATASETS, epsilon=1e-8, shuffle_repeats=5)
    config_path = root / 'configuration.json'
    if config_path.exists() and read_json(config_path) != configuration:raise RuntimeError('Use a new output directory for changed configuration')
    atomic_json(config_path, configuration)
    with Monitor() as monitor:
        configure_mounts(monitor,args)
        status(root, phase='checking_environment_and_CPU_contracts')
        retry_container(monitor, ['python', '-m', 'unittest', 'discover', '-s', '/opt/moe/project/tests', '-v'], label='all-cpu-tests')
        ensure_metadata(monitor, overrides)
        guard_probe(monitor)
        for dataset in datasets:
            for prerequisite in ['c4','gsm8k','mbpp'][:['c4','gsm8k','mbpp'].index(dataset)]:
                marker = root / prerequisite / 'complete.json'
                if not marker.is_file() or not read_json(marker).get('passed') or set(read_json(marker).get('models', {})) != {'deepseek','qwen35'}:
                    raise RuntimeError('Previous dataset is not complete for both models: ' + prerequisite)
                for required_model in ['deepseek','qwen35']:
                    run_analysis(monitor,root/prerequisite/required_model/'collect',root/prerequisite/required_model/'analysis',args.seed)
                    validate_model_results(root,prerequisite,required_model,args.num_requests)
            result_budget(root)
            if (root / dataset / 'complete.json').exists():
                # Revalidate actual analysis inputs and outputs under CPU limits;
                # do not reload a GPU model solely to reconcile completed work.
                for model in models:run_analysis(monitor, root/dataset/model/'collect', root/dataset/model/'analysis', args.seed)
                dataset_report(root, dataset, models,args.num_requests)
                continue
            status(root, phase='preparing_requests', dataset=dataset)
            if args.requests:
                request_path = root / dataset / 'shared_requests.jsonl'
                command = ['python', '-m', 'moe_am.requestcheck', '--input', str(args.requests),
                    '--output', str(request_path), '--dataset', dataset, '--num-requests', str(args.num_requests),
                    '--max-input-tokens', str(args.max_input_tokens), '--lease-path', str(monitor.path)]
                for key, path in overrides.items():command += ['--model-path', key + '=' + path]
                retry_container(monitor, command, label='custom-request-check')
            else:request_path = prepare_dataset(monitor, dataset, args, overrides)
            for model in models:
                model_path = overrides.get(model, MODELS[model]['path'])
                status(root, phase='ensuring_official_BF16_weights', dataset=dataset, model=model)
                receipt = DATA / 'execution' / f'{model}-weights.complete.json'
                retry_container(monitor, asset_command(monitor, [model], overrides, 'weights', receipt),
                                label=model+'-native-weights', models_writable=True)
                for mode in ['smoke', 'collect']:
                    output = root / dataset / model / mode
                    if (output / 'complete.json').exists():
                        existing = read_json(output / 'complete.json')
                        if not existing.get('passed') or existing['requests_sha256'] != sha_file(request_path):raise RuntimeError('Completed collection identity mismatch')
                        continue
                    status(root, phase=mode, dataset=dataset, model=model)
                    job = dict(dataset=dataset, model_key=model, model_path=model_path,
                        revision=MODELS[model]['revision'], requests_path=str(request_path), output_dir=str(output),
                        run_root=str(root), mode=mode, num_requests=args.num_requests,
                        max_input_tokens=args.max_input_tokens, max_new_tokens=9 if mode=='smoke' else args.max_new_tokens,
                        seed=args.seed, chunk_steps=16, lease_path=str(monitor.path), gpu_memory_gib=34, cpu_memory_gib=48)
                    job_path = root / 'jobs' / f'{dataset}_{model}_{mode}.json'
                    save_job(job_path, job)
                    retry_container(monitor, ['python', '-m', 'moe_am.collector', '--job', str(job_path)],
                                    gpu=True, label=f'{dataset}-{model}-{mode}')
                    if not (output/'complete.json').is_file() or not read_json(output/'complete.json')['passed']:
                        raise RuntimeError('Worker exited without actual collection completion')
                status(root, phase='analyzing', dataset=dataset, model=model)
                run_analysis(monitor, root/dataset/model/'collect', root/dataset/model/'analysis', args.seed)
            dataset_report(root, dataset, models,args.num_requests)
            status(root, phase='dataset_complete', dataset=dataset)
        atomic_json(root/'complete.json', {'passed': True, 'datasets': datasets, 'models': models,
            'scope': 'Only native attention/MoE adjacent layer/token output statistics', 'time': now()})
        status(root, phase='complete', datasets=datasets, models=models)

def configure_mounts(monitor,args):
    default=Path('/opt/moe/project/models').resolve()
    entries={}
    for path in model_overrides(args).values():
        p=Path(path).resolve();p.mkdir(parents=True,exist_ok=True)
        if p.is_relative_to(default) or p.is_relative_to(Path('/opt/moe/project/models')):continue
        entries[str(p)]=(str(p),str(p),True);monitor.model_mount_targets.add(str(p))
    output=Path(args.output_dir).resolve()
    paths=[output]
    if args.output:paths.append(Path(args.output).resolve().parent)
    for p in paths:
        if p.is_relative_to(default) or p.is_relative_to(Path('/opt/moe/project/models')):
            raise ValueError('Output cannot overwrite preserved model directories')
        if p == Path('/opt/moe/project'):raise ValueError('Choose a dedicated output directory rather than the project root')
        p.mkdir(parents=True,exist_ok=True)
        if not p.is_relative_to(DATA) and not p.is_relative_to(Path('/opt/moe/project/data')):
            entries[str(p)]=(str(p),str(p),False)
    for path in [args.requests,args.collection_dir]:
        if path:
            p=Path(path).resolve()
            if not p.exists():raise ValueError('Explicit input does not exist: '+str(p))
            if not p.is_relative_to(DATA) and not p.is_relative_to(Path('/opt/moe/project')):
                if not any(p.is_relative_to(Path(target)) for target in entries):entries[str(p)]=(str(p),str(p),True)
    monitor.extra_mounts=list(entries.values())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run','prepare-prompts','smoke','analyze','status'])
    parser.add_argument('--datasets', default='c4,gsm8k,mbpp');parser.add_argument('--dataset', choices=DATASETS, default='c4')
    parser.add_argument('--models', default='deepseek,qwen35');parser.add_argument('--model-path', action='append', default=[])
    parser.add_argument('--num-requests', type=int, default=64);parser.add_argument('--max-input-tokens', type=int, default=512)
    parser.add_argument('--max-new-tokens', type=int, default=65);parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path, default=DATA/'results'/'run_20261028_v1')
    parser.add_argument('--output', type=Path);parser.add_argument('--requests', type=Path)
    parser.add_argument('--collection-dir', type=Path)
    args = parser.parse_args()
    if args.command in {'run','smoke'} and 'qwen35' in args.models.split(','):
        raise ValueError('Qwen3.5 execution was retired; use the Qwen3 joint campaign')
    for name in ['output_dir','output','requests','collection_dir']:
        value=getattr(args,name)
        if value is not None:setattr(args,name,value.expanduser().resolve())
    signal.signal(signal.SIGTERM, lambda *unused: (_ for _ in ()).throw(KeyboardInterrupt()))
    if args.command == 'status':
        from .status import snapshot_status
        print(json.dumps(snapshot_status(args.output_dir),ensure_ascii=False,indent=2));return
    if args.command == 'run':
        try:run(args)
        except BaseException as exc:
            status(args.output_dir, phase='stopped_error', error=repr(exc));raise
    else:
        with Monitor() as monitor:
            configure_mounts(monitor,args)
            if args.command == 'analyze':
                if not args.collection_dir:parser.error('--collection-dir required')
                run_analysis(monitor,args.collection_dir,args.output_dir,args.seed)
            elif args.command == 'prepare-prompts':
                ensure_metadata(monitor,model_overrides(args));print(prepare_dataset(monitor,args.dataset,args,model_overrides(args)))
            else:
                ensure_metadata(monitor,model_overrides(args));guard_probe(monitor)
                requests = args.requests or prepare_dataset(monitor,args.dataset,args,model_overrides(args))
                for model in args.models.split(','):
                    if model not in ['deepseek','qwen35']:raise ValueError('Mixtral is tokenizer-only')
                    retry_container(monitor,asset_command(monitor,[model],model_overrides(args),'weights',DATA/'execution'/f'{model}-weights.complete.json'),models_writable=True,label=model+'-native-weights')
                    job=dict(dataset=args.dataset,model_key=model,model_path=model_overrides(args).get(model,MODELS[model]['path']),
                        revision=MODELS[model]['revision'],requests_path=str(requests),output_dir=str(args.output_dir/args.dataset/model/'smoke'),
                        run_root=str(args.output_dir),mode='smoke',num_requests=args.num_requests,max_input_tokens=args.max_input_tokens,
                        max_new_tokens=9,seed=args.seed,chunk_steps=16,lease_path=str(monitor.path),gpu_memory_gib=34,cpu_memory_gib=48)
                    path=DATA/'execution'/f'smoke_{args.dataset}_{model}.job.json';atomic_json(path,job)
                    retry_container(monitor,['python','-m','moe_am.collector','--job',str(path)],gpu=True,label='explicit-smoke-'+model)

if __name__ == '__main__':main()
