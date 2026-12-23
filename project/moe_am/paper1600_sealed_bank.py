"""Read the actual sealed 1000-row bank without reissuing old certificates.

The old run froze an explicit source inventory. New, unrelated files added to
the project do not belong to that old inventory; every file which *was* named,
however, and its corresponding snapshot remain mandatory and are rehashed.
This adapter performs no model forward, no GPU initialization and no writes.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re

from .common import digest,read_json,sha_file

PROJECT=Path('/opt/moe/project')
LEGACY=Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
LEGACY_EX=Path('/opt/moe/data/execution/deepseek_coarse1000_layer1_v1')
SAMPLED=Path('/opt/moe/data/results/deepseek_coarse1000_sampled_v1')
SAMPLED_EX=Path('/opt/moe/data/execution/deepseek_coarse1000_sampled_v1')
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
LEGACY_ID='609938dbea7a8ca00caf324a3ba44331792615cd84942b927c0c63e71d9b7807'
SAMPLED_ID='26f828893646036c886fedc529a32ca74a96ec8d984cf8bf3e2f3f23419f39e8'


def _need(ok,message):
    if not ok:raise ValueError(message)


def _file(path):
    p=Path(path);_need(not p.is_symlink() and p.is_file(),'Missing or unsafe evidence: '+str(p));return p


def _digest_config(config):
    return digest({k:v for k,v in config.items() if k!='identity'})


def verify_inventory(sources,live_root,snapshot_root,*,guard=lambda:None):
    """Check every *listed* pair. Additional unrelated source files are allowed."""
    _need(isinstance(sources,dict) and sources,'Source inventory missing')
    for i,(name,want) in enumerate(sorted(sources.items())):
        if i%32==0:guard()
        relative=Path(name)
        _need(not relative.is_absolute() and '..' not in relative.parts and relative.parts
              and isinstance(want,str) and re.fullmatch(r'[0-9a-f]{64}',want), 'Unsafe inventory entry')
        live=_file(Path(live_root)/relative);frozen=_file(Path(snapshot_root)/relative)
        _need(sha_file(live)==want and sha_file(frozen)==want,'Listed source/snapshot changed: '+name)
    return len(sources)


def _owner(proof,root,*,gpu):
    """Verify original owner SHA bindings and actual terminal/release records."""
    _need(isinstance(proof,dict) and proof.get('passed') is True,'Owner proof missing')
    attempt=Path(proof.get('attempt',''))
    _need(not attempt.is_symlink() and attempt.is_dir() and attempt.resolve().is_relative_to(Path(root).resolve()),
          'Unsafe owner attempt')
    for name in ('terminal.json','release.json','complete.json'):
        key=name+'_sha256' if name+'_sha256' in proof else name.removesuffix('.json')+'_sha256'
        _need(sha_file(_file(attempt/name))==proof.get(key),'Owner evidence changed: '+name)
    terminal,release,complete=(read_json(attempt/name) for name in ('terminal.json','release.json','complete.json'))
    _need(type(terminal.get('ExitCode')) is int and terminal['ExitCode']==0
          and terminal.get('Running') is False and type(terminal.get('Pid')) is int and terminal['Pid']==0
          and terminal.get('OOMKilled') is False and release.get('released') is True
          and complete.get('passed') is True and complete.get('GPU') is gpu
          and complete.get('business_revoked') is False
          and (not gpu or release.get('gpu_release',{}).get('verified') is True),
          'Original owner did not complete and release')
    _need(isinstance(release.get('name'),str) and re.fullmatch(r'moe-am-[A-Za-z0-9_-]+',release['name'])
          and complete.get('container')==release['name']
          and isinstance(release.get('container_id'),str) and re.fullmatch(r'[0-9a-f]{64}',release['container_id'])
          and (complete.get('container_id') in (None,release['container_id']))
          and isinstance(release.get('attempt_tag'),str) and re.fullmatch(r'[0-9a-f]{32}',release['attempt_tag'])
          and release.get('creation',{}).get('released') is True
          and release.get('start',{}).get('released') is True,'Owner container/release identity differs')
    return attempt


def _legacy_contract(config):
    from . import coarse1000_layer1_contracts as contracts
    from . import coarse1000_layer1_authorization as authorization
    from . import guard
    auth=config['ordinary_contract_authorization'];identity=auth['identity']
    receipt=_file(LEGACY_EX/'independent_contracts'/(identity+'.json'))
    _need(sha_file(receipt)==auth['receipt_sha256'],'Original independent contract receipt changed')
    r=read_json(receipt)
    _need(r.get('schema')==contracts.SCHEMA and r.get('identity')==identity and r.get('passed') is True
          and r.get('integration_complete') is False and r.get('scientific_stage_complete') is False,
          'Original independent contract receipt invalid')
    job=_file(LEGACY_EX/'jobs'/('independent_contracts_'+identity+'.json'))
    _need(sha_file(job)==r.get('job_sha256'),'Original contract job changed')
    j=read_json(job)
    _need(j.get('sources')==config['sources'] and j==contracts.make_job(config['sources'],j['lease_path'])
          and j.get('identity')==identity and j.get('image')==auth['image'], 'Original contract job identity differs')
    proof=_file(LEGACY/'independent_contracts'/(identity+'.json'))
    _need(sha_file(proof)==r.get('proof_sha256'),'Original contract proof changed')
    p=read_json(proof)
    _need(p.get('schema')==contracts.SCHEMA and p.get('identity')==identity and p.get('passed') is True
          and p.get('cpu_only') is True and p.get('cuda_initialized') is False
          and p.get('integration_complete') is False and p.get('scientific_stage_complete') is False
          and type(p.get('tests_run')) is int and p['tests_run']>0
          and p.get('failures')==p.get('errors')==p.get('skipped')==0
          and p.get('test_modules')==j.get('test_modules'), 'Original contract proof invalid')
    attempt=_owner(r,LEGACY_EX/'guard/attempts',gpu=False)
    for name,key in (('worker.log','log_sha256'),('launch.json','launch_sha256'),
                     ('applied_limits.json','applied_limits_sha256'),('kernel_limits.json','kernel_limits_sha256'),
                     ('kernel_approved.json','approval_sha256')):
        _need(sha_file(_file(attempt/name))==r.get(key),'Contract proof artifact changed: '+name)
    launch=read_json(attempt/'launch.json');release=read_json(attempt/'release.json')
    _need(launch.get('gpu') is False and release.get('name')==launch.get('name')
          and release.get('attempt_tag')==launch.get('attempt_tag')
          and release.get('creation',{}).get('released') is True
          and release.get('start',{}).get('released') is True,'Contract owner/container identity differs')
    argv=launch.get('argv');_need(isinstance(argv,list) and auth['image'] in argv and '--gpus' not in argv
        and 'CUDA_VISIBLE_DEVICES=' in argv and 'moe_am.coarse1000_layer1_contracts' in argv
        and str(job) in argv and '--token' in argv and '--approval' in argv,'Contract launch differs')
    token=argv[argv.index('--token')+1];approval=argv[argv.index('--approval')+1]
    _need(approval==str(attempt/'kernel_approved.json')
          and read_json(attempt/'kernel_approved.json').get('token')==token,'Contract approval differs')
    guard.verify_limits(read_json(attempt/'applied_limits.json'),False)
    authorization._kernel(read_json(attempt/'kernel_limits.json'),guard.DEVICES,gpu=False)


def sealed_identities(*,guard=lambda:None):
    """Read and validate the original source/owner/selection/value chain."""
    from . import coarse_1000_layer1 as study,coarse1000_layer1_worker as old
    from coarse1000_resume_v2 import runner as continuation
    from coarse1000_sampled_v1 import selection_provider as provider

    guard();legacy_path=_file(LEGACY/'run_config.json');legacy=read_json(legacy_path)
    _need(legacy.get('schema')=='coarse1000-layer1-v1' and legacy.get('identity')==LEGACY_ID
          and _digest_config(legacy)==LEGACY_ID and legacy.get('protocol',{}).get('revision')==REVISION,
          'Sealed legacy configuration differs')
    inventory=verify_inventory(legacy.get('sources'),PROJECT,LEGACY_EX/'source'/LEGACY_ID,guard=guard)
    for name,want in legacy['input_manifest_sha256'].items():
        guard();_need(sha_file(_file(name))==want,'Legacy input changed: '+name)
    _legacy_contract(legacy)
    for stage in ('contracts','smoke'):
        _need(study.completed(stage,legacy),'Original stage incomplete: '+stage)
    smoke,_=study.verify_marker('smoke',LEGACY_ID)
    setup=LEGACY/'phases/smoke/setup.json'
    _need(read_json(smoke)['outputs'].get('phases/smoke/setup.json')==sha_file(_file(setup)),
          'Original smoke setup changed')
    model_sha=read_json(setup)['official_proof']['receipt_sha256']
    model_receipt=_file(study.MODEL/'.moe_am_verified.json')
    _need(sha_file(model_receipt)==model_sha and read_json(model_receipt).get('revision')==REVISION,
          'Model receipt changed')
    build,validation=old.manifests();build_sha=sha_file(_file(old.BUILD));valid_sha=sha_file(_file(old.VALIDATION))

    base=LEGACY_EX/'continuation_v2';prior=read_json(_file(base/'config.json'))
    _need(prior.get('schema')=='coarse1000-continuation-v2' and prior.get('identity')==_digest_config(prior)
          and prior.get('legacy_identity')==LEGACY_ID and prior.get('legacy_config_sha256')==sha_file(legacy_path)
          and prior.get('build_manifest_sha256')==build_sha and prior.get('model_revision')==REVISION
          and prior.get('prefix_count')==711 and prior.get('remaining_count')==89,
          'Sealed continuation configuration differs')
    verify_inventory(prior['source_sha256'],PROJECT/'coarse1000_resume_v2',base/'source'/prior['identity'],guard=guard)
    continuation.contract_receipt(prior);owner=continuation.resume_receipt(prior)
    continuation_owner=continuation.RESULT/('owner_receipt_'+prior['identity']+'.json')

    selbase=LEGACY_EX/'selection_v2';parent=read_json(_file(selbase/'config.json'));e=parent.get('evidence',{})
    _need(parent.get('schema')=='coarse1000-select-v2-config-v1' and isinstance(e,dict)
          and e.get('identity')==digest({k:v for k,v in e.items() if k!='identity'})==parent.get('identity')
          and parent.get('legacy_identity')==LEGACY_ID and parent.get('continuation_identity')==prior['identity']
          and parent.get('continuation_owner_sha256')==sha_file(_file(continuation_owner))
          and parent.get('build_manifest_sha256')==build_sha and parent.get('validation_manifest_sha256')==valid_sha
          and parent.get('model_receipt_sha256')==model_sha and e.get('legacy_config_sha256')==sha_file(legacy_path)
          and e.get('smoke_marker_sha256')==sha_file(smoke) and e.get('adapter_sha256')==digest(parent['source_sha256'])
          and e.get('frozen_select_sha256')==legacy['sources']['moe_am/coarse1000_layer1_select.py']
          and e.get('mixed_join_sha256')==parent['source_sha256']['coarse1000_resume_v2/mixed_join.py'],
          'Original parent selection evidence differs')
    verify_inventory(parent['source_sha256'],PROJECT,selbase/'source'/parent['identity'],guard=guard)

    sampled=read_json(_file(SAMPLED/'config.json'))
    _need(sampled.get('schema')=='coarse1000-sampled-gpu-v1' and sampled.get('identity')==SAMPLED_ID
          and _digest_config(sampled)==SAMPLED_ID and sampled.get('settings')==provider.SETTINGS
          and sampled.get('revision')==REVISION and sampled.get('legacy_identity')==LEGACY_ID
          and sampled.get('continuation_identity')==prior['identity']
          and sampled.get('parent_selection_identity')==parent['identity']
          and sampled.get('build_manifest_sha256')==build_sha and sampled.get('validation_manifest_sha256')==valid_sha
          and sampled.get('model_receipt_sha256')==model_sha
          and sampled.get('baseline_sha256')==sha_file(_file(old.OLD))
          and sampled.get('old_checkpoint_sha256')==sha_file(_file(LEGACY/'selection_v2/checkpoint.json')),
          'Sampled configuration provenance differs')
    verify_inventory(sampled['source_sha256'],PROJECT,SAMPLED_EX/'source'/SAMPLED_ID,guard=guard)
    receipt=read_json(_file(SAMPLED/'selection/complete.json'))
    selection=_file(SAMPLED/'selection/selection.json');coverage=_file(SAMPLED/'selection/coverage.json.gz')
    _need(receipt.get('schema')=='coarse1000-sampled-selection-v1' and receipt.get('passed') is True
          and receipt.get('identity')==SAMPLED_ID and receipt.get('selection_sha256')==sha_file(selection)
          and receipt.get('coverage_sha256')==sha_file(coverage),'Sampled selection receipt differs')
    choice=read_json(selection)
    _need(choice.get('passed') is True and choice.get('run_identity')==SAMPLED_ID
          and choice.get('model_revision')==REVISION and choice.get('source_manifest_sha256')==build_sha
          and choice.get('selected_count')==1000 and len(choice.get('representatives',[]))==1000,
          'Sampled selection identity/count differs')
    for phase in ('gpu_selection','gpu_coverage'):_owner(receipt.get(phase),SAMPLED_EX/'guard/attempts',gpu=True)

    values_result=_file(SAMPLED/'supplement/values_result.json');values_owner=read_json(_file(SAMPLED/'supplement/values_owner.json'))
    _need(values_owner.get('schema')=='sampled-values-owner-v1' and values_owner.get('passed') is True
          and values_owner.get('result_sha256')==sha_file(values_result),'Sampled values owner identity differs')
    _owner(values_owner.get('owner'),SAMPLED_EX/'guard/attempts',gpu=True)
    result=read_json(values_result);vc=result.get('values_config',{});vr=result.get('result',{})
    _need(result.get('passed') is True and vc.get('identity')==_digest_config(vc)==values_owner.get('identity')
          and vc.get('schema')=='coarse1000-sampled-values-v1' and vc.get('selection_identity')==SAMPLED_ID
          and vc.get('continuation_identity')==prior['identity'] and vc.get('selection_sha256')==sha_file(selection)
          and vc.get('baseline_sha256')==sampled['baseline_sha256'] and vc.get('build_manifest_sha256')==build_sha
          and vc.get('model_revision')==REVISION and vc.get('downstream_sha256')==sampled['source_sha256']['coarse1000_sampled_v1/downstream.py']
          and vr.get('passed') is True and vr.get('values_identity')==vc['identity']
          and vr.get('selection_sha256')==sha_file(selection) and vr.get('baseline_sha256')==sampled['baseline_sha256']
          and isinstance(vr.get('receipts'),list) and len(vr['receipts'])==vr.get('request_count'),
          'Sampled value configuration/result differs')
    return {'legacy':legacy,'continuation':prior,'continuation_owner':owner,'parent_selection':parent,
            'sampled':sampled,'selection_path':selection,'selection_sha256':sha_file(selection),
            'values_config':vc,'values_result':vr,'build':build,'validation':validation,
            'model_receipt_sha256':model_sha,'listed_legacy_sources':inventory}


@contextmanager
def load_banks(*,guard,budget):
    """Yield the selected immutable bank with original ``load_banks`` geometry.

    The returned dictionary has the original ``candidate`` tuple
    (arrays, source coordinates, audit). The second through fifth return
    values are the build/validation manifests, embedding audit and embedding
    view; the view is valid only inside this context. There is no baseline
    duplicate, monkey-patch, new GPU tensor or new history copy.
    """
    _need(callable(guard) and callable(budget),'Explicit resource callbacks required')
    import torch
    from safetensors import safe_open
    from . import coarse_1000_layer1 as study,coarse1000_layer1_worker as old
    from . import coarse1000_layer1_eval as core
    from .coarse1000_layer1_eval_worker import (read_sidecar,embedding_table,
                                                 selection_coordinates,_checked_file)
    from coarse1000_resume_v2 import resume,runner as continuation
    from coarse1000_sampled_v1 import downstream
    from coarse1000_validation_v2.bank import gather

    guard();budget(2<<20);chain=sealed_identities(guard=guard)
    build,validation=chain['build'],chain['validation']
    core.validate_disjoint(build,validation);rows=build['traces'];resume._manifest(rows)
    selected=selection_coordinates(chain['selection_path'],build,chain['sampled']['build_manifest_sha256'],old_prefix=False)
    _need(len(selected)==1000,'The current candidate bank must contain exactly1000 selected records')
    old_identity={'model_revision':REVISION,'run_identity':chain['legacy']['identity'],'phase':'build_keys'}
    old_dir=LEGACY/'supplement/build_keys';new_dir=LEGACY/'supplement/build_keys_v2'
    owner=chain['continuation_owner'];prior=chain['continuation']
    proof=continuation.RESULT/('worker_complete_'+prior['identity']+'_'+owner['attempt_id']+'.json')
    result=read_json(_file(proof))['result'];binding=result['binding']
    resume_index={r['id']:r for r in result['receipt_index']}
    value_index={r['request_id']:r for r in chain['values_result']['receipts']}
    _need(len(value_index)==len(chain['values_result']['receipts']),'Duplicate sampled value receipt')
    info={'model_revision':REVISION,'selection_sha256':chain['selection_sha256'],
          'baseline_sha256':chain['sampled']['baseline_sha256']}
    value_identity=chain['values_config']['identity']

    # The values owner sealed the complete old/new union, not merely the
    # candidate-bank subset. Verify every bound receipt and source coordinate
    # before using any of the saved dense-FFN values.
    by_id={row['id']:row for row in rows}
    for rid,item in value_index.items():
        guard();row=by_id.get(rid)
        _need(row is not None and item['source_trace_sha256']==row['trace_sha256'],
              'Sampled m0 union contains an unknown source')
        ident=downstream.value_binding(info,row,value_identity)
        _,receipt_path=downstream._paths(downstream.DATA,rid)
        _need(sha_file(_file(receipt_path))==item['receipt_sha256'],'Sampled m0 union receipt SHA changed')
        t,_=downstream.read_value(row,ident,guard=guard)
        _,ids=old._source_coordinates(row,guard);steps=t['decode_steps']
        _need(steps.tolist()==item['decode_steps'] and torch.equal(t['input_token_ids'],ids[steps])
              and tuple(t['dense_m0'].shape)==(len(steps),2048)
              and bool(torch.isfinite(t['dense_m0'].float()).all().item()),
              'Sampled m0 union token coordinates or native values differ')

    def tensor_bytes(t):return t.contiguous().view(torch.uint8).numpy().tobytes()
    old_fields=('decode_steps','input_token_ids','keys_a1','flags_1',
                'embedding_new_ids','embedding_new_keys','embedding_sha256')
    new_fields=('decode_steps','input_token_ids','keys_a1','keys_e1','flags_1','diagnostics_json')
    def old_tensors(row):return read_sidecar(old_dir,row['id'],old_identity,fields=old_fields,guard=guard)[0]
    def legacy_fragment(row):
        t=old_tensors(row);steps,ids=old._source_coordinates(row,guard)
        _need(torch.equal(t['decode_steps'],steps) and torch.equal(t['input_token_ids'],ids),
              'Original layer1 sidecar token coordinates differ')
        nt,kk,hh=t['embedding_new_ids'],t['embedding_new_keys'],t['embedding_sha256'];n=int(nt.numel())
        _need(nt.dtype==torch.int64 and tuple(nt.shape)==(n,) and kk.dtype==torch.float32
              and tuple(kk.shape)==(n,64) and hh.dtype==torch.uint8 and tuple(hh.shape)==(n,32),
              'Original layer1 embedding dictionary differs')
        return {'decode_steps':steps.tolist(),'input_token_ids':ids.tolist(),
                'embedding_first_occurrences':[(int(x),tensor_bytes(hh[i]),tensor_bytes(kk[i]))
                                               for i,x in enumerate(nt.tolist())]}
    def legacy(row):return {k:v.numpy() for k,v in old_tensors(row).items()}
    def resumed(row):
        item=resume_index.get(row['id'])
        _need(item is not None and item['source_sha256']==row['trace_sha256'],'Resumed source identity differs')
        ident={**binding,'request_id':row['id'],'source_trace_sha256':row['trace_sha256']}
        found=old._existing_receipt(new_dir,row,ident,guard)
        _need(found is not None and sha_file(found[1])==item['receipt_sha256'],'Resumed sidecar receipt differs')
        t,_=read_sidecar(new_dir,row['id'],ident,fields=new_fields,guard=guard)
        return {k:v.numpy() for k,v in t.items()}
    def selected_values(row):
        item=value_index.get(row['id'])
        _need(item is not None and item['source_trace_sha256']==row['trace_sha256'],'Sampled m0 source differs')
        ident=downstream.value_binding(info,row,value_identity)
        _,receipt_path=downstream._paths(downstream.DATA,row['id'])
        _need(sha_file(_file(receipt_path))==item['receipt_sha256'],'Sampled m0 receipt SHA changed')
        t,_=downstream.read_value(row,ident,guard=guard)
        _need(t['decode_steps'].tolist()==item['decode_steps'],'Sampled m0 saved coordinate list differs')
        return {'decode_steps':t['decode_steps'].numpy(),'input_token_ids':t['input_token_ids'].numpy(),
                'dense_m0':t['dense_m0'].contiguous().view(torch.uint16).numpy()}
    def source_ids(row):
        path=_checked_file(row['trace_path'],row['trace_sha256'],old.BUILD.parent/'traces',guard)
        with safe_open(str(path),framework='np') as f:return f.get_tensor('input_token_ids')
    guard();budget(2<<20)
    with embedding_table(str(Path(study.MODEL).resolve()),chain['model_receipt_sha256'],guard=guard) as (embedding,embed_audit):
        def embedding_bytes(token):
            guard();_need(0<=token<embedding.shape[0],'Token outside embedding vocabulary')
            return tensor_bytes(embedding[token])
        catalog=resume.restore_prefix(rows,legacy_fragment,embedding_bytes,guard)
        side=gather(selected,rows,legacy_catalog=catalog,load_legacy=legacy,load_resumed=resumed,
                    load_values=selected_values,load_source_ids=source_ids,guard=guard)
        arrays,coordinates,audit=core.load_reference_bank(chain['selection_path'],side,old_prefix=False,guard=guard)
        _need(selected==coordinates and len(coordinates)==1000,'Loaded candidate coordinate order differs')
        audit=dict(audit, sealed_legacy_identity=chain['legacy']['identity'],
                   sealed_selection_identity=chain['sampled']['identity'],
                   sealed_values_identity=value_identity, selection_sha256=chain['selection_sha256'])
        guard();yield {'candidate':(arrays,coordinates,audit)},build,validation,embed_audit,embedding
