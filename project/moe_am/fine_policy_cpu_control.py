"""Guarded, resumable CPU-only 2500/500 policy experiment controller.

This module never starts on import. Explicit phases use the existing platform
guard and request-sealed replays; it does not modify the GPU model or site.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import coarse2500_prepare as prep
from . import wildchat_400_capture_control as capture

ROOT=prep.ROOT
EX=prep.EX
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
MANIFEST=ROOT/'request_manifest.json'
BANK=ROOT/'bank'
WORK=ROOT/'policy_cpu'
PLAN=EX/'policy_cpu_plan.json'
LOCK=WORK/'policy_lock.json'
QUALITY=WORK/'quality'
TIMINGS=[WORK/f'timing{i}' for i in range(3)]
SOURCES=('moe_am/fine_policy_cpu_control.py','moe_am/fine_policy_cpu_report.py',
         'moe_am/fine_policy_stream.py','moe_am/fine_replacement_policy.py',
         'tests/test_fine_policy_stream.py','tests/test_fine_replacement_policy.py',
         'moe_am/coarse_2500_adapter.py','moe_am/coarse_2500_bank.py',
         'moe_am/fine_lossless_store.py','moe_am/fine_sim_lru_replay.py',
         'moe_am/wildchat_oneahead_replay.py','moe_am/prefetch_residual_native.py',
         'moe_am/prefetch_residual_native.cpp','moe_am/wildchat_400_capture_control.py',
         'moe_am/coarse_replay.py','moe_am/local_single_cpu_core.py',
         'moe_am/gamma_async_cpu_index.py','moe_am/history_bitwidth_native.py',
         'moe_am/history_bitwidth_kernel.cpp','moe_am/cpu_native_kernel.cpp',
         'tests/test_fine_policy_cpu_control.py')


def source_closure(seeds=SOURCES):
    """Freeze project-local relative imports, including imports inside methods.

    Import-by-string entry points and C++ kernels are explicit seeds. Other
    runtime packages are provided by the fixed image, not silently copied.
    """
    pending=list(seeds);seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        path=prep.PROJECT/name
        if not path.is_file():raise ValueError('Missing frozen dependency: '+name)
        seen.add(name)
        if not name.startswith('moe_am/') or path.suffix!='.py':continue
        tree=ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node,ast.ImportFrom):continue
            candidates=[]
            if node.level==1:
                if node.module:candidates.append(node.module)
                else:candidates.extend(alias.name for alias in node.names)
            elif node.level==0 and node.module and node.module.startswith('moe_am.'):
                candidates.append(node.module[len('moe_am.'):])
            for module in candidates:
                relative='moe_am/'+module.replace('.','/')+'.py'
                if (prep.PROJECT/relative).is_file() and relative not in seen:pending.append(relative)
    return sorted(seen)


def hashes():return {name:sha_file(prep.PROJECT/name) for name in source_closure()}


def model_gate_identity(model=MODEL):
    """SHA the 52 BF16 tensors actually read, without scanning 28 GB shards."""
    model=Path(model).resolve(strict=True)
    cfg=read_json(model/'config.json');weights=read_json(model/'model.safetensors.index.json')['weight_map']
    hidden=int(cfg['hidden_size']);experts=int(cfg['n_routed_experts'])
    by_shard={}
    for layer in range(1,27):
        for tail in ('post_attention_layernorm.weight','mlp.gate.weight'):
            key=f'model.layers.{layer}.{tail}';name=weights.get(key)
            if not isinstance(name,str) or Path(name).name!=name:raise ValueError('Unsafe or missing gate shard')
            by_shard.setdefault(name,[]).append(key)
    tensors={}
    for name,keys in sorted(by_shard.items()):
        path=model/name
        if path.is_symlink() or not path.is_file():raise ValueError('Missing or symlinked weight shard')
        before=path.stat()
        with path.open('rb') as f:
            raw=f.read(8)
            if len(raw)!=8:raise ValueError('Truncated safetensors header length')
            length=struct.unpack('<Q',raw)[0]
            if length<=0 or length>100_000_000:raise ValueError('Unsafe safetensors header size')
            header_raw=f.read(length)
            if len(header_raw)!=length:raise ValueError('Truncated safetensors header')
            header=json.loads(header_raw);base=8+length
            for key in sorted(keys):
                info=header[key];shape=[hidden] if key.endswith('layernorm.weight') else [experts,hidden]
                a,b=info['data_offsets'];expected=2*hidden*(1 if len(shape)==1 else experts)
                if info['dtype']!='BF16' or info['shape']!=shape or type(a)!=int or type(b)!=int \
                        or a<0 or b-a!=expected or base+b>before.st_size:
                    raise ValueError('Unexpected gate tensor metadata: '+key)
                f.seek(base+a);h=hashlib.sha256();remaining=expected
                while remaining:
                    data=f.read(min(remaining,1<<20))
                    if not data:raise ValueError('Truncated gate tensor: '+key)
                    h.update(data);remaining-=len(data)
                tensors[key]={'shard':name,'dtype':'BF16','shape':shape,'sha256':h.hexdigest()}
        after=path.stat()
        if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)!= \
           (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns):
            raise ValueError('Weight shard changed while reading selected tensors')
    return {'tensor_count':len(tensors),'tensors':tensors,'sha256':digest(tensors),
            'method':'exact original BF16 gamma and gate byte ranges, not entire model shards'}


def native_identities():
    builds=(Path('/opt/moe/data/execution/deepseek_history_bitwidth_v1/native_build/build.json'),
            Path('/opt/moe/data/execution/deepseek_prefetch_residual_fused_v1/native/build.json'))
    result={}
    for path in builds:
        receipt=read_json(path);binary=Path(receipt['extension']).resolve(strict=True)
        if not receipt.get('passed') or binary.parent!=path.parent.resolve() \
                or sha_file(binary)!=receipt['extension_sha256']:
            raise ValueError('CPU native extension identity differs')
        result[str(path)]={'receipt_sha256':sha_file(path),'binary':str(binary),
                           'binary_sha256':receipt['extension_sha256']}
    return result


def _json_once(path,value):
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen plan or job differs: '+str(path))
    else:atomic_json(path,value)


def prepare_plan():
    """Bind existing inputs and sources. No inference, model loading or guard."""
    from . import fine_policy_stream as stream
    capture.budget(4<<20)
    if not read_json(EX/'review_complete.json').get('passed'):
        raise ValueError('Fresh request review missing')
    if not read_json(ROOT/'collection/new40/complete.json').get('passed'):
        raise ValueError('Fresh real traces incomplete')
    manifest=read_json(MANIFEST);rows=manifest.get('requests')
    if not isinstance(rows,list) or len(rows)!=400 or not manifest.get('passed'):
        raise ValueError('Sealed 400-request real trace manifest required')
    ordered=stream.ordered_rows(rows)
    if sum(r['analysis_split']==stream.EXPLORATION for r in ordered)!=360:
        raise ValueError('Expected exactly 360 exploration requests')
    bank_sha=sha_file(BANK/'manifest.json');config_sha=sha_file(MODEL/'config.json')
    index_sha=sha_file(MODEL/'model.safetensors.index.json')
    model_gates=model_gate_identity(MODEL);native=native_identities()
    common={'schema':stream.SCHEMA,'request_manifest':str(MANIFEST),
            'request_manifest_sha256':sha_file(MANIFEST),'bank_path':str(BANK),
            'bank_manifest_sha256':bank_sha,'bank_loader':'moe_am.coarse_2500_adapter:load_bank',
            'model_path':str(MODEL),'model_config_sha256':config_sha,
            'model_revision':stream.MODEL_REVISION,
            'model_identity':digest({'revision':stream.MODEL_REVISION,'config':config_sha,
                                     'index':index_sha,'gate_tensors':model_gates['sha256']}),
            'seed':17}
    jobs={}
    for suffix,phase,out,round_index in [('quality','quality',QUALITY,None)]+[
            (f'timing{i}','timing',TIMINGS[i],i) for i in range(3)]:
        base={**common,'phase':phase,'output':str(out)}
        if round_index is not None:base.update(round=round_index,warmup_steps=8)
        jobs[suffix+'_explore']={**base,'stop_after':360}
        jobs[suffix+'_full']={**base,'policy_lock':str(LOCK)}
    plan={'schema':'fine500-guarded-cpu-plan-v1','sources':hashes(),'manifest_sha256':sha_file(MANIFEST),
          'bank_manifest_sha256':bank_sha,'model_index_sha256':index_sha,'model_config_sha256':config_sha,
          'model_gate_tensors':model_gates,'cpu_native_extensions':native,'jobs':jobs,
          'stage_order':['quality_explore','timing0_explore','timing1_explore','timing2_explore',
                         'lock','quality_full','timing0_full','timing1_full','timing2_full','report'],
          'confirmation':'40 fresh requests after 360 exploration; state continuous, not independent empty-cache',
          'capacity':{'coarse':2500,'fine':500},'gpu_forward':False}
    _json_once(PLAN,plan)
    return plan


def _verify_plan():
    plan=read_json(PLAN)
    if plan['sources']!=hashes() or plan['manifest_sha256']!=sha_file(MANIFEST) \
            or plan['bank_manifest_sha256']!=sha_file(BANK/'manifest.json') \
            or plan['model_index_sha256']!=sha_file(MODEL/'model.safetensors.index.json') \
            or plan['model_config_sha256']!=sha_file(MODEL/'config.json') \
            or plan['model_gate_tensors']!=model_gate_identity(MODEL) \
            or plan['cpu_native_extensions']!=native_identities():
        raise ValueError('Frozen plan, input, bank or source identity changed')
    return plan


def worker(stage,lease):
    """Inside admitted fixed-image CPU worker only; never creates a guard."""
    from . import fine_policy_stream as stream
    check_lease(lease);capture.budget(1<<20);plan=_verify_plan()
    if stage in plan['jobs']:
        result=stream.execute_job(plan['jobs'][stage],lease=lease)
    elif stage=='lock':
        result=(stream._verify_policy_lock(LOCK,read_json(QUALITY/'binding.json')) if LOCK.exists()
                else stream.create_policy_lock(LOCK,QUALITY,TIMINGS))
    elif stage=='report':
        from .fine_policy_cpu_report import generate
        result=generate(QUALITY,TIMINGS,LOCK,WORK/'report',lease=lease)
    else:raise ValueError('Unknown CPU stage')
    check_lease(lease);_verify_plan();capture.budget();return result


def _stage_artifact(stage):
    if stage=='lock':return LOCK
    if stage=='report':return WORK/'report/complete.json'
    prefix,kind=stage.rsplit('_',1)
    folder=QUALITY if prefix=='quality' else TIMINGS[int(prefix[-1])]
    return folder/('exploration_complete.json' if kind=='explore' else 'complete.json')


def launch(stage):
    """Run exactly one bounded guarded CPU container and seal its receipt."""
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    plan=_verify_plan();capture.budget(4<<20)
    if stage!='contracts':
        contracts=read_json(EX/'policy_cpu_contracts.json')
        if not contracts.get('passed') or contracts['sources']!=plan['sources']:
            raise ValueError('Matching fixed-image CPU contracts required')
        stage_order=plan['stage_order']
        if stage not in stage_order:raise ValueError('Unknown stage')
        for prior in stage_order[:stage_order.index(stage)]:
            previous=read_json(EX/('policy_cpu_'+prior+'.json'))
            if not previous.get('passed') or previous.get('artifact_sha256')!=sha_file(_stage_artifact(prior)):
                raise ValueError('A prior stage has not been sealed: '+prior)
    seal=EX/('policy_cpu_'+stage+'.json')
    if seal.exists():
        value=read_json(seal)
        if value['sources']!=plan['sources'] or (stage!='contracts' and
                value['artifact_sha256']!=sha_file(_stage_artifact(stage))):
            raise ValueError('Sealed stage has changed')
        return value
    before=hashes();old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,capture.budget
    try:
        with installed(evidence_path=EX/('policy_cpu_'+stage+'_ownership.json')),shared.guarded() as guard:
            guard.RUN_LIMIT=capture.CAP
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EX,poll=1) as monitor:
                configure(monitor,ROOT,MODEL)
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                     'OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
                if stage=='contracts':
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "s=unittest.TestLoader().loadTestsFromNames(['test_fine_policy_stream','test_fine_replacement_policy','test_fine_policy_cpu_control']);"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(s).wasSuccessful())")
                    argv=env+['python3','-c',code]
                else:
                    argv=env+['python3','-m','moe_am.fine_policy_cpu_control','worker',
                              '--stage',stage,'--lease',str(monitor.path)]
                attempt=run_cpu_container(monitor,argv,label='fine500-cpu-'+stage)
        if not usable(attempt,False) or hashes()!=before:
            raise RuntimeError('CPU worker, source or resource release verification failed')
        artifact=_stage_artifact(stage) if stage!='contracts' else None
        if artifact is not None and not read_json(artifact).get('passed'):
            raise ValueError('Worker did not publish a successful stage artifact')
        receipt={'passed':True,'stage':stage,'sources':before,'attempt':str(attempt),
                 'artifact_sha256':sha_file(artifact) if artifact else None,
                 'worker_sha256':sha_file(attempt/'worker.log'),
                 'release_sha256':sha_file(attempt/'release.json'),'budget':capture.budget(),'at':now()}
        atomic_json(seal,receipt);return receipt
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('plan','contracts','run','status','worker'))
    parser.add_argument('--stage');parser.add_argument('--lease')
    args=parser.parse_args()
    if args.command=='worker':
        if not args.stage or not args.lease:raise ValueError('Worker requires admitted stage and lease')
        result=worker(args.stage,args.lease)
    elif args.command=='plan':result=prepare_plan()
    elif args.command=='contracts':result=launch('contracts')
    elif args.command=='run':
        plan=_verify_plan()
        if args.stage:result=launch(args.stage)
        else:
            for phase in plan['stage_order']:launch(phase)
            result={'passed':True,'stages':plan['stage_order']}
    else:
        result={'plan':PLAN.exists(),'policy_lock':LOCK.exists(),
                'stage_receipts':[p.name for p in EX.glob('policy_cpu_*.json') if not p.name.endswith('_ownership.json')],
                'budget':capture.budget()}
    print(result,flush=True)


if __name__=='__main__':main()
