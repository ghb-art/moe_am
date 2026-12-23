"""Post-run CUDA kernel contracts against an independent CPU/Torch oracle.

No model or history copy is loaded. Synthetic fixed fixtures are correctness
checks, not accuracy/performance observations. Standalone guard waits for the
primary campaign and never launches alongside its GPU workers.
"""
from __future__ import annotations
import argparse
import json
import time
from .common import atomic_json,check_lease,now,read_json,sha_file
from .local_split_prediction import ROOT,EXECUTION,verify,guard_namespace

def fixture(job):
    import torch
    from .local_single_device import LayerRows
    from .local_split_core import empty_online
    from .local_split_kernels import match_branch,gather_value,compose
    c=verify();check_lease(job['lease_path'])
    if c['identity']!=job['identity']:raise ValueError('Fixture identity changed')
    torch.manual_seed(17);results=[]
    def case(name,change=None,completed=0):
        q=torch.randn(64);q=q-q.mean();q=q/q.norm()
        a=torch.randn(35,64);a=a-a.mean(1,keepdim=True);a=a/a.norm(dim=1,keepdim=True)
        a[1]=q;a[33]=q;m=-a
        off=LayerRows(a,m,torch.randn(35,2048).bfloat16(),torch.randn(35,2048).bfloat16(),
            *[torch.ones(35,dtype=torch.bool) for _ in range(4)])
        on=empty_online(torch,64,64,2048,'cpu');allowed=torch.ones(35,dtype=torch.bool)
        ro=torch.arange(35,dtype=torch.long)*2;rn=torch.arange(64,dtype=torch.long)*2+1
        if change is not None:change(off,on,allowed,q)
        gpu_off=LayerRows(**{k:v.cuda() for k,v in vars(off).items()})
        gpu_on=LayerRows(**{k:v.cuda() for k,v in vars(on).items()})
        for branch in ('a','m'):
            ref=match_branch(off,on,allowed,ro,rn,completed,int(allowed.sum()),q,branch,backend='torch')
            got=match_branch(gpu_off,gpu_on,allowed.cuda(),ro.cuda(),rn.cuda(),completed,int(allowed.sum()),q.cuda(),branch)
            scalar=lambda r:[int(x.item()) for x in (r.area,r.index,r.count,r.reason)]
            if scalar(ref)!=scalar(got):raise AssertionError(name+' '+branch+' CUDA/CPU selection or mask differs')
            if not torch.allclose(ref.key,got.key.cpu(),atol=1e-6,rtol=1e-6):raise AssertionError('Query normalisation differs')
            if int(ref.reason)==0 and abs(float(ref.score)-float(got.score))>1e-5:raise AssertionError('Cosine numerical error')
            rv=gather_value(off,on,ref,branch);gv=gather_value(gpu_off,gpu_on,got,branch).cpu()
            if not torch.equal(rv,gv):raise AssertionError('Returned BF16 value differs')
            results.append({'case':name,'branch':branch,'passed':True,'area_index_count_reason':scalar(got)})
    case('different_rows_and_cross_block_exact_ties')
    case('zero_query',lambda o,n,a,q:q.zero_())
    case('nonfinite_query',lambda o,n,a,q:q.fill_(float('nan')))
    case('no_eligible_history',lambda o,n,a,q:a.zero_())
    def value_invalid(o,n,a,q):
        o.attention_value_valid[[1,33]]=False;o.attention_value[[1,33]]=float('nan')
    case('branch_specific_nonfinite_value_exclusion',value_invalid)
    case('one_branch_all_invalid',lambda o,n,a,q:o.old_moe_valid.zero_())
    case('zero_value_remains_eligible',lambda o,n,a,q:o.attention_value.zero_())
    def online(o,n,a,q):
        a.zero_()
        for i in (0,1,2):
            n.attention_key[i]=q;n.old_moe_key[i]=q;n.attention_valid[i]=True;n.old_moe_valid[i]=True
            n.attention_value_valid[i]=True;n.moe_value_valid[i]=True
    case('first_decode_and_future_rows_excluded',online,completed=2)
    z=torch.ones(2048,device='cuda',dtype=torch.bfloat16)*3e38
    out,bad=compose(z,z,z)
    if not bool(bad) or not torch.equal(out,z):raise AssertionError('CUDA BF16 nonfinite state fallback')
    torch.cuda.synchronize();check_lease(job['lease_path'])
    folder=ROOT/'gpu_contracts';folder.mkdir(exist_ok=True)
    result={'passed':True,'identity':c['identity'],'tests':results,'compose_overflow_fallback':True,
        'source_sha256':sha_file(__file__),'not_performance_or_model_accuracy':True,'completed_at':now()}
    atomic_json(folder/'result.json',result);return result

def guarded():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    while True:
        s=read_json(ROOT/'status.json')
        if s['phase']=='complete':break
        if s['phase']=='stopped_error':raise RuntimeError('Primary campaign failed; no extra GPU fixture launched')
        time.sleep(10)
    c=verify()
    with guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL);monitor.wait(gpu=True)
        job={'identity':c['identity'],'lease_path':str(monitor.path)}
        p=EXECUTION/'jobs/gpu_contracts.json';atomic_json(p,job)
        with installed(guard,EXECUTION/'gpu_contract_exit.json',lambda:guard.guard.running_allowed(monitor.state)):
            attempt=guard.run_gpu_container(monitor,['env','-u','OMP_WAIT_POLICY','python3','-m',
                'moe_am.local_split_gpu_contracts','--job',str(p)],label='local-split-gpu-contracts')
        atomic_json(ROOT/'gpu_contracts/guard_receipt.json',{'passed':True,'attempt':str(attempt),
            'complete_sha256':sha_file(attempt/'complete.json'),'release_sha256':sha_file(attempt/'release.json'),
            'result_sha256':sha_file(ROOT/'gpu_contracts/result.json'),'completed_at':now()})
    return {'passed':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--job');a=p.parse_args()
    print(json.dumps(fixture(read_json(a.job)) if a.job else guarded(),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
