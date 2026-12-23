"""Record and enforce the pinned runtime without loading model weights."""
import argparse
import importlib
import importlib.metadata
import platform
import sys

from .common import BusinessBusy, atomic_json, check_lease, now
from .joint_spec import BASE_IMAGE

PINNED={'torch':'2.11.0','transformers':'5.14.1','accelerate':'1.12.0',
        'matplotlib':'3.10.8','pyarrow':'22.0.0','numpy':'2.3.5','safetensors':'0.8.0'}
PINNED_TORCH_RUNTIME={'torch':'2.11.0+cu130','torch_cuda':'13.0'}


def verify_versions():
    """Distribution metadata and the imported CUDA build are distinct proofs."""
    versions={name:importlib.metadata.version(name) for name in PINNED}
    if versions!=PINNED:
        raise RuntimeError('Pinned distribution versions differ: '+str(versions))
    # Importing Torch reads its compiled build identity; this does not load
    # model weights, allocate a CUDA tensor or initialize a GPU context.
    torch=importlib.import_module('torch')
    runtime={'torch':str(torch.__version__),'torch_cuda':torch.version.cuda}
    if runtime!=PINNED_TORCH_RUNTIME:
        raise RuntimeError('Pinned Torch/CUDA runtime versions differ: '+str(runtime))
    return versions,runtime


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--lease-path',required=True)
    a=p.parse_args()
    try:
        check_lease(a.lease_path)
        versions,runtime=verify_versions()
        distributions=sorted([{'name':d.metadata.get('Name','unknown'),'version':d.version}
                              for d in importlib.metadata.distributions()],key=lambda x:(x['name'].lower(),x['version']))
        check_lease(a.lease_path)
        effective=dict(versions,torch=runtime['torch'])
        atomic_json(a.output,{'passed':True,'recorded_at':now(),'base_image':BASE_IMAGE,'python':sys.version,
            'architecture':platform.machine(),'pinned_effective_versions':effective,
            'pinned_distribution_versions':versions,'pinned_runtime_versions':runtime,
            'visible_distributions_including_shadowed_base':distributions,'model_weights_loaded':False})
        print({'runtime_verified':True,'pinned_distribution_versions':versions,
               'pinned_runtime_versions':runtime},flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__=='__main__':main()
