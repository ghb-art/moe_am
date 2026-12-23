"""Pin and verify process-local torch reduction settings for later workers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import runpy
import sys

from .common import BusinessBusy,atomic_json,check_lease,now,read_json


def settings():
    import torch
    matmul=torch.backends.cuda.matmul
    result={'torch':str(torch.__version__),'cuda':torch.version.cuda,
            'bf16_reduced_precision_reduction':getattr(matmul,'allow_bf16_reduced_precision_reduction',None),
            'fp16_reduced_precision_reduction':getattr(matmul,'allow_fp16_reduced_precision_reduction',None)}
    return json.loads(json.dumps(result))


def main():
    p=argparse.ArgumentParser();p.add_argument('--capture-job');p.add_argument('--settings');p.add_argument('--module');p.add_argument('--job')
    a=p.parse_args();current=settings()
    if a.capture_job:
        job=read_json(a.capture_job);root=Path(job['output_dir']).resolve();check_lease(job['lease_path'])
        if root!=Path('/opt/moe/data/results/local_cross_layer_noextra_v1').resolve():raise ValueError('Incorrect output root')
        data={'passed':True,'settings':current,'recorded_at':now(),
              'historical_comparison':'Previous A did not record BF16 reduction explicitly; same pinned image and source defaults are the available evidence.'}
        path=root/'precision_settings.json'
        if path.exists():
            old=read_json(path)
            if not old.get('passed') or old.get('settings')!=current:raise ValueError('Frozen torch reduction settings differ')
        else:atomic_json(path,data)
        print(json.dumps(data,ensure_ascii=False));return
    if not a.settings or not a.module or not a.job:raise ValueError('Worker settings, module and job required')
    saved=read_json(a.settings)
    if not saved.get('passed') or saved.get('settings')!=current:raise RuntimeError('Torch reduction settings differ from pinned baseline')
    sys.argv=[a.module,'--job',a.job]
    runpy.run_module(a.module,run_name='__main__')


if __name__=='__main__':
    try:main()
    except BusinessBusy:raise SystemExit(75)
