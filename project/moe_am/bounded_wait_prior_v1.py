"""CPU-only exact FP64 prior from 45 non-evaluation native trajectories."""
from pathlib import Path
from .cache_layer_demand_loo_v1 import truncated_identity
from .cache_temporal_feature_diagnostic_v1 import per_document_frequency,training_prior
from .cache_truncated_layer_eviction_v1 import checked_spec
from .common import atomic_json,check_lease,digest,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT
from .pinned_hot_trace_audit import MANIFEST,checked_sha,read_native_ids,select_training,verify_manifest_bindings
from .prefill_oracle_lower_bound_v2 import validate_guard_root,commit_partial

ROOT=Path('/opt/moe/data/results/bounded_wait_prior_v1')
EXECUTION=Path('/opt/moe/data/execution/bounded_wait_prior_v1')


def input_identity():
    """Read native metadata for training only; never open held-out traces."""
    config_path=TIMING_ROOT/'run_config.json';config=read_json(config_path);manifest=read_json(MANIFEST)
    if (digest({k:v for k,v in config.items() if k!='identity'})!=config.get('identity')
            or config.get('inputs',{}).get(str(MANIFEST))!=sha_file(MANIFEST)):
        raise ValueError('Native manifest/config identity differs')
    verify_manifest_bindings(manifest,config['inputs']);train,excluded=select_training(manifest['traces'],manifest['timing_request_ids'])
    if len(train)!=45 or len(excluded)!=5:raise ValueError('Expected 45 training and five excluded documents')
    entries={}
    for item in train:
        path=Path(item['trace_path']);meta=Path(item['metadata_path'])
        if any(p.is_symlink() or not p.is_file() for p in (path,meta)) or sha_file(meta)!=item['metadata_sha256']:
            raise ValueError('Native training metadata differs')
        info=path.stat();entries[item['id']]={'trace_path':str(path),'trace_sha256':item['trace_sha256'],
            'metadata_path':str(meta),'metadata_sha256':item['metadata_sha256'],'document_group':item['document_group'],
            'device':info.st_dev,'inode':info.st_ino,'bytes':info.st_size,'mtime_ns':info.st_mtime_ns}
    if len(entries)!=45:raise ValueError('Duplicate training identity')
    truncated=truncated_identity()
    if read_json(Path('/opt/moe/data/results/cache_truncated_layer_eviction_v1/summary.json'))['source']['timing_config_sha256']!=sha_file(config_path):
        raise ValueError('Prior candidate used another training source')
    return {'spec_sha256':checked_spec(),'manifest_sha256':sha_file(MANIFEST),'timing_config_sha256':sha_file(config_path),
        'truncated':truncated,'training':entries,'excluded':[{'id':r['id'],'document_group':r['document_group']} for r in excluded]}


def build_prior(traces,groups):
    if len(traces)!=45 or set(traces)!=set(groups):raise ValueError('Expected 45 native training requests')
    frequencies=per_document_frequency(traces);raw=training_prior(frequencies,groups,list(traces))
    # All arithmetic uses Python float (binary64); no FP32 conversion.
    return [[(45*layer[expert]+5*(6/64))/50 for expert in range(64)] for layer in raw]


def run(lease):
    from .history_v2_budget import v2_budget
    if not lease:raise ValueError('CPU guard lease required')
    check_lease(lease);validate_guard_root(ROOT);v2_budget(8<<20,limit_bytes=24<<30)
    identity=input_identity();traces={};groups={}
    for rid,entry in identity['training'].items():
        check_lease(lease)
        if (checked_sha(entry['trace_path'],lease)!=entry['trace_sha256']
                or checked_sha(entry['metadata_path'],lease)!=entry['metadata_sha256']):
            raise ValueError('Native training source SHA differs: '+rid)
        traces[rid]=read_native_ids(entry['trace_path'],lease);groups[rid]=entry['document_group']
    prior=build_prior(traces,groups)
    if input_identity()!=identity:raise ValueError('Native training inputs changed')
    partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    atomic_json(partial/'prior.json',{'schema':'bounded-wait-prior-v1','prior0':prior,
        'training_ids':list(identity['training']),'excluded_ids':[x['id'] for x in identity['excluded']],
        'spec_sha256':identity['spec_sha256'],'manifest_sha256':identity['manifest_sha256'],
        'arithmetic':'Python binary64, no FP32 conversion','source':identity})
    result={'passed':True,'training_requests':45,'excluded_requests':5,'spec_sha256':identity['spec_sha256'],
        'manifest_sha256':identity['manifest_sha256'],'inputs':identity,
        'scope':'45 native training traces only; equal-document FP64 prior; no GPU or Local prediction input',
        'outputs_sha256':{'prior.json':sha_file(partial/'prior.json')}}
    atomic_json(partial/'summary.json',result);commit_partial(ROOT,partial);return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--lease-path',required=True)
    print('Prepared native prior for',run(p.parse_args().lease_path)['training_requests'],'documents')
