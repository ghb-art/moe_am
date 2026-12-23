"""Audit/reuse vector summaries or analyze the fresh joint a/m collection."""
import argparse
from pathlib import Path
import shutil

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file


def run(collection, output, *, seed=42, lease_path=None, reuse_analysis=None):
    from .analysis import analyze
    collection, output = Path(collection).resolve(), Path(output).resolve()
    check_lease(lease_path)
    if reuse_analysis:
        source = Path(reuse_analysis).resolve()
        receipt = read_json(source/'complete.json')
        if source == output or source.is_relative_to(output) or output.is_relative_to(source):
            raise ValueError('Vector analysis reuse must not overwrite its source')
        if not receipt.get('passed') or receipt.get('engineering_fixture') or not receipt.get('actual_checkpoint_run'):
            raise ValueError('Only verified real-checkpoint summaries can be reused')
        if receipt.get('collection_dir') != str(collection):
            raise ValueError('Reused vector summaries belong to a different collection')
        if receipt['collection_complete_sha256'] != sha_file(collection/'complete.json'):
            raise ValueError('Reused collection completion changed')
        output.mkdir(parents=True, exist_ok=True)
        for name, expected in receipt['output_sha256'].items():
            check_lease(lease_path)
            if Path(name).name != name or sha_file(source/name) != expected:
                raise ValueError('Reused summary has an unsafe path or changed artifact')
            target = output/name
            if target.exists():
                if sha_file(target) != expected:
                    raise ValueError('An existing copied summary differs; preserve and inspect')
            else:
                temporary=target.with_name(target.name+'.copying')
                shutil.copyfile(source/name, temporary)
                if sha_file(temporary) != expected:
                    raise ValueError('Copied summary differs')
                temporary.replace(target)
        marker=output/'complete.json'
        if not marker.exists():atomic_json(marker,receipt)
        atomic_json(output/'origin.json',{'time':now(),'mode':'audited_copy_of_unchanged_parent_statistics',
            'parent_analysis_dir':str(source),'parent_completion_sha256':sha_file(source/'complete.json'),
            'vectors_referenced_not_copied':True})
    # The original analyzer revalidates all cached source/output hashes, including
    # raw vector chunks. Copies avoid linking writable new files to old results.
    return analyze(collection,output,seed=seed,lease_path=lease_path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection-dir',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--reuse-analysis-dir');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lease-path',required=True);a=p.parse_args()
    try:
        value=run(a.collection_dir,a.output_dir,seed=a.seed,lease_path=a.lease_path,reuse_analysis=a.reuse_analysis_dir)
        print({'passed':value['passed'],'dataset':value['dataset'],'model':value['model_key']},flush=True)
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
