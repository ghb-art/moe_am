"""Publish dataset-isolated results and a compact cross-dataset index."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .history_common import DATASET_ORDER, disk_budget


def finalize(job):
    root=Path(job['output_dir']).resolve();lease=job['lease_path']
    check_lease(lease)
    audit=read_json(root/'sampling_audit.json')
    calibration=read_json(root/'route_replay_audit.json')
    if audit.get('passed') is not True or calibration.get('passed') is not True:
        raise ValueError('Input preflight or global route calibration is incomplete')
    eligible=[d for d in DATASET_ORDER if audit['datasets'][d]['status']=='eligible']
    results={}
    for dataset in eligible:
        check_lease(lease)
        base=root/'evaluation'/dataset;record=read_json(base/'complete.json')
        if (record.get('passed') is not True or record.get('dataset')!=dataset or record.get('request_count')!=32
                or record.get('calibration_sha256')!=sha_file(root/'route_replay_audit.json')
                or record.get('mode')!=calibration.get('route_mode')):
            raise ValueError('Evaluation result identity differs: '+dataset)
        for name,expected in record['output_sha256'].items():
            p=base/name
            if p.resolve().parent!=base.resolve() or not p.is_file() or sha_file(p)!=expected:
                raise ValueError('Evaluation artifact changed: '+str(p))
        results[dataset]=record
    if not results:
        raise ValueError('No eligible dataset has an evaluation to publish')

    inputs=[root/'evaluation'/d/'prediction_events.jsonl' for d in eligible]
    temporary=root/'.prediction_events.jsonl.partial';target=root/'prediction_events.jsonl'
    if temporary.exists():
        if not temporary.is_file() or temporary.is_symlink():raise ValueError('Unsafe unfinished event output')
        temporary.unlink()
    if target.exists():
        combined=hashlib.sha256()
        for path in inputs:
            with path.open('rb') as stream:
                while True:
                    check_lease(lease);block=stream.read(1<<20)
                    if not block:break
                    combined.update(block)
        if not target.is_file() or target.is_symlink() or sha_file(target)!=combined.hexdigest():
            raise ValueError('Existing uncommitted global event output differs')
    else:
        disk_budget(sum(p.stat().st_size for p in inputs)+(16<<20))
        with temporary.open('wb') as out:
            for path in inputs:
                with path.open('rb') as stream:
                    while True:
                        check_lease(lease);block=stream.read(1<<20)
                        if not block:break
                        out.write(block)
            out.flush();os.fsync(out.fileno())
        check_lease(lease);temporary.replace(target);disk_budget()
    for filename in ('request_metrics.csv','layer_metrics.csv'):
        partial=root/('.'+filename+'.partial');fields=None
        with partial.open('w',encoding='utf-8',newline='') as out:
            writer=None
            for dataset in eligible:
                check_lease(lease)
                with (root/'evaluation'/dataset/filename).open(encoding='utf-8',newline='') as inp:
                    reader=csv.DictReader(inp)
                    if reader.fieldnames is None:continue
                    if fields is None:
                        fields=reader.fieldnames;writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
                    elif fields!=reader.fieldnames:raise ValueError('Dataset CSV schemas differ')
                    for row in reader:
                        check_lease(lease);writer.writerow(row)
            out.flush();os.fsync(out.fileno())
        check_lease(lease);partial.replace(root/filename)
    lines=['# DeepSeek 历史轨迹检索：探索性结果','',
        f'全局路由实现：{calibration["route_mode"]}；输入长度256 Token；seed=17。','',
        '数据集单独汇总；首步冷启动单列；配对请求bootstrap区间为探索性描述。',
        '没有因果、跨模型泛化或推理性能结论。','']
    for dataset in DATASET_ORDER:
        info=audit['datasets'][dataset]
        if dataset not in results:
            lines += [f'## {dataset.upper()}','',f'长度条件不满足：合格候选 {info["eligible_count"]}，跳过。','']
        else:
            lines += [f'## {dataset.upper()}','',(root/'evaluation'/dataset/'summary.md').read_text(encoding='utf-8'),'']
    partial=root/'.summary.md.partial';partial.write_text('\n'.join(lines),encoding='utf-8');partial.replace(root/'summary.md')
    output_names=['prediction_events.jsonl','request_metrics.csv','layer_metrics.csv','summary.md']
    result={'passed':True,'status':'complete','datasets_evaluated':eligible,
        'datasets_skipped':{d:audit['datasets'][d]['eligible_count'] for d in DATASET_ORDER if d not in eligible},
        'request_count':sum(results[d]['request_count'] for d in eligible),'route_mode':calibration['route_mode'],
        'requests_sha256':sha_file(root/'requests.jsonl'),'sampling_audit_sha256':sha_file(root/'sampling_audit.json'),
        'calibration_sha256':sha_file(root/'route_replay_audit.json'),
        'evaluation_complete_sha256':{d:sha_file(root/'evaluation'/d/'complete.json') for d in eligible},
        'output_sha256':{name:sha_file(root/name) for name in output_names},'completed_at':now()}
    check_lease(lease);disk_budget();atomic_json(root/'complete.json',result)
    print(json.dumps({'phase':'history_finalized','datasets_evaluated':eligible,
                      'datasets_skipped':result['datasets_skipped']}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True)
    args=p.parse_args()
    try:finalize(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
