"""Publish a verified, dataset-separated comparison for the v2 study."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .history_v2_budget import DEFAULT_LIMIT, v2_budget
from .history_v2_evaluation import COUNTS


def validate_dataset(root,dataset,audit_sha):
    base=root/'evaluation'/dataset;record=read_json(base/'complete.json')
    if (record.get('passed') is not True or record.get('dataset')!=dataset
            or record.get('request_count')!=COUNTS[dataset] or record.get('calibration_sha256')!=audit_sha
            or record.get('event_format')!='lossless_jsonl_gzip'):
        raise ValueError('Incomplete v2 evaluation: '+dataset)
    expected={'events_index.jsonl','request_metrics.csv','layer_metrics.csv','overall_metrics.csv','comparisons.csv','summary.md'}
    inventory=record.get('output_sha256',{})
    if set(inventory)!=expected:raise ValueError('Dataset output inventory differs')
    for name,sha in inventory.items():
        path=base/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=sha:
            raise ValueError('Dataset output changed: '+str(path))
    commits=record.get('request_commit_sha256',{})
    if len(commits)!=COUNTS[dataset]:raise ValueError('Dataset request inventory differs')
    indexed={}
    with (base/'events_index.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            item=json.loads(line);path=Path(item['file'])
            if (item.get('dataset')!=dataset or item.get('encoding')!='gzip JSONL'
                    or path.is_absolute() or len(path.parts)!=3 or path.parts[0]!='requests'
                    or path.parts[2]!='events.jsonl.gz' or path.parts[1] in indexed):
                raise ValueError('Malformed event index')
            indexed[path.parts[1]]=item
    if set(indexed)!=set(commits):raise ValueError('Event index and request inventory differ')
    for folder,sha in commits.items():
        if Path(folder).name!=folder:raise ValueError('Unsafe request folder')
        path=base/'requests'/folder/'complete.json'
        if path.is_symlink() or sha_file(path)!=sha:raise ValueError('Request receipt changed')
        entry=read_json(path);item=indexed[folder]
        if (entry.get('passed') is not True or entry.get('identity')!=record['identity']
                or entry.get('request_id')!=item.get('request_id') or entry.get('dataset')!=dataset
                or entry.get('event_count')!=item.get('event_count')
                or entry.get('events_sha256')!=item.get('sha256')):
            raise ValueError('Request index identity differs')
        for name,key in [('events.jsonl.gz','events_sha256'),('request_metrics.csv','metrics_sha256')]:
            artifact=path.parent/name
            if artifact.is_symlink() or not artifact.is_file() or sha_file(artifact)!=entry[key]:
                raise ValueError('Request artifact changed: '+str(artifact))
    return record


def finalize(job):
    root=Path(job['output_dir']).resolve();lease=job['lease_path'];check_lease(lease)
    limit=job.get('result_limit_bytes',DEFAULT_LIMIT);v2_budget(16<<20,limit_bytes=limit)
    audit=read_json(root/'route_replay_audit.json');audit_sha=sha_file(root/'route_replay_audit.json')
    if audit.get('passed') is not True or audit.get('route_mode') not in ('native','simplified'):
        raise ValueError('Missing complete global route replay audit')
    results={d:validate_dataset(root,d,audit_sha) for d in ('c4','gsm8k')}
    report=['# DeepSeek 历史轨迹预测：C4 与 GSM8K','',
        '两个数据集各自构建历史库、独立汇总；结果不混为总体。主比较排除首个 decode，按请求和目标层等权。',
        f'原生路由校准模式：{audit["route_mode"]}；配对请求 bootstrap 2000 次。','',
        'C4 采用 256 Token 前缀；GSM8K 只选编码超过 64 Token 的完整题目。',
        '探索性结果的区间只描述本轮数据条件，不代表因果作用、跨模型泛化或运行加速。','']
    for dataset in ('c4','gsm8k'):
        report += [f'## {dataset.upper()}','',(root/'evaluation'/dataset/'summary.md').read_text(encoding='utf-8'),'']
    temp=root/'.summary.md.partial';temp.write_text('\n'.join(report),encoding='utf-8');os.replace(temp,root/'summary.md')
    combined=root/'overall_comparison.csv';tmp=root/'.overall_comparison.csv.partial';fields=None
    with tmp.open('w',encoding='utf-8',newline='') as out:
        writer=None
        for dataset in ('c4','gsm8k'):
            check_lease(lease)
            with (root/'evaluation'/dataset/'overall_metrics.csv').open(encoding='utf-8',newline='') as stream:
                reader=csv.DictReader(stream)
                if reader.fieldnames is None:raise ValueError('Missing overall metrics CSV')
                if fields is None:
                    fields=reader.fieldnames;writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
                if fields!=reader.fieldnames:raise ValueError('Overall metrics schemas differ')
                writer.writerows(reader)
        out.flush();os.fsync(out.fileno())
    os.replace(tmp,combined)
    result={'passed':True,'status':'complete','datasets_evaluated':['c4','gsm8k'],
        'request_count':sum(results[x]['request_count'] for x in results),'route_mode':audit['route_mode'],
        'requests_sha256':sha_file(root/'requests.jsonl'),'sampling_audit_sha256':sha_file(root/'sampling_audit.json'),
        'calibration_sha256':audit_sha,'evaluation_complete_sha256':{d:sha_file(root/'evaluation'/d/'complete.json') for d in results},
        'output_sha256':{name:sha_file(root/name) for name in ('summary.md','overall_comparison.csv')},'completed_at':now()}
    check_lease(lease);v2_budget(limit_bytes=limit);atomic_json(root/'complete.json',result)
    print(json.dumps({'phase':'history_v2_finalized','datasets_evaluated':list(results)}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);args=p.parse_args()
    try:finalize(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
