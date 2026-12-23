"""Guarded report worker for completed accuracy and replay measurements."""
import argparse
from pathlib import Path
import unittest

from .common import atomic_json,check_lease,read_json,sha_file
from .mechanism_final_report import generate_all

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);config=read_json(ROOT/'report/config.json')
    if job['identity']!=config['identity']:raise ValueError('Report identity changed')
    for path,wanted in config['source_sha256'].items():
        if sha_file(path)!=wanted:raise ValueError('Report source changed: '+path)
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ('tests.test_mechanism_reporting','tests.test_mechanism_statistics'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:raise ValueError('Report contracts failed')
    check_lease(job['lease_path']);generate_all();check_lease(job['lease_path'])
    path=ROOT/'report/complete.json';result=read_json(path);result['identity']=config['identity'];atomic_json(path,result)


if __name__=='__main__':main()
