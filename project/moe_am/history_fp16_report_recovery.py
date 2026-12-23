"""Serialization-only recovery for the frozen FP16 hardware report.

The scientific report and all measurements remain unchanged.  The original
CSV helper takes its fields from row zero; paired quality and timing records
have different optional fields, so this adapter writes their field union.
"""
from collections.abc import Mapping
import csv
from pathlib import Path
from unittest.mock import patch


def normalized_csv(path, rows):
    """Write every observed field, preserving row/field order and input data."""
    records = list(rows)
    fields = []
    seen = set()
    for row in records:
        if not isinstance(row, Mapping):
            raise TypeError('CSV rows must be mappings')
        for field in row:
            if field not in seen:
                seen.add(field)
                fields.append(field)
    with Path(path).open('w', newline='') as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({field: row.get(field, None) for field in fields} for row in records)


def report_worker(lease):
    from . import history_fp16_hardware as main
    from .common import check_lease, sha_file

    identity = main.freeze()
    check_lease(lease)
    old_config_sha = sha_file(main.OLD_ROOT / 'run_config.json')
    current_config_sha = sha_file(main.ROOT / 'run_config.json')
    sources_before = main.sources()
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Frozen CPU-only runtime required for report recovery')
    from . import cpu_overlap_report, history_fp16_report
    with patch.object(cpu_overlap_report, '_csv', normalized_csv):
        result = history_fp16_report.report(main.ROOT)
    check_lease(lease)
    if (sha_file(main.OLD_ROOT / 'run_config.json') != old_config_sha
            or sha_file(main.ROOT / 'run_config.json') != current_config_sha
            or main.sources() != sources_before or main.freeze() != identity
            or torch.cuda.is_initialized()):
        raise ValueError('Frozen identity changed or CUDA initialized during CSV recovery')
    return result


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description='CPU-only frozen report CSV recovery')
    parser.add_argument('--lease-path',required=True)
    args=parser.parse_args()
    report_worker(args.lease_path)
