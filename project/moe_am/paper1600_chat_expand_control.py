"""Continue input-only WildChat recall in a new, independently bound scan.

No input is approved by this scan, no model forward or GPU work is started,
and the previous completed scan and all its receipts remain unchanged.
"""
from __future__ import annotations

import json
from .common import atomic_json, now, read_json, sha_file
from .guard import Monitor, retry_container
from .paper_wildchat_recall_control import source_check
from .paper_wildchat_supervisor import EXECUTION, ROOT, budget

TARGET = 4096
OUTPUT = ROOT/'inputs'/'chat_recall_extended'
CONTROL = EXECUTION/'chat_recall_extended_control'


def run():
    CONTROL.mkdir(parents=True, exist_ok=True)
    sources = source_check()
    frozen = CONTROL/'sources.json'
    if frozen.exists():
        if read_json(frozen) != sources:
            raise ValueError('Extended recall source inventory changed')
    else:
        budget(128 << 20); atomic_json(frozen, sources)
    def status(phase, **extra):
        payload = dict(phase=phase, at=now(), **extra)
        atomic_json(CONTROL/'status.json', payload)
        print(json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        status('waiting_cpu_admission', target_groups=TARGET)
        with Monitor(EXECUTION) as monitor:
            status('scanning', target_groups=TARGET)
            attempt = retry_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                'python', '-m', 'moe_am.paper_wildchat_recall', 'scan',
                '--lease', str(monitor.path), '--target', str(TARGET), '--output', str(OUTPUT)],
                gpu=False, label='paper1600-chat-expand')
        source_check(sources)
        done = read_json(OUTPUT/'complete.json')
        if (done.get('semantic_review_complete') is not False or done.get('ready_for_gpu') is not False
                or done.get('candidates_sha256') != sha_file(OUTPUT/'candidates.jsonl')):
            raise ValueError('Extended scan receipt or input-only boundary differs')
        status('scan_complete_awaiting_review', attempt=str(attempt),
               candidate_groups=done['candidate_groups'], scanned_rows=done['scanned_rows'],
               target_reached=done['target_reached'])
    except BaseException as error:
        status('failed', error=type(error).__name__, detail=str(error)[:1000])
        raise


if __name__ == '__main__': run()
