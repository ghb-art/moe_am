"""Guarded, CPU-only candidate recall following its fixed-image smoke test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from .guard import Monitor, retry_container
from .paper_wildchat_supervisor import EXECUTION, ROOT, budget

SOURCE = Path('/opt/moe/project/moe_am/paper_wildchat_recall.py')
TEST = Path('/opt/moe/project/moe_am/test_paper_wildchat_recall.py')
EXPECTED_SOURCE = '758f490067d73ea69bb300662c0b0bf9ebeb422b915c50cd3f1c4066796696e3'
EXPECTED_TEST = 'd7361e17854aa9c54b64345940ffc65884b5e95c688840d6477cee886880c600'
DEPENDENCIES = tuple(Path('/opt/moe/project/moe_am') / name for name in (
    'paper_wildchat_recall.py', 'test_paper_wildchat_recall.py',
    'paper_wildchat_data.py', 'test_paper_wildchat_data.py', 'wildchat_data.py',
    'wildchat_400_inputs.py', 'wildchat_oneahead_data.py', 'coarse_sources.py',
    'history_data.py', 'wildchat_spec.py'))


def source_check(frozen=None):
    if sha_file(SOURCE) != EXPECTED_SOURCE or sha_file(TEST) != EXPECTED_TEST:
        raise RuntimeError('Frozen candidate recall source changed')
    current = {str(path): sha_file(path) for path in DEPENDENCIES}
    if frozen is not None and current != frozen:
        raise RuntimeError('A candidate recall dependency changed')
    return current


def run():
    source_check(); budget(128 << 20)
    out = EXECUTION / 'recall_control_v2'
    out.mkdir(parents=True, exist_ok=True)
    source_file = out / 'sources.json'
    sources = source_check()
    if source_file.exists():
        if read_json(source_file) != sources: raise RuntimeError('Recall sources differ from previous attempt')
    else:
        atomic_json(source_file, sources)
    status = out / 'status.json'
    def progress(phase, **rest):
        atomic_json(status, dict(phase=phase, at=now(), **rest))
        print(json.dumps(dict(phase=phase, **rest), ensure_ascii=False), flush=True)
    try:
        with Monitor(EXECUTION) as monitor:
            progress('waiting_cpu_contracts')
            tests = retry_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                'python', '-m', 'unittest', '-v', 'moe_am.test_paper_wildchat_recall',
                'moe_am.test_paper_wildchat_data'], gpu=False, label='chat-recall-tests')
            source_check(sources); progress('cpu_contracts_passed', attempt=str(tests))
            smoke_dir = ROOT / 'inputs/chat_recall_smoke'
            smoke = retry_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'python', '-m',
                'moe_am.paper_wildchat_recall', 'scan', '--lease', str(monitor.path),
                '--max-rows', '128', '--output', str(smoke_dir)], gpu=False, label='chat-recall-smoke')
            source_check(sources); evidence = read_json(smoke_dir / 'complete.json')
            if (evidence.get('scanned_rows') != 128 or evidence.get('semantic_review_complete') is not False
                    or evidence.get('ready_for_gpu') is not False):
                raise RuntimeError('Network smoke did not preserve the expected input-only scope')
            progress('network_smoke_passed', attempt=str(smoke), candidates=evidence['candidate_groups'])
            budget(128 << 20); source_check(sources); progress('scanning')
            scan = retry_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'python', '-m',
                'moe_am.paper_wildchat_recall', 'scan', '--lease', str(monitor.path)],
                gpu=False, label='chat-recall-scan')
            source_check(sources); result = read_json(ROOT / 'inputs/chat_recall/complete.json')
            if result.get('semantic_review_complete') is not False or result.get('ready_for_gpu') is not False:
                raise RuntimeError('Candidate scan cannot automatically approve inputs')
            progress('scan_complete_awaiting_review', attempt=str(scan),
                     candidates=result['candidate_groups'], target_reached=result['target_reached'])
    except BaseException as error:
        progress('failed', error=type(error).__name__, detail=str(error)[:1000])
        raise


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('run', 'status'))
    args = parser.parse_args()
    if args.command == 'run': run()
    else:
        p = EXECUTION / 'recall_control_v2/status.json'
        print(json.dumps(read_json(p) if p.exists() else {'phase': 'not_started'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
