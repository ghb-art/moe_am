"""Guarded, read-only source verification for the local-route experiment."""
from __future__ import annotations

import json
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from .full_trace_precheck import OLD, NEW, LIMIT
from .guard import retry_container, snapshot
from .history_common import MODEL_PATH, RESULTS_ROOT
from .history_cpu_guard import HistoryCPUMonitor
from .history_prediction import configure
from .history_v2_budget import v2_budget
from .pipeline import save_job

ROOT = RESULTS_ROOT / 'local_cross_layer_optimized_v1'


def main():
    root = ROOT.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not (NEW / 'precheck.json').is_file():
        raise RuntimeError('Original precheck absent; refusing to write into old experiment')
    state = snapshot()
    pids = state.get('foreign_gpu_pids')
    if state.get('error') or not isinstance(pids, list) or any(type(p) is not int or p <= 0 for p in pids):
        raise RuntimeError('Could not establish the existing GPU process inventory')
    with HistoryCPUMonitor(allowed_pids=set(pids)) as monitor:
        configure(monitor, root, MODEL_PATH.resolve())
        v2_budget(64 << 20, limit_bytes=LIMIT)
        atomic_json(root/'preflight_status.json', {'phase':'waiting_or_verifying', 'lease_path':str(monitor.path), 'time':now()})
        job = {'mode':'precheck', 'source_dir':str(OLD.resolve()), 'output_dir':str(NEW.resolve()),
               'model_path':str(MODEL_PATH.resolve()), 'lease_path':str(monitor.path),
               'result_limit_bytes':LIMIT}
        path = root/'jobs'/'source_audit.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        save_job(path, job)
        retry_container(monitor, ['python','-m','moe_am.full_trace_precheck','--job',str(path)],
                        gpu=False, label='local-opt-source-audit')
        original = read_json(NEW/'precheck.json')
        if original.get('passed') is not True or original.get('request_count') != 50 or original.get('old_route_mode') != 'native':
            raise ValueError('Original source audit did not pass')
        receipt = {'passed':True, 'verified_at':now(), 'source_precheck_path':str(NEW/'precheck.json'),
                   'source_precheck_sha256':sha_file(NEW/'precheck.json'),
                   'source_snapshot_manifest_sha256':sha_file(root/'source_snapshot'/'manifest.json'),
                   'request_count':original['request_count'], 'decode_tokens':original['decode_tokens'],
                   'timing_request_ids':original['timing_request_ids'],
                   'requests_sha256':original['requests_sha256'], 'calibration_sha256':original['calibration_sha256'],
                   'previous_evaluation_sha256':original['previous_evaluation_sha256'],
                   'model_revision':original['model_revision'], 'traces':original['traces'],
                   'route_mode':'native', 'result_limit_bytes':LIMIT}
        atomic_json(root/'input_audit.json', receipt)
        atomic_json(root/'preflight_status.json', {'phase':'complete', 'time':now()})
        print(json.dumps({'phase':'complete','request_count':50,'decode_tokens':original['decode_tokens']}),flush=True)


if __name__ == '__main__':
    main()
