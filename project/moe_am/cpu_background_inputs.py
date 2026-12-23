"""SHA-bound history/input loading for the one-thread background campaign.

This retains the frozen input, checkpoint and precision checks from the older
four-thread GPU loader. It does not require a GPU or load Gate weights; the
real model builder separately validates CUDA/NVML identity and placement.
"""
import json
from pathlib import Path

from .common import read_json, sha_file


def load_inputs(job):
    import torch
    from .five_core_evaluation import load_context
    from .five_core_live import assemble_input
    from .gamma_async_experiment import PRIOR, ROOT
    from .gamma_async_full_accuracy import _completed_stage
    from .gamma_async_report import REQUEST_IDS
    from .gamma_13g_experiment_v2 import REVISION
    from .history_capture_v2 import runtime_precision
    from .noextra_precision import settings

    if torch.__version__ != '2.11.0+cu130' or torch.get_num_threads() != 1:
        raise ValueError('Expected the fixed runtime and one Torch thread')
    marker = ROOT/'accuracy/full_devices/complete.json'
    if marker.is_symlink() or not marker.is_file():
        raise ValueError('Missing completed full-device reference')
    identity = read_json(marker).get('identity')
    if not identity or _completed_stage(marker.parent, identity) is None:
        raise ValueError('Prior 50-request CPU/GPU event audit is not valid')
    old = read_json(PRIOR/'run_config.json')
    precision_path = Path(old['precision_settings_path'])
    if (sha_file(precision_path) != old['precision_settings_sha256']
            or read_json(precision_path)['settings'] != settings()):
        raise ValueError('Frozen precision settings differ')
    context = {'output_dir': str(PRIOR), 'model_path': job['model_path'],
               'model_key': 'deepseek', 'revision': REVISION,
               'lease_path': job.get('lease_path')}
    _, records, _, invalid, binding = load_context(context, 'local_first', load_gate=False)
    if invalid:
        raise ValueError('Prior native state contains invalid routes')
    manifest = read_json(PRIOR/'source_manifest.json')
    if Path(job['model_path']).resolve() != Path(manifest['model_path']).resolve():
        raise ValueError('Model path differs from the audited model')
    items = {str(x['id']): x for x in manifest['traces']}
    prompts = {str(x['id']): x for x in
               (json.loads(line) for line in Path(manifest['prompt_path']).read_text().splitlines()
                if line.strip())}
    by_id = {record['id']: record for record in records}
    if (len(by_id) != 50 or set(by_id) != set(items) or set(items) != set(prompts)
            or not set(REQUEST_IDS) <= set(by_id)):
        raise ValueError('Frozen inputs do not contain the prescribed 50 requests')
    prepared = {}
    for request_id in REQUEST_IDS:
        metadata = read_json(items[request_id]['metadata_path'])
        source = assemble_input(prompts[request_id], items[request_id], metadata)
        prepared[request_id] = (dict(by_id[request_id], **source), metadata)
    return (records, prepared, binding,
            {'precision': runtime_precision(), 'settings': settings()},
            {'identity': identity, 'full_devices_complete_sha256': sha_file(marker)})
