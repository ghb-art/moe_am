"""GPU supplement workers for the independent layer-1 study.

The full multi-stage pipeline and its separately limited CPU/GPU IPC supervisor
are not yet integrated.  The controller must refuse a scientific launch until
all missing stages are implemented and the readiness flag is explicitly
reviewed.  Importing this module performs no model loading or writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .common import atomic_json, check_lease, now, read_json, sha_file

# Deliberately false until contracts, selection, IPC, evaluation and reporting
# are integrated, tested, and resource release verified by the controller.
INTEGRATION_COMPLETE = False

REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
SOURCE = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
BUILD = SOURCE / 'collection/build/trace_manifest_0800.json'
VALIDATION = SOURCE / 'collection/validation/trace_manifest.json'
OLD = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1/selection.json')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664').resolve()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(job, phase):
    require(isinstance(job.get('identity'), str) and len(job['identity']) == 64,
            'A frozen stage/run identity is mandatory')
    return {'model_revision': REVISION, 'run_identity': job['identity'], 'phase': phase}


def manifests():
    build, validation = read_json(BUILD), read_json(VALIDATION)
    for data, name, count in ((build, 'build', 800), (validation, 'validation', 80)):
        require(data.get('passed') is True and data.get('kind') == name
                and data.get('model_revision') == REVISION and data.get('request_count') == count
                and len(data.get('traces', [])) == count, 'Source manifest identity differs: ' + name)
        rows = data['traces']
        require(len({r['id'] for r in rows}) == count and all(r.get('document_group') for r in rows),
                'Source request or group identity invalid')
    require(not ({r['id'] for r in build['traces']} & {r['id'] for r in validation['traces']})
            and not ({r['document_group'] for r in build['traces']} &
                     {r['document_group'] for r in validation['traces']}),
            'Build and validation sources overlap')
    return build, validation


def source_request(row, kind, guard):
    """Verify source bytes, IDs and paths before loading one native trace."""
    from safetensors.torch import load_file
    require(kind in ('build', 'validation'), 'Unknown source kind')
    root = (SOURCE / 'collection' / kind).resolve()
    for prefix in ('trace', 'metadata'):
        guard()
        path = Path(row[prefix + '_path'])
        require(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(root)
                and sha_file(path) == row[prefix + '_sha256'], 'Original source path or SHA differs')
    metadata = read_json(row['metadata_path'])
    require(metadata.get('id') == row['id'] and metadata.get('document_group') == row['document_group']
            and metadata.get('n_decode') == row['n_decode'] and metadata.get('passed') is True,
            'Original source metadata differs')
    return load_file(row['trace_path'], device='cpu'), metadata


def _source_coordinates(row, guard):
    from safetensors import safe_open
    guard()
    path = Path(row['trace_path'])
    require(not path.is_symlink() and path.is_file() and sha_file(path) == row['trace_sha256'],
            'Source coordinates changed')
    with safe_open(str(path), framework='pt', device='cpu') as file:
        return file.get_tensor('decode_steps'), file.get_tensor('input_token_ids')


def _phase_marker(job, stage, files):
    """Seal stage last, binding every named output to this exact identity."""
    require(job.get('stage') == stage and Path(job['output_dir']).resolve() == ROOT.resolve(),
            'Job output or stage differs')
    from .coarse_1000_layer1 import budget
    check_lease(job['lease_path']); budget(65536)
    files = list(files)
    setup = ROOT / 'phases' / stage / 'setup.json'
    if setup.is_file() and setup not in files:
        files.append(setup)
    outputs = {}
    for path in files:
        path = Path(path)
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT.resolve()),
                'Stage output missing, symbolic, or outside study')
        outputs[str(path.relative_to(ROOT))] = sha_file(path)
    require(bool(outputs), 'Cannot seal an empty stage')
    marker = ROOT / 'phases' / stage / 'complete.json'
    require(not marker.exists(), 'Preserve completed marker')
    atomic_json(marker, {'passed': True, 'stage': stage, 'identity': job['identity'],
                         'outputs': outputs, 'at': now()})


def _existing_receipt(directory, row, binding, guard):
    from .common import digest
    stem = hashlib.sha256(row['id'].encode()).hexdigest()[:24]
    sidecar, receipt = directory / (stem + '.safetensors'), directory / (stem + '.json')
    if not receipt.exists():
        require(not sidecar.exists(), 'Unsealed sidecar requires inspection; never overwrite')
        return None
    guard(); data = read_json(receipt)
    require(data.get('passed') is True and data.get('request_id') == row['id']
            and data.get('identity') == digest(binding) and data.get('path') == str(sidecar.resolve())
            and sidecar.is_file() and not sidecar.is_symlink()
            and sha_file(sidecar) == data.get('sha256'), 'Previously committed sidecar changed')
    return sidecar, receipt


def _verify_tensor_file(path, payload, *, metadata=None, guard=lambda: None):
    """Check identity, bytes, dtype and geometry without altering a saved file."""
    import torch
    from safetensors import safe_open
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), 'Saved tensor file is missing or unsafe')
    guard(); before = sha_file(path)
    with safe_open(str(path), framework='pt', device='cpu') as source:
        require(set(source.keys()) == set(payload), 'Saved tensor fields differ')
        if metadata is not None:
            require(source.metadata() == metadata, 'Saved tensor identity differs')
        for name, expected in payload.items():
            guard(); actual = source.get_tensor(name)
            require(actual.dtype == expected.dtype and actual.shape == expected.shape
                    and torch.equal(actual.contiguous().view(torch.uint8),
                                    expected.contiguous().view(torch.uint8)),
                    'Saved tensor bits differ: ' + name)
    guard(); require(before == sha_file(path), 'Saved tensor changed during verification')
    return before


def _write_catalog(payload, path, job):
    from safetensors.torch import save_file
    from .coarse_1000_layer1 import budget
    path = Path(path)
    require(path == ROOT / 'supplement/embedding_keys.safetensors' and not path.is_symlink(),
            'Invalid embedding dictionary path')
    binding = {'model_revision': REVISION, 'run_identity': job['identity'], 'phase': 'build_keys'}
    guard = lambda: check_lease(job['lease_path'])
    if path.exists():
        _verify_tensor_file(path, payload, metadata=binding, guard=guard)
        return path
    size = sum(x.numel() * x.element_size() for x in payload.values())
    check_lease(job['lease_path']); budget(size + (64 << 10)); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.embedding-', delete=False) as file:
        temporary = Path(file.name)
    try:
        save_file(payload, str(temporary), metadata=binding)
        with temporary.open('rb') as file: os.fsync(file.fileno())
        check_lease(job['lease_path']); budget(64 << 10)
        os.link(temporary, path)
        _verify_tensor_file(path, payload, metadata=binding, guard=guard)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _write_smoke_proof(path, proof, *, guard, budget):
    """Recover a proof only if the fully replayed request evidence matches."""
    path = Path(path)
    require(not path.is_symlink(), 'Unsafe smoke proof path')
    guard()
    if path.exists():
        require(path.is_file() and read_json(path) == proof, 'Existing smoke proof differs')
    else:
        budget(65536); atomic_json(path, proof)


def smoke(job, model, gate, memory=lambda: None):
    """Replay two real validation requests, checking every saved decode step."""
    import torch
    from safetensors.torch import save_file
    from .coarse1000_layer1_supplement import replay_request, commit_request
    from .coarse_1000_layer1 import budget
    _, valid = manifests(); guard = lambda: check_lease(job['lease_path'])
    rows = sorted((r for r in valid['traces'] if r['n_decode'] > 0), key=lambda r: r['id'])[:2]
    require(len(rows) == 2, 'Two nonempty original validation requests required')
    checks, audit_files = [], []
    for row in rows:
        guard(); memory(); trace, metadata = source_request(row, 'validation', guard)
        out = replay_request(model, trace, metadata, gate, source_schema='wildchat_validation', lease=job['lease_path'])
        # Only the fixed two-request audit subset may persist raw a0. Bind
        # source trace and model/run identity separately for each receipt.
        binding = {**identity(job, 'smoke_a0_audit'), 'source_trace_sha256': row['trace_sha256']}
        directory = ROOT / 'supplement/smoke_a0_audit'
        payload = {'attention_a0': out['attention_a0'], 'decode_steps': out['decode_steps'],
                   'input_token_ids': out['input_token_ids']}
        saved = commit_request(directory, row['id'], binding, payload, lease=job['lease_path'],
            budget=budget, save_tensor=save_file)
        stem = hashlib.sha256(row['id'].encode()).hexdigest()[:24]
        require(_verify_tensor_file(directory / (stem + '.safetensors'), payload, guard=guard)
                == saved['sha256'], 'Smoke replay differs from the committed audit sidecar')
        audit_files.extend((directory / (stem + '.safetensors'), directory / (stem + '.json')))
        checks.append({'request_id': row['id'], 'source_sha256': row['trace_sha256'],
                       'decode_steps': row['n_decode'], 'a0_sidecar_sha256': saved['sha256'],
                       'a1_m0_z1_gate_and_target2_key': 'bitwise_pass'})
        del trace, metadata, out
    torch.cuda.synchronize(); guard(); memory()
    path = ROOT / 'phases/smoke/checks.json'
    proof = {'passed': True, 'identity': job['identity'], 'requests': checks}
    _write_smoke_proof(path, proof, guard=guard, budget=budget)
    _phase_marker(job, 'smoke', [path, *audit_files])


def supplement(job, model, gate, memory=lambda: None):
    """Save request-scoped keys and one verified deduplicated embedding catalog."""
    import torch
    from safetensors.torch import load_file, save_file
    from .adapters import input_device
    from .coarse1000_layer1_catalog import EmbeddingCatalog, request_payload, restore_payload, catalog_payload
    from .coarse1000_layer1_supplement import replay_request, commit_request
    from .coarse_1000_layer1 import budget
    build, _ = manifests(); guard = lambda: check_lease(job['lease_path'])
    binding = identity(job, 'build_keys'); directory = ROOT / 'supplement/build_keys'
    catalog, receipts = EmbeddingCatalog(), []
    def embedding_row(token):
        guard()
        with torch.inference_mode():
            ids = torch.tensor([token], dtype=torch.long, device=input_device(model))
            row = model.get_input_embeddings()(ids).detach().to('cpu').contiguous()
            require(row.dtype == torch.bfloat16 and tuple(row.shape) == (1, 2048),
                    'Original checkpoint embedding dtype/shape differs')
            return row.view(torch.uint8).numpy().tobytes()
    for row in build['traces']:
        guard(); memory(); steps, ids = _source_coordinates(row, guard)
        previous = _existing_receipt(directory, row, binding, guard)
        if previous:
            path, receipt = previous
            payload = load_file(str(path), device='cpu')
            require(torch.equal(payload['decode_steps'], steps) and torch.equal(payload['input_token_ids'], ids),
                    'Committed supplement token coordinates differ')
            restore_payload(payload, catalog, embedding_row)
        else:
            trace, metadata = source_request(row, 'build', guard)
            out = replay_request(model, trace, metadata, gate, source_schema='wildchat_build', lease=job['lease_path'])
            payload, pending = request_payload(out, catalog)
            commit_request(directory, row['id'], binding, payload, lease=job['lease_path'],
                           budget=budget, save_tensor=save_file)
            catalog.commit(pending)
            receipt = directory / (hashlib.sha256(row['id'].encode()).hexdigest()[:24] + '.json')
            del trace, metadata, out, payload, pending
        receipts.append(receipt)
        print('supplemented build requests:', len(receipts), '/ 800', flush=True)
    dictionary = _write_catalog(catalog_payload(catalog), ROOT / 'supplement/embedding_keys.safetensors', job)
    torch.cuda.synchronize(); guard(); memory()
    _phase_marker(job, 'supplement', [dictionary, *receipts])


def selected_coordinates(candidate, baseline, build):
    """Return canonical union of candidate and original first-1000 source steps."""
    sources = {r['id']: r for r in build['traces']}
    rows = []
    for data, is_old in ((candidate, False), (baseline, True)):
        require(data.get('passed') is True and data.get('model_revision') == REVISION,
                'Selection identity differs')
        records = data.get('representatives')
        require(isinstance(records, list) and len(records) == data.get('selected_count'),
                'Selection row count differs')
        records = sorted(records, key=lambda r: r['selection_rank'])
        if is_old:
            require(len(records) == 2500, 'The sealed baseline must have 2500 rows')
            records = records[:1000]
        else:
            require(0 < len(records) <= 1000, 'Candidate capacity differs')
        local = set()
        for rank, row in enumerate(records):
            require(row['selection_rank'] == rank, 'Selection rank is not contiguous')
            item = sources.get(row.get('request_id')); u = row.get('decode_step')
            require(item is not None and type(u) is int and 1 <= u < item['n_decode']
                    and all(row.get(k) == item.get(k) for k in
                            ('category', 'document_group', 'trace_path', 'trace_sha256')),
                    'Selected coordinate differs from original source')
            coordinate = (row['request_id'], u)
            require(coordinate not in local, 'Duplicate coordinate within a selected bank')
            local.add(coordinate)
            rows.append(coordinate)
    require(len(rows) == 1000 + candidate['selected_count'], 'Unexpected selected row count')
    return sorted(set(rows))


def values(job, model, gate, memory=lambda: None):
    """Replay only selected source requests and seal raw m0 for union steps."""
    import torch
    from safetensors.torch import load_file, save_file
    from .coarse1000_layer1_supplement import replay_request, commit_request
    from .coarse_1000_layer1 import budget
    build, _ = manifests(); guard = lambda: check_lease(job['lease_path'])
    candidate_path = ROOT / 'selection.json'
    candidate, baseline = read_json(candidate_path), read_json(OLD)
    manifest_hash = sha_file(BUILD)
    require(candidate.get('source_manifest_sha256') == manifest_hash
            and baseline.get('source_manifest_sha256') == manifest_hash,
            'Candidate or baseline source identity differs')
    selected = selected_coordinates(candidate, baseline, build)
    groups = {}
    for rid, u in selected: groups.setdefault(rid, []).append(u)
    binding = identity(job, 'selected_m0'); directory = ROOT / 'supplement/selected_m0'
    receipts = []
    for row in build['traces']:
        if row['id'] not in groups: continue
        guard(); memory(); steps, ids = _source_coordinates(row, guard)
        wanted = groups[row['id']]; previous = _existing_receipt(directory, row, binding, guard)
        if previous:
            path, receipt = previous; saved = load_file(str(path), device='cpu')
            require(saved['decode_steps'].tolist() == wanted
                    and torch.equal(saved['input_token_ids'], ids[wanted])
                    and saved['dense_m0'].shape == (len(wanted), 2048)
                    and saved['dense_m0'].dtype == torch.bfloat16,
                    'Committed selected m0 coordinates or shape differ')
        else:
            trace, metadata = source_request(row, 'build', guard)
            out = replay_request(model, trace, metadata, gate, source_schema='wildchat_build', lease=job['lease_path'])
            payload = {'decode_steps': out['decode_steps'][wanted].contiguous(),
                       'input_token_ids': out['input_token_ids'][wanted].contiguous(),
                       'dense_m0': out['dense_m0'][wanted].contiguous()}
            commit_request(directory, row['id'], binding, payload, lease=job['lease_path'],
                           budget=budget, save_tensor=save_file)
            receipt = directory / (hashlib.sha256(row['id'].encode()).hexdigest()[:24] + '.json')
            del trace, metadata, out, payload
        receipts.append(receipt)
    require(len(receipts) == len(groups), 'Some selected requests were missing')
    torch.cuda.synchronize(); guard(); memory()
    _phase_marker(job, 'values', receipts)


def validate_job(job):
    """Refuse hand-crafted jobs that do not match the frozen controller."""
    from . import coarse_1000_layer1 as controller
    require(isinstance(job, dict) and job.get('stage') in controller.STAGES
            and job.get('protocol') == controller.protocol()
            and Path(job.get('output_dir', '')).resolve() == ROOT.resolve()
            and Path(job.get('execution_dir', '')).resolve() == controller.EX.resolve()
            and isinstance(job.get('lease_path'), str) and job['lease_path'],
            'Job differs from the exact controller protocol')
    lease=Path(job['lease_path'])
    require(not lease.is_symlink() and lease.is_file()
            and lease.resolve().is_relative_to((controller.EX/'guard'/'leases').resolve()),
            'Job lease is not owned by this experiment guard')
    identity(job, 'build_keys')
    check_lease(job['lease_path'])
    config = controller.verify_config()
    require(config['identity'] == job['identity'], 'Frozen run identity differs')
    return config


def validate_native_stage(stage, *, ipc_socket=None, ipc_secret=None):
    """Recognize the controller's combined streaming phase before model load."""
    require(stage in ('smoke', 'supplement', 'values', 'validation_evaluate'), 'Not a GPU stage')
    if stage == 'validation_evaluate':
        require(ipc_socket is not None and isinstance(ipc_secret, str) and len(ipc_secret) >= 32,
                'Validation requires a live authenticated CPU peer')


def native_stage(job, *, ipc_socket=None, ipc_secret=None):
    """Load the original checkpoint under the existing sampled GPU guard.

    Caller/controller is responsible for GPU admission and later verifying
    container/context release. No stage is called by ``main`` until the full
    supervisor (including CPU/GPU IPC) has passed integration review.
    """
    import gc
    import torch
    from .history_capture_v2 import decoder_spec, load_native, runtime_precision, validate_architecture
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .wildchat_collect import _memory_guard, _parameter_device_bytes
    stage = job.get('stage')
    validate_native_stage(stage, ipc_socket=ipc_socket, ipc_secret=ipc_secret)
    validate_job(job)
    from .coarse_1000_layer1 import budget
    budget(1 << 20)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('highest')
    expected_identity = read_json(SOURCE / 'collection/build/identity.json')
    require(runtime_precision() == expected_identity['binding']['precision'],
            'Original precision flags or software versions differ')
    native_job = {'model_key': 'deepseek', 'model_path': str(MODEL),
                  'revision': REVISION, 'lease_path': job['lease_path'],
                  'gpu_memory_gib': 34, 'cpu_memory_gib': 48}
    model = tokenizer = modules = gate = None
    memory = _memory_guard(job['lease_path'], ROOT)
    try:
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer, loading, proof = load_native(native_job)
        memory(); spec, modules = decoder_spec(model, 'deepseek')
        validate_architecture(model, spec, modules)
        require(spec['source_sha256'] == expected_identity['binding']['model_source_sha256'],
                'Native decoder implementation differs from original capture')
        gate = CpuGammaGate(CpuGateBank.from_checkpoint(MODEL, layers=(1, 2)))
        setup = {'passed': True, 'identity': job['identity'], 'stage': stage,
                 'native_sources': spec['source_sha256'], 'precision': runtime_precision(),
                 'official_proof': proof, 'parameter_device_bytes': _parameter_device_bytes(model),
                 'device_map': {k: str(v) for k, v in getattr(model, 'hf_device_map', {}).items()},
                 'dtype': 'bfloat16', 'attention': 'eager', 'at': now()}
        path = ROOT / 'phases' / stage / 'setup.json'
        if path.exists():
            prior = read_json(path)
            require(all(prior.get(k) == v for k, v in setup.items() if k != 'at'),
                    'Existing setup differs on resume')
        else:
            budget(65536); atomic_json(path, setup)
        if stage == 'validation_evaluate':
            result = validation_producer(job, model, gate, ipc_socket, ipc_secret, memory)
        else:
            result = {'smoke': smoke, 'supplement': supplement, 'values': values}[stage](job, model, gate, memory)
        torch.cuda.synchronize(); memory()
        return result
    finally:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        modules = gate = tokenizer = model = None
        gc.collect()
        memory.stop()


def validation_producer(job, model, gate, sock, secret, memory=lambda: None):
    """Produce one checked a0 frame at a time; the CPU peer ACKs each request.

    This function intentionally does not publish a phase marker. The separate
    coordinator must prove both GPU and CPU peer completion and releases.
    It must never persist transient a0 payloads to disk.
    """
    import torch
    from .coarse1000_layer1_eval_worker import order_validation, transient_send, _token_hash
    from .coarse1000_layer1_supplement import replay_request
    validate_native_stage(job.get('stage'), ipc_socket=sock, ipc_secret=secret)
    require(job.get('stage') == 'validation_evaluate', 'Unexpected producer stage')
    require(isinstance(secret, str) and len(secret) >= 32, 'Authenticated IPC nonce required')
    validate_job(job); _, valid = manifests(); guard = lambda: check_lease(job['lease_path'])
    completed = []
    for row in order_validation(valid['traces'], seed=17):
        guard(); memory(); trace, metadata = source_request(row, 'validation', guard)
        out = replay_request(model, trace, metadata, gate, source_schema='wildchat_validation', lease=job['lease_path'])
        a0_sha = hashlib.sha256(out['attention_a0'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        token_sha = _token_hash(trace['input_token_ids'])
        transient_send(sock, row, trace, out, identity=job['identity'], secret=secret, guard=guard)
        # ACK is delivered only after the CPU peer sealed this request.
        completed.append({'request_id': row['id'], 'source_trace_sha256': row['trace_sha256'],
                          'transient_a0_sha256': a0_sha, 'input_token_sha256': token_sha,
                          'n_decode': row['n_decode']})
        del trace, metadata, out
    require(len(completed) == 80, 'All original validation requests must be acknowledged')
    return completed


def select_stage(job):
    """Run the exact selector under the original lease and storage guard."""
    from .coarse1000_layer1_select_worker import run_stage
    from .coarse_1000_layer1 import budget
    require(job.get('stage') == 'select', 'Unexpected selection stage')
    validate_job(job)
    guard = lambda: check_lease(job['lease_path'])
    outputs = run_stage(job, guard=guard, budget=budget)
    require(isinstance(outputs, dict) and set(outputs) == {'selection.json', 'coverage.json.gz'},
            'Selector output registry differs')
    files = []
    for relative, expected in outputs.items():
        path = ROOT / relative
        require(path.is_file() and not path.is_symlink() and sha_file(path) == expected,
                'Selector output identity differs')
        files.append(path)
    _phase_marker(job, 'select', files)


def contracts_stage(job):
    """Run frozen CPU contracts and seal the real unittest outcome only."""
    import sys
    import unittest
    from . import coarse_1000_layer1 as controller
    require(job.get('stage') == 'contracts', 'Unexpected contracts stage')
    validate_job(job)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Contracts require CPU-only visibility')
    import torch
    require(not torch.cuda.is_initialized(), 'Contracts cannot use a CUDA context')
    tests = [Path(name).stem for name in controller.sources()
             if name.startswith('tests/test_') and name.endswith('.py')]
    require(bool(tests), 'Frozen CPU contract test inventory is empty')
    test_root = str(Path('/opt/moe/project/tests'))
    if test_root not in sys.path:
        sys.path.insert(0, test_root)
    parts = [unittest.defaultTestLoader.loadTestsFromName(name) for name in tests]
    require(all(part.countTestCases()>0 for part in parts), 'Empty contract module')
    suite = unittest.TestSuite(parts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and result.testsRun > 0 and not result.skipped,
            'One or more frozen CPU contracts failed')
    require(not torch.cuda.is_initialized(), 'Contracts unexpectedly initialized CUDA')
    check_lease(job['lease_path']); controller.budget(65536)
    proof = ROOT / 'phases/contracts/tests.json'
    require(not proof.exists(), 'Preserve existing CPU contract proof')
    atomic_json(proof, {'passed': True, 'identity': job['identity'],
        'tests_run': result.testsRun, 'skipped': len(result.skipped),
        'failures': len(result.failures), 'errors': len(result.errors),
        'test_modules': tests, 'cpu_only': True, 'cuda_initialized': False})
    _phase_marker(job, 'contracts', [proof])


def report_stage(job):
    """Publish only a report constructed from completed, SHA-bound evidence."""
    from .coarse1000_layer1_report import run_stage
    from .coarse_1000_layer1 import budget
    require(job.get('stage') == 'report', 'Unexpected report stage')
    validate_job(job)
    result = run_stage(job, guard=lambda: check_lease(job['lease_path']), budget=budget)
    require(isinstance(result, dict) and set(result) == {'report/RESULTS.zh.md'},
            'Report output registry differs')
    path = ROOT / 'report/RESULTS.zh.md'
    require(path.is_file() and not path.is_symlink() and sha_file(path) == result['report/RESULTS.zh.md'],
            'Report output identity differs')
    _phase_marker(job, 'report', [path])


def dispatch_stage(job):
    """Dispatch only reviewed ordinary stages; IPC is supervisor-owned."""
    stage = job.get('stage')
    if stage == 'validation_evaluate':
        raise RuntimeError('Combined validation must be started by the dual-worker supervisor')
    if stage not in ('contracts','smoke','supplement','select','values','report'):
        raise ValueError('Unknown worker stage')
    from . import coarse_1000_layer1 as controller
    from .coarse1000_layer1_authorization import verify_worker_runtime
    config=validate_job(job)
    for prerequisite in controller.STAGES[:controller.STAGES.index(stage)]:
        if not controller.completed(prerequisite,config):
            raise RuntimeError('Required verified stage is missing: '+prerequisite)
    verify_worker_runtime(stage,job)
    if stage == 'contracts':
        return contracts_stage(job)
    if stage in ('smoke', 'supplement', 'values'):
        return native_stage(job)
    if stage == 'select':
        return select_stage(job)
    if stage == 'report':
        return report_stage(job)
    raise AssertionError('Unreachable stage')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args(); job = read_json(args.job)
    dispatch_stage(job)


if __name__ == '__main__':
    main()
