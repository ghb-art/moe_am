"""Guarded two-request smoke for the repaired Fate adapters."""

from argparse import ArgumentParser
from functools import partial
import os
from pathlib import Path
import subprocess

from paper80_v2.resident import _derive

from . import fate_local_repair as repair, wildchat1600_queue as sealed
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper1600_run_control import require_controller_limits
from .paper_wildchat_supervisor import budget as stream_budget


ENTRY = 'moe_am.fate_local_smoke'
UNIT = 'moe-fate-local-repair-smoke-v1'
ROOT = sealed.ROOT.with_name('fate_local_repair_v1')
EXECUTION = sealed.EXECUTION.with_name(ROOT.name)
CALIBRATION = ROOT / 'calibration'
MAX_NEW_TOKENS = 9
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)


def configuration(family):
    path = sealed.directory(family, 'fate') / 'config.json'
    reference = read_json(path)
    fields = ('model_directory', 'model_index_sha256', 'gpu_sample_bytes', 'allocator_bytes',
              'cuda_allocator_conf', 'input_sha256')
    if family == 'deepseek':
        fields += ('model_revision', 'author_path', 'author_sha256', 'workspace_reserve_bytes')
    rows, stream = sealed.cohort()
    if reference['input_sha256'] != stream['rows_sha256']:
        raise ValueError('Fate smoke requires the original frozen input stream')
    return dict({key: reference[key] for key in fields}, family=family, reference_sha256=sha_file(path),
                max_new_tokens=MAX_NEW_TOKENS, request_ids=[r['id'] for r in rows[:2]],
                adapter_sha256=sha_file(repair.__file__))


def worker(path):
    from .local_single_thread_worker import configure_environment

    job = read_json(path)
    family = job['family']
    root = ROOT / family
    cfg = read_json(root / 'config.json')
    if job['binding'] != digest(cfg) or cfg != configuration(family):
        raise ValueError('The Fate smoke configuration changed')
    lease = job['lease_path']
    check_lease(lease)
    os.environ.pop('PYTORCH_CUDA_ALLOC_CONF', None)
    os.environ['PYTORCH_ALLOC_CONF'] = cfg['cuda_allocator_conf']
    configure_environment({'threads': 1})
    import torch
    from .cache_transfer_probe import enforce_device_limit, nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from . import native_author_workload as workload

    torch.set_num_threads(1)
    rows = sealed.cohort()[0][:2]
    checkpoint = Path(cfg['model_directory'])
    if sha_file(checkpoint / 'model.safetensors.index.json') != cfg['model_index_sha256']:
        raise ValueError('The model index changed')
    if family == 'deepseek':
        checked_outputs(Path(cfg['author_path']), cfg['author_sha256'])
        enforce = enforce_device_limit
    else:
        from .qwen36_grouped_24g import enforce

    attempt = root / 'attempts' / job['attempt_nonce']
    attempt.mkdir(parents=True)
    sample = SampledMemoryGuard(nvml_snapshot, enforce, lease, fault_path=attempt / 'memory_fault.json').start()
    receipts = []
    try:
        if family == 'deepseek':
            workload.setup_gpu(cfg)
            model = workload.load_deepseek(checkpoint)
            engine = repair.build_deepseek(model, cfg, CALIBRATION)
            try:
                for row in rows:
                    sample()
                    receipts.append(workload.measure(engine, row, cfg['max_new_tokens']))
                setup = engine.receipt()
            finally:
                engine.close()
        else:
            from .qwen36_grouped_runtime import load_model
            from .qwen36_wildchat_24g import measure
            from .token_endpoint_timing import hf_endpoints

            with torch.inference_mode(), hf_endpoints():
                model, modules, tokenizer, _ = load_model(checkpoint, sample)
                engine, scorer, bank, setup = repair.build_qwen(model, modules, sample, CALIBRATION)
                try:
                    for row in rows:
                        sample()
                        item, native = measure(model, tokenizer, engine, scorer, bank, row, sample,
                                               cfg['max_new_tokens'])
                        if item['decode_steps'] and tuple(native.shape[1:]) != (40, 8):
                            raise ValueError('Unexpected native Qwen route shape')
                        receipts.append(item)
                finally:
                    engine.close()
        torch.cuda.synchronize()
        reserved = torch.cuda.max_memory_reserved()
        if reserved > cfg['allocator_bytes']:
            raise RuntimeError('Fate smoke exceeded the configured allocator budget')
    finally:
        memory = sample.stop()

    atomic_json(root / 'smoke.json', dict(
        **{key: job[key] for key in ('stage', 'policy', 'arm', 'round', 'binding')},
        passed=True, family=family, requests=receipts, settings=setup,
        peak_reserved_bytes=reserved, memory=memory, attempt=str(attempt)))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=len(receipts), at=now()))


def run(families):
    require_controller_limits()
    budget(8 << 20)
    for family in families:
        cfg = configuration(family)
        root = ROOT / family
        path = root / 'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError(f'The stored smoke configuration differs for {family}')
        atomic_json(path, cfg)
        stage = _derive(stage_attempt, (
            ("'moe_am.cache_followup_live'", repr(ENTRY)),
            ('from .paper1600_run_control import MODEL_PATH', 'MODEL_PATH = model_path'),
        ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, model_path=Path(cfg['model_directory']),
            publish=lambda phase, **values: print(phase, values, flush=True))
        tag = f'fate-repair-{family}'
        job = dict(stage=tag, arm=tag, policy='smoke', family=family, round=0, binding=digest(cfg))
        stage(tag, root / 'smoke.json', None, gpu=True, job=job)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker'))
    parser.add_argument('--job', type=Path)
    parser.add_argument('--family', choices=tuple(sealed.MODELS))
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.action == 'run':
        run((args.family,) if args.family else tuple(sealed.MODELS))
    else:
        launch = rebind(sealed.launch, UNIT=UNIT, ENTRY=ENTRY)()
        subprocess.run(launch + (['--family', args.family] if args.family else []), check=True)


if __name__ == '__main__':
    main()
