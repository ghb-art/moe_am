"""Resume Qwen with the sealed WildChat bank loader bound to the live engine."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import retrace_unified_1600 as unified
from .common import atomic_json, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_hyperparams import freeze


ENTRY = 'moe_am.retrace_qwen_bank_recovery'
UNIT = 'moe-retrace-unified-wildchat1600-20261214-v3'
SOURCE = Path(__file__).resolve()
FOLDER = unified.ROOT / 'recovery'
MANIFEST = FOLDER / 'qwen_bank.json'
PROOF = FOLDER / 'qwen_bank_contract.json'
FAILED = unified.EXECUTION / 'guard/attempts/ecf-w1600-qwen-ours_20261214T125612_9e434433'
TRACE = unified.EXECUTION / 'workers/f17ad0e794d64216bf4c1d89faf534a8/engine.log'
launch = rebind(unified.launch, ENTRY=ENTRY, UNIT=UNIT)


def qwen_adapter(run, lifetime):
    from . import qwen36_wildchat_retest as recent

    engine = unified.qwen_adapter(run, lifetime)
    # _derive copied the globals before the new loader was installed.
    build = rebind(recent.build_engine, build_banks=recent.build_banks)
    lifetime.enter_context(patch.object(recent, 'build_engine', build))
    return engine


def check_builder():
    import torch

    from . import qwen36_finemoe_cache as cache, qwen36_group_live as grouped, qwen36_wildchat_retest as recent

    cfg = read_json(unified.ROOT / 'qwen/ours/config.json')
    run = SimpleNamespace(cfg=cfg)
    model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(rms_norm_eps=1e-6)))
    mock_native = SimpleNamespace(set_decode_mode=lambda *args: None)
    mock_cache = SimpleNamespace(_native=None, staging=SimpleNamespace(nbytes=0), capacity=cfg['expert_slots'])
    observed = 0
    for adapter in (unified.qwen_adapter, qwen_adapter):
        with ExitStack() as stack, TemporaryDirectory() as tmp:
            adapter(run, stack)
            stack.enter_context(patch.object(recent.repairs.prefill, 'pin_projections', lambda *_: 40*256*cache.EXPERT_BYTES))
            stack.enter_context(patch.object(recent.repairs, 'build_finemoe', lambda *_: None))
            stack.enter_context(patch.object(cache, 'install', lambda _: mock_native))
            stack.enter_context(patch.object(cache, 'construct', lambda *_, **_kw: mock_cache))
            stack.enter_context(patch.object(grouped.Graph, '__init__', lambda *_: None))
            stack.enter_context(patch.object(grouped.GROUPED, 'scorer', lambda *_, **_kw: SimpleNamespace(torch=torch)))
            try:
                _, scored, metadata = recent.build_engine(model, {}, 'ours', Path(tmp), lambda: None, cfg['history_bank'])
            except TypeError as error:
                if adapter is not unified.qwen_adapter or "string indices must be integers" not in str(error):
                    raise
                observed += 1
                continue
            bank = scored[1]
            if (adapter is not qwen_adapter or len(bank.coarse_ids) != 384 or metadata['slots'] != 2400
                    or tuple(bank.coarse_keys.shape) != (14, 384, 256)
                    or tuple(bank.coarse_delta.shape) != (384, 40, 256)):
                raise ValueError('The builder did not install the sealed Qwen bank')
    if observed != 1 or torch.cuda.is_initialized():
        raise ValueError('The CPU check did not reproduce the original loader error')
    return dict(passed=True, original_error_reproduced=True, builder_loaded_wildchat_records=384,
                cuda_initialized=False, source_sha256=sha_file(SOURCE))


def stage_qwen(family, cfg, folder):
    if (family, cfg['method']) != ('qwen', 'ours'):
        raise ValueError('A completed stage would be repeated')
    rebind(unified.stage, ENTRY=ENTRY)(family, cfg, folder)


def run():
    unified.queue.require_controller_limits()
    release, terminal = (read_json(FAILED / name) for name in ('release.json', 'terminal.json'))
    if (not release['released'] or not release['gpu_release']['verified'] or terminal['Running']
            or terminal['OOMKilled'] or terminal['Pid'] != 0 or 'TypeError: string indices must be integers' not in TRACE.read_text()):
        raise ValueError('The failed Qwen worker or its release differs from the audited attempt')
    snapshot = unified.EXECUTION / 'source' / SOURCE.name
    if not snapshot.exists():
        copyfile(SOURCE, snapshot)
    if sha_file(snapshot) != sha_file(SOURCE):
        raise ValueError('The Qwen recovery source changed')
    freeze(MANIFEST, dict(source=str(snapshot), source_sha256=sha_file(snapshot), failed_attempt=str(FAILED),
        trace_sha256=sha_file(TRACE), release_sha256=sha_file(FAILED / 'release.json'),
        deepseek_measurement_sha256=sha_file(unified.ROOT / 'deepseek/probability/measurement.json'),
        bank_sha256=sha_file(unified.HISTORY / 'bank.json')))
    unified.progress('qwen', 'ours', 'recovery_audit', total=1600)
    stage_cpu = rebind(unified.queue.stage_attempt, ROOT=unified.ROOT, EXECUTION=unified.EXECUTION,
        budget=unified.budget, publish=lambda phase, **details: unified.progress('qwen', 'ours', phase, **details))
    stage_cpu('unified-qwen-bank-loader-cpu', PROOF, ['python3', '-B', '-m', ENTRY, 'contracts'])
    if read_json(PROOF)['source_sha256'] != sha_file(snapshot):
        raise ValueError('The Qwen regression receipt differs from the recovery')
    reproduce = FOLDER / 'REPRODUCE.v2.txt'
    if not reproduce.exists():
        copyfile(unified.ROOT / 'REPRODUCE.txt', reproduce)
    resume = _derive(unified.run, (
        ('budget(96 << 20)', 'budget(24 << 20)'),
        ("'history/qwen/bank.json', 'history/qwen/bank.safetensors', 'owners/w1600-qwen-history.json']",
         "'history/qwen/bank.json', 'history/qwen/bank.safetensors', 'owners/w1600-qwen-history.json',\n"
         "                 'recovery/manifest.json', 'recovery/contracts.json',\n"
         "                 'recovery/qwen_bank.json', 'recovery/qwen_bank_contract.json']"),
    ), ENTRY=ENTRY, launch=launch, stage=stage_qwen)
    resume()


def execute(action, path):
    job = read_json(path)
    if job['family'] != 'qwen' or job['method'] != 'ours' or read_json(MANIFEST)['source_sha256'] != sha_file(SOURCE):
        raise ValueError('The worker differs from the audited Qwen recovery')
    def engine(requests, lifetime):
        qwen_adapter(requests, lifetime)(requests, lifetime)

    with patch.object(unified, 'ENTRY', ENTRY), patch.object(unified, 'qwen_engine', engine):
        unified.execute(action, path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'contracts', 'launch', 'run', 'worker', 'engine'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    elif args.action in ('audit', 'contracts'):
        result = check_builder()
        if args.action == 'contracts':
            atomic_json(PROOF, result)
        else:
            print(result)
    else:
        try:
            run()
        except Exception as error:
            unified.progress('qwen', 'ours', 'interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    main()
