"""Resume the sealed ReTrace schedule with the projection closure preserved."""

from argparse import ArgumentParser
from contextlib import ExitStack
from inspect import getclosurevars
from pathlib import Path
from shutil import copyfile
import subprocess
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import retrace_prefill_ablation as prefill, retrace_unified_1600 as unified
from .cache_followup_queue import service_state
from .common import atomic_json, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_hyperparams import freeze


ENTRY = 'moe_am.retrace_unified_recovery'
UNIFIED_UNIT = 'moe-retrace-unified-wildchat1600-20261214-v2'
PREFILL_UNIT = 'moe-retrace-prefill-ablation-20261214-v2'
SOURCE = Path(__file__).resolve()
FAILED = unified.EXECUTION / 'guard/attempts/ecf-w1600-deepseek-probability_20261214T034408_a6d63cce'
TRACE = unified.EXECUTION / 'workers/41ca3669ad0a414d96e53daac001d36a/engine.log'


def derive_with_closure(function, edits):
    return _derive(function, edits, **getclosurevars(function).nonlocals)


deep_adapter = rebind(unified.deep_adapter, _derive=derive_with_closure)


def launch_command(campaign):
    original, unit, action = ((unified, UNIFIED_UNIT, 'run') if campaign == 'unified'
                              else (prefill, PREFILL_UNIT, 'prefill'))
    command = rebind(original.launch, UNIT=unit, ENTRY=ENTRY)()
    return [*command[:-1], action]


def check_projection():
    import numpy as np
    import torch

    from . import deepseek_oneahead_groups_80 as one, deepseek_shifted_groups as shifted

    with ExitStack() as lifetime, torch.inference_mode():
        lifetime.enter_context(one.installed())
        _, base = shifted.current.base.accepted.previous.existing.mixed_capture(shifted.PLAN)
        original = shifted.capture_type(base).request_type.project_delta
        deep_adapter(lifetime)
        fixed = shifted.capture_type(base).request_type.project_delta
        shape = (27, 64)
        states = torch.arange(27 * 64, dtype=torch.float32).reshape(shape).div(32).to(torch.bfloat16)
        layers = tuple(range(1, 27))
        projections = {layer: SimpleNamespace(base=lambda value: value.float(),
                                               contribution=lambda value, _: value.float()) for layer in layers}
        for cached in (False, True):
            keys = {layer: states[source].float() for layer, source in shifted.PLAN.earlier.items()} if cached else {}
            predictor = SimpleNamespace(projections=projections, source_projections=keys)
            request = SimpleNamespace(predictor=predictor, a=states, m=states)
            def context():
                return SimpleNamespace(request=request, smoke=True, checked_projections=0,
                                       reused_projections=0, recomputed_projections=0)
            before, after = context(), context()
            array = np.empty((26, 64), dtype=np.float32)
            tensor = torch.empty((26, 64), dtype=torch.float32)
            original(before, states, array)
            fixed(after, states, tensor)
            if not torch.equal(torch.from_numpy(array), tensor) or vars(before) != vars(after):
                raise ValueError('Tensor history differs from the original true projection update')
    if torch.cuda.is_initialized():
        raise RuntimeError('The CPU closure check initialized CUDA')
    return dict(passed=True, layers=26, reused_and_recomputed_paths=True, cuda_initialized=False,
                source_sha256=sha_file(SOURCE))


def record_recovery(campaign):
    original = unified if campaign == 'unified' else prefill
    directory = original.ROOT / 'recovery'
    snapshot = original.EXECUTION / 'source' / SOURCE.name
    if not snapshot.exists():
        copyfile(SOURCE, snapshot)
    if sha_file(snapshot) != sha_file(SOURCE):
        raise ValueError('The recovery source changed')
    old = directory / 'REPRODUCE.v1.txt'
    if not old.exists():
        directory.mkdir(parents=True, exist_ok=True)
        copyfile(original.ROOT / 'REPRODUCE.txt', old)
    release = read_json(FAILED / 'release.json')
    terminal = read_json(FAILED / 'terminal.json')
    if not (release['released'] and release['gpu_release']['verified'] and not terminal['OOMKilled']
            and not terminal['Running'] and terminal['Pid'] == 0 and 'NameError: name \'source_for_history\'' in TRACE.read_text()):
        raise ValueError('The failed worker or its GPU release differs from the audited attempt')
    freeze(directory / 'manifest.json', dict(source=str(snapshot), source_sha256=sha_file(snapshot),
        failed_attempt=str(FAILED), trace_sha256=sha_file(TRACE), release_sha256=sha_file(FAILED / 'release.json'),
        history_sha256=sha_file(unified.HISTORY / 'bank.json'), source_schedule_sha256=sha_file(original.ROOT / 'schedule.json')))


def run_unified():
    unified.progress(None, None, 'recovery_audit')
    record_recovery('unified')
    audit = unified.ROOT / 'recovery/contracts.json'
    stage = rebind(unified.queue.stage_attempt, ROOT=unified.ROOT, EXECUTION=unified.EXECUTION,
                   budget=unified.budget, publish=lambda phase, **details: unified.progress(None, None, phase, **details))
    stage('unified-projection-closure-cpu', audit, ['python3', '-B', '-m', ENTRY, 'contracts'])
    if read_json(audit)['source_sha256'] != sha_file(SOURCE):
        raise ValueError('The regression receipt differs from the active recovery')
    run = _derive(unified.run, (
        ('budget(96 << 20)', 'budget(32 << 20)'),
        ("'history/qwen/bank.json', 'history/qwen/bank.safetensors', 'owners/w1600-qwen-history.json']",
         "'history/qwen/bank.json', 'history/qwen/bank.safetensors', 'owners/w1600-qwen-history.json',\n"
         "                 'recovery/manifest.json', 'recovery/contracts.json']"),
    ), ENTRY=ENTRY, launch=lambda: launch_command('unified'), stage=rebind(unified.stage, ENTRY=ENTRY))
    run()


def run_prefill():
    record_recovery('prefill')
    def wait():
        while service_state(UNIFIED_UNIT)['ActiveState'] not in ('inactive', 'failed'):
            sleep(30)
        return prefill.wait_for_upstream()

    run = _derive(prefill.run, ((
        "'report/summary.md', 'report/metrics.json']",
        "'report/summary.md', 'report/metrics.json', 'recovery/manifest.json']",
    ),), ENTRY=ENTRY, launch=lambda: launch_command('prefill'), wait_for_upstream=wait,
       run_stage=rebind(prefill.run_stage, ENTRY=ENTRY),
       upstream=SimpleNamespace(ROOT=unified.ROOT, UNIT=UNIFIED_UNIT))
    run()


def execute(action, path):
    campaign = prefill if read_json(path).get('phase') in ('screen', 'confirm') else unified
    if read_json(campaign.ROOT / 'recovery/manifest.json')['source_sha256'] != sha_file(SOURCE):
        raise ValueError('The scheduled projection recovery changed')
    with patch.object(campaign, 'ENTRY', ENTRY), patch.object(unified, 'deep_adapter', deep_adapter):
        campaign.execute(action, path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'contracts', 'launch', 'run', 'prefill', 'worker', 'engine', 'build'))
    parser.add_argument('--campaign', choices=('unified', 'prefill'), default='unified')
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch_command(args.campaign), check=True)
    elif args.action in ('audit', 'contracts'):
        result = check_projection()
        if args.action == 'contracts':
            atomic_json(unified.ROOT / 'recovery/contracts.json', result)
        else:
            print(result)
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    elif args.action == 'build':
        prefill.native_build(args.job)
    else:
        try:
            (run_unified if args.action == 'run' else run_prefill)()
        except Exception as error:
            if args.action == 'run':
                unified.progress(None, None, 'interrupted', error=repr(error), at_recovery=now())
            else:
                prefill.progress('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    main()
