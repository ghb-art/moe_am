"""Run the four-arm WildChat 80 experiment in the existing guarded environment."""

import argparse
import csv
import fcntl
import random
from pathlib import Path

from . import cache_followup_queue as baseline
from .common import atomic_json, digest, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as disk_budget


ROOT = baseline.ROOT.with_name('deepseek_wildchat_lru24g_idle_twoahead_v1')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
PROJECT = baseline.PROJECT
INPUTS = baseline.ROOT.with_name('deepseek_paper_wildchat1600_v1') / 'inputs/repeat80.jsonl'
ARMS = ('A', 'B', 'C', 'D')
UNIT = 'moe-wildchat-idle-twoahead-v1'


def launch_command():
    command = ['systemd-run', f'--unit={UNIT}', f'--working-directory={PROJECT}',
               '-p', 'CPUQuota=200%', '-p', 'MemoryMax=4G', '-p', 'Nice=15']
    for device in ('/dev/disk/by-label/MOE_SYSTEM', '/dev/disk/by-label/MOE_DATA'):
        command.extend(('-p', f'IOReadBandwidthMax={device} 134217728',
                        '-p', f'IOWriteBandwidthMax={device} 33554432'))
    return [*command, '/usr/bin/python3', '-B', '-u', '-m', 'moe_am.idle_twoahead', 'run']


def budget(extra=0):
    return disk_budget(extra, root=ROOT, execution=EXECUTION)


def publish(phase, **detail):
    atomic_json(ROOT / 'status.json', dict(phase=phase, updated=now(), **detail))


def schedule():
    yield from (('smoke', arm, 0) for arm in ARMS)
    order = list(ARMS)
    random.Random(17).shuffle(order)
    for round_no in range(3):
        shifted = order[round_no:] + order[:round_no]
        yield from (('timing', arm, round_no) for arm in shifted)
    yield from (('diagnose', arm, 0) for arm in ('B', 'D'))


def cell(stage, arm, round_no):
    return ROOT / 'runs' / stage / 'lru' / arm / f'r{round_no}'


def configuration():
    reference = baseline.ROOT / 'config.json'
    cfg = read_json(reference)
    if ((cfg['coarse'], cfg['fine'], cfg['attention_percent']) != (384, 64, 40)
            or cfg['sources'] != baseline.source_manifest()):
        raise ValueError('The frozen 384+64, 40:60 reference changed')
    references = {}
    order = None
    for raw_arm in ('demand', 'local'):
        for round_no in range(3):
            folder = baseline.ROOT / 'runs/timing/lru' / raw_arm / f'r{round_no}'
            receipt_path = folder / 'complete.json'
            receipt = read_json(receipt_path)
            baseline.checked_outputs(folder, receipt['files'])
            if (receipt['passed'] is not True or receipt['rows'] != 80 or receipt['policy'] != 'lru'
                    or (receipt['arm'], receipt['round'], receipt['binding'])
                    != (raw_arm, round_no, cfg['binding'])):
                raise ValueError(f'Invalid reference receipt {receipt_path}')
            if order is not None and receipt['order_sha256'] != order:
                raise ValueError('Frozen reference order differs between cells')
            order = receipt['order_sha256']
            references[str(receipt_path)] = sha_file(receipt_path)
    from . import paper1600_run_control, paper1600_source_manifest
    system_reference = read_json(paper1600_run_control.ROOT / 'config.json')['source_sha256']
    observed = paper1600_source_manifest.current()
    if any(observed.get(name) != sha for name, sha in system_reference.items()):
        raise ValueError('Frozen system reference sources changed')
    sources = cfg['sources'] | system_reference
    for pattern in ('moe_am/idle_twoahead*.py', 'tests/test_idle_twoahead*.py'):
        sources.update({str(path.relative_to(PROJECT)): sha_file(path) for path in PROJECT.glob(pattern)})
    for name in ('moe_am/gap80_probe.py', 'moe_am/gap80_attention_window_probe.py'):
        sources[name] = sha_file(PROJECT / name)
    return dict(schema=1, seed=17, requests=80, rounds=3, expert_cache='layered_lru',
                slots=895, resident_layers=[1], max_prefetch_inflight=1,
                sample_bytes=24_000_000_000, allocator_bytes=22_000_000_000,
                input_path=str(INPUTS), input_sha256=sha_file(INPUTS), order_sha256=order,
                reference_root=str(baseline.ROOT), reference_config_sha256=sha_file(reference),
                references=references, coarse=384, fine=64, attention_percent=40,
                bank_root=cfg['bank_root'], history_binding=cfg['binding'], sources=sources,
                arms=dict(A='demand', B='one_ahead', C='one_ahead_and_twoahead_prediction',
                          D='one_ahead_and_idle_twoahead_copy'))


def verify_smokes():
    native, regular, extra = [], [], []
    for arm in ARMS:
        folder = cell('smoke', arm, 0)
        with (folder / 'requests.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 2 or any(int(row['decode_steps']) != 8 for row in rows):
            raise ValueError('Both fixed smoke requests must complete eight decode steps')
        native.append([(r['id'], r['generated_sha256'], r['stop_reason'], r['native_expert_sha256'])
                       for r in rows])
        if arm != 'A':
            regular.append([r['prediction_sha256'] for r in rows])
        if arm in ('C', 'D'):
            extra.append([r['twoahead_prediction_sha256'] for r in rows])
    if (not all(x == native[0] for x in native) or not all(regular[0])
            or not all(x == regular[0] for x in regular) or not all(extra[0]) or extra[0] != extra[1]):
        raise ValueError('Smoke native, normal forecast or early forecast stream differs between arms')
    atomic_json(ROOT / 'smoke_verified.json', dict(passed=True, arms=list(ARMS),
                rows=8, decode_steps_per_request=8,
                files={arm: sha_file(cell('smoke', arm, 0) / 'complete.json') for arm in ARMS}))


def contracts():
    from types import SimpleNamespace
    import unittest
    import torch

    from .idle_twoahead_predict import _preview_route
    from .wildchat_ready_cpu import load

    suite = unittest.defaultTestLoader.discover(str(PROJECT / 'tests'), 'test_idle_twoahead*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun == 0 or torch.cuda.is_initialized():
        raise RuntimeError('CPU-only contracts failed')
    # Run a real invocation of the already deployed CPU route with independent
    # BF16 reference additions and both the dense and ordinary boundaries.
    torch.set_num_threads(1)
    generator = torch.Generator(device='cpu').manual_seed(17)
    tensors = [torch.randn(2048, generator=generator).to(torch.bfloat16) for _ in range(9)]
    e, a0, m0, a1, m1, a2, m2, a3, gamma = tensors
    weight = torch.randn(64, 2048, generator=generator)
    route = load().ScoredRoute(gamma, weight)
    pairs = {1: (m0, a1), 2: (m1, a2), 3: (m2, a3)}

    def values(_winner, layer):
        return tuple(t.view(torch.uint16).numpy() for t in pairs[layer])

    request = SimpleNamespace(current={('e', 0): e, ('a', 0): a0},
                              state=SimpleNamespace(values=values),
                              predictor=SimpleNamespace(native=SimpleNamespace(routes={2: route, 3: route})))
    states = [(((e + a0) + m0) + a1 + m1) + a2, (e + m2) + a3]
    for source_layer, wanted_state in enumerate(states, 1):
        ids, scores, ranked, reason = _preview_route(request, source_layer, {}, {'state': e})
        scores_ref = torch.softmax(torch.nn.functional.linear((gamma * wanted_state).float().reshape(1, 1, 2048),
                                                                weight), dim=-1)
        values_ref, ids_ref = scores_ref.topk(6, dim=-1, sorted=False)
        if (reason is not None or ids != ids_ref.reshape(-1).tolist()
                or scores != values_ref.reshape(-1).tolist() or len(ranked) != 6):
            raise RuntimeError('Independent CPU gamma route reference differs')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU contracts initialized CUDA')
    budget(4096)
    atomic_json(ROOT / 'contracts.json', dict(passed=True, tests=result.testsRun,
                skipped=len(result.skipped), torch=str(torch.__version__), cuda_initialized=False,
                native_cpu_route_checks=2,
                config_sha256=sha_file(ROOT / 'config.json')))


def run():
    import shlex
    from .paper1600_run_control import require_controller_limits
    from paper80_v2.resident import _derive

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / 'complete.json').exists():
            return
        try:
            cfg = configuration()
            cfg_path = ROOT / 'config.json'
            if cfg_path.exists() and read_json(cfg_path) != cfg:
                raise ValueError('The frozen experiment configuration differs')
            if not cfg_path.exists():
                budget(8 << 20)
                atomic_json(cfg_path, cfg)
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n\n'
                'python3 -B -m moe_am.idle_twoahead status\n', encoding='utf8')
            # Reuse the fixed-image owner, business lease, and container release workflow.
            attempt = _derive(baseline.stage_attempt, (
                ("'moe_am.cache_followup_live'", "'moe_am.idle_twoahead_worker'"),
            ), ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            binding = digest(cfg)
            jobs = list(schedule())
            atomic_json(ROOT / 'schedule.json', dict(jobs=jobs, binding=binding))
            publish('contracts', completed_cells=0, total_cells=len(jobs))
            attempt('idle2_contracts', ROOT / 'contracts.json',
                    ['python3', '-B', '-m', 'moe_am.idle_twoahead', 'contracts'])
            for index, (stage, arm, round_no) in enumerate(jobs):
                if index == len(ARMS):
                    verify_smokes()
                folder = cell(stage, arm, round_no)
                label = f'idle2_{stage}_{arm.lower()}_r{round_no}'
                publish(stage, arm=arm, round=round_no + 1, completed_cells=index,
                        total_cells=len(jobs), progress=str(folder / 'progress.json'))
                job = dict(stage=stage, policy='lru', arm=arm, round=round_no, binding=binding,
                           output=str(folder), config_sha256=sha_file(cfg_path))
                attempt(label, folder / 'complete.json', None, gpu=True, job=job)
            publish('report', completed_cells=len(jobs), total_cells=len(jobs))
            report = ROOT / 'report/complete.json'
            attempt('idle2_report', report, ['python3', '-B', '-m', 'moe_am.idle_twoahead_report',
                    '--root', str(ROOT)])
            atomic_json(ROOT / 'complete.json', dict(passed=True, config_sha256=sha_file(cfg_path),
                        report_sha256=sha_file(report), schedule_sha256=sha_file(ROOT / 'schedule.json')))
            publish('complete', report=str(ROOT / 'report/summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'status', 'contracts', 'start'))
    command = parser.parse_args().command
    if command == 'run':
        run()
        return
    if command == 'contracts':
        contracts()
        return
    if command == 'start':
        import subprocess
        subprocess.run(launch_command(), check=True)
        return
    path = ROOT / 'status.json'
    state = read_json(path) if path.exists() else dict(phase='not_started')
    progress = Path(state['progress']) if 'progress' in state else None
    if progress is not None and progress.is_file():
        state['request_progress'] = read_json(progress)
    print(json.dumps(state, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
