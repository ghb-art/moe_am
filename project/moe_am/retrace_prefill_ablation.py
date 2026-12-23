"""Screen and confirm Prefill-only changes after the unified WildChat run."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
from math import isfinite
from pathlib import Path
from random import Random
from shutil import disk_usage, copyfile
import shlex
from statistics import fmean
import subprocess
from time import sleep
from uuid import uuid4

from paper80_v2.resident import _derive

from . import retrace_unified_1600 as upstream, wildchat1600_queue as queue, wildchat1600_runtime as live
from . import paper_wildchat_supervisor as storage, retrace_prefill_runtime as runtime
from .cache_followup_queue import service_state, usable
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_hyperparams import freeze, recover_completed


ENTRY = 'moe_am.retrace_prefill_ablation'
UNIT = 'moe-retrace-prefill-ablation-20261213-v1'
ROOT = upstream.ROOT.with_name('deepseek_retrace_prefill_ablation_v1')
EXECUTION = upstream.EXECUTION.with_name(ROOT.name)
ARMS = dict(A='当前 Prefill', B='缓存与滚动加载', C='ReTrace-Prefill')
SOURCE = Path(__file__).parent
SOURCES = (*upstream.SOURCES, *(SOURCE / name for name in (
    Path(__file__).name, 'retrace_prefill_runtime.py', 'retrace_prefill_native.py', 'retrace_prefill_contracts.py',
    'finemoe_prompt_predict.py', 'finemoe_prompt_predict_native.py', 'finemoe_prefill_overlap.py',
    'qwen36_prefill_route.py', 'qwen36_prefill_cache.py', 'token_endpoint_timing.py',
)))
launch = rebind(queue.launch, ENTRY=ENTRY, UNIT=UNIT)
NATIVE_FIELDS = (*upstream.alpha.NATIVE_FIELDS, 'prompt_routes_sha256', 'forecast_sha256')
SMOKE_FIELDS = ('id', 'generated_ids', 'stop_reason', 'prefill_gate_sha256', 'prefill_moe_sha256',
                'native_sha256', 'prompt_routes_sha256', 'forecast_sha256')


def budget(additional=0):
    usage = storage.budget(additional, root=ROOT, execution=EXECUTION)
    if usage['new_bytes'] + additional > 64 << 20:
        raise RuntimeError('The Prefill comparison would exceed 64 MiB')
    return usage


def progress(phase, **details):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **details))


def cohorts():
    from .qwen36_wildchat_24g import requests

    main, _ = queue.cohort()
    confirm = requests()
    protected = {row['document_group'] for row in confirm}
    by_id = {row['id']: row for row in main}
    if len(confirm) != 80 or any(row != by_id.get(row['id']) for row in confirm):
        raise ValueError('The fixed WildChat 80 must belong to the same sealed 1,600 prompts')
    rng, chosen = Random(17), set()
    for category in sorted({row['category'] for row in main}):
        eligible = [row['id'] for row in main if row['category'] == category and row['document_group'] not in protected]
        chosen.update(rng.sample(eligible, 2))
    screen = [row for row in main if row['id'] in chosen]
    if len(screen) != 16 or sorted(Counter(row['category'] for row in screen).values()) != [2] * 8:
        raise ValueError('Expected an independent two-request screen per category')
    return dict(screen=screen, confirm=confirm)


def accepted(phase, arm):
    folder = ROOT / phase / arm
    proof_path = folder / 'measurement.json'
    owner_path = ROOT / 'owners' / f'prefill-{phase}-{arm}.json'
    if not proof_path.exists() or not owner_path.exists():
        return None
    proof, owner, cfg = (read_json(p) for p in (proof_path, owner_path, folder / 'config.json'))
    if (proof['passed'] is not True or proof['requests'] != cfg['requests'] or proof['binding'] != digest(cfg)
            or owner['sha256'] != sha_file(proof_path) or not usable(Path(owner['attempt']), True)
            or proof['peak_sample_bytes'] > cfg['gpu_sample_bytes']):
        raise ValueError(f'Invalid Prefill result or release for {phase}/{arm}')
    queue.checked_outputs(folder, proof['files'])
    attempt = Path(proof['attempt'])
    rows = [read_json(attempt / 'requests' / f'{index:04d}.json') for index in range(cfg['requests'])]
    if [row['id'] for row in rows] != cfg['request_ids'] or any(
            row['attempt'] != attempt.name or row['binding'] != proof['binding'] for row in rows):
        raise ValueError('A Prefill arm mixed request sequences or cache lifetimes')
    return rows, read_json(attempt / 'smoke.json'), proof


class Requests:
    def __init__(self, job):
        self.job, self.family, self.method = job, 'deepseek', job['arm']
        self.phase = job['phase']
        self.folder = ROOT / self.phase / self.method
        self.cfg = read_json(self.folder / 'config.json')
        main, stream = queue.cohort()
        self.full_index = {row['id']: i for i, row in enumerate(main)}
        self.rows = cohorts()[self.phase]
        if (job['binding'] != digest(self.cfg) or self.cfg['request_ids'] != [row['id'] for row in self.rows]
                or self.cfg['input_sha256'] != stream['rows_sha256']):
            raise ValueError('The selected Prefill cohort changed')
        self.attempt = self.folder / 'attempts' / job['attempt_nonce']
        self.index, self.pending = 0, self.rows
        self.control = accepted(self.phase, 'A') if self.method != 'A' else None
        if self.method != 'A' and self.control is None:
            raise ValueError('The paired Baseline must finish first')

    def guard(self):
        check_lease(self.job['lease_path'])

    def progress(self, phase):
        progress(phase, cohort=self.phase, arm=self.method, completed=self.index, total=len(self.rows),
                 attempt=str(self.attempt))

    def reference(self, row):
        return read_json(Path(self.cfg['decode_reference']) / 'requests' / f"{self.full_index[row['id']]:04d}.json")

    def verify_smoke(self, observed):
        if self.control is not None and any(any(new[k] != old[k] for k in SMOKE_FIELDS)
                for new, old in zip(observed, self.control[1], strict=True)):
            raise ValueError('Prefill changed a real Gate, BF16 output, generation or decode forecast in smoke')

    def save(self, item, stats):
        self.guard()
        row = self.rows[self.index]
        result = dict(index=self.index, binding=self.job['binding'], id=item['id'], category=row['category'],
                      source_input_sha256=row['input_ids_sha256'], model_input_sha256=item['input_ids_sha256'],
                      native_sha256=digest(stats['native_ids']), generated_ids=item['generated_ids'],
                      stop_reason=item['stop_reason'], decode_steps=item['decode_steps'], attempt=self.attempt.name,
                      prompt_routes_sha256=stats['prompt_routes_sha256'], forecast_sha256=digest(stats['ranked_ids']),
                      ttft_ms=item['ttft_ms'], tpot_ms=item['tpot_ms'],
                      prefill_weight_copies=stats['prefill_demand_copies'] + stats['prefill_prefetch_copies'])
        upstream.alpha.verify_native(result, self.reference(row))
        if self.control is not None and any(result[k] != self.control[0][self.index][k] for k in NATIVE_FIELDS):
            raise ValueError('The Prefill change altered true routes, generation or decode forecast IDs')
        if any(not isfinite(t) or t < 0 for t in (result['ttft_ms'], result['tpot_ms']) if t is not None):
            raise ValueError('Invalid token-delivery timing')
        if disk_usage(ROOT).free < storage.FREE_RESERVE + (1 << 20):
            raise RuntimeError('20 GiB free disk reserve would be violated')
        atomic_json(self.attempt / 'requests' / f'{self.index:04d}.json', result)
        self.index += 1
        if self.index == 1 or self.index % 5 == 0 or self.index == len(self.rows):
            self.progress('measuring')
            print(f'{self.phase}/{self.method} {self.index}/{len(self.rows)}', flush=True)


worker = _derive(live.worker, (
    ("        queue.progress(run.family, run.method, 'initializing', completed=first, total=queue.COUNT)",
     "        run.progress('initializing')"),
    ("receipts = queue.completed_rows(run.folder, run.rows, job['binding'])",
     "receipts = queue.completed_rows(run.attempt, run.rows, job['binding'])"),
    ("if len(receipts) != queue.COUNT:", 'if len(receipts) != len(run.rows):'),
    ("{len(receipts)} of {queue.COUNT}", '{len(receipts)} of {len(run.rows)}'),
    ("    segments = {r['attempt'] for r in receipts}\n"
     "    peaks = [queue.EXECUTION / 'workers' / key / 'sample_peak.json' for key in segments]\n"
     "    peak = max(read_json(p)['peak_sample_bytes'] for p in peaks)\n"
     "    files = {f'requests/{i:04d}.json': sha_file(run.folder / 'requests' / f'{i:04d}.json')\n"
     '             for i in range(queue.COUNT)}',
     "    segments = {run.attempt.name}\n"
     "    files = {str(path.relative_to(run.folder)): sha_file(path)\n"
     "             for path in (*sorted((run.attempt / 'requests').glob('*.json')), run.attempt / 'smoke.json',\n"
     "                          run.attempt / 'setup.json', run.attempt / 'sample_peak.json')}"),
    ('requests=queue.COUNT, files=files', 'requests=len(run.rows), files=files'),
    ('completed=queue.COUNT, at=now()', 'completed=len(run.rows), at=now()'),
), Requests=Requests)


def execute(action, path):
    from unittest.mock import patch

    with patch.object(queue, 'ENTRY', ENTRY):
        if action == 'worker':
            worker(path)
        else:
            rebind(live.engine, Requests=Requests, deep_engine=lambda run, lifetime: runtime.engine(run, lifetime, budget))(path)


def run_stage(phase, arm, cfg):
    label = f'prefill-{phase}-{arm}'
    folder = ROOT / phase / arm
    stage = _derive(queue.stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
        ("if done['passed'] is not True or not usable(path,gpu):",
         "if not usable(path,gpu) or (done['passed'] is not True and not recover(path,job,proof)):"),
        ("                raise RuntimeError(f'{label}: scientific result saved but platform revoked before clean exit; inspect {path}')",
         '                return accept(path)'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget,
        publish=lambda phase, **details: progress(phase, **details),
        recover=rebind(recover_completed, TIMING_REQUESTS=cfg['requests']))
    job = dict(stage=label, arm=arm, phase=phase, policy='timing', round=0, binding=digest(cfg))
    progress('waiting_for_gpu', cohort=phase, arm=arm, total=cfg['requests'])
    return stage(label, folder / 'measurement.json', None, gpu=True, job=job)


def upstream_configuration():
    seal = read_json(upstream.ROOT / 'complete.json')
    if not seal['passed'] or seal['requests'] != 3200:
        raise ValueError('The two-model unified ReTrace campaign has not completed')
    queue.checked_outputs(upstream.ROOT, seal['files'])
    reference = upstream.ROOT / 'deepseek/probability'
    original = read_json(reference / 'config.json')
    if (original['gpu_sample_bytes'], original['expert_slots'], original['coarse_records'],
            original['fine_records'], original['scale']) != (13_000_000_000, 428, 384, 64, 1.):
        raise ValueError('The sealed unified Decode differs from the requested settings')
    return original, reference


def wait_for_upstream():
    while (not (upstream.ROOT / 'complete.json').exists()
           or service_state(upstream.UNIT)['ActiveState'] not in ('inactive', 'failed')):
        sleep(30)
    if (upstream.EXECUTION / 'gpu_inflight_or_unknown.json').exists():
        raise RuntimeError('GPU release of the unified ReTrace worker was not verified')
    return upstream_configuration()


def native_build(source):
    from .retrace_prefill_contracts import verify
    from .retrace_prefill_native import build

    parent = EXECUTION / 'native'
    parent.mkdir(exist_ok=True)
    directory = parent / uuid4().hex
    upstream_source = Path(source)
    queue.checked_outputs(upstream_source, read_json(upstream_source / 'build.json')['files'])
    binary = build(upstream_source, directory)
    original, _ = upstream_configuration()
    proof = verify(binary, original['author_path'])
    atomic_json(ROOT / 'native.json', dict(proof, binary=str(binary), binary_sha256=sha_file(binary),
                build_sha256=sha_file(directory / 'build.json')))


def configurations(original, reference, cohorts, sources, binary):
    refs = {**original['reference_files'], str(binary): sha_file(binary),
            str(reference / 'config.json'): sha_file(reference / 'config.json'),
            str(reference / 'measurement.json'): sha_file(reference / 'measurement.json')}
    for phase, rows in cohorts.items():
        for arm in ARMS:
            yield phase, arm, dict(original, prefill_arm=arm, cache_extension=str(binary), requests=len(rows),
                request_ids=[row['id'] for row in rows], decode_reference=str(reference), reference_files=refs,
                queue_sources=sources, prefill_samples=4 if arm == 'C' else 0,
                rolling_demand=1 if arm == 'A' else 3, prefill_speculation_cap=int(arm == 'C'))


def timings(phase, arms):
    from .finemoe_eviction_history_80 import paired_delta

    data, averages, changes = {}, {}, {}
    for arm in arms:
        data[arm], diagnostic, proof = accepted(phase, arm)
        averages[arm] = {name: fmean(row[name] for row in data[arm] if row[name] is not None)
                         for name in ('ttft_ms', 'prefill_weight_copies', 'tpot_ms')}
        averages[arm].update(weight_wait_ms=fmean(row['weight_wait_ms'] for row in diagnostic),
                             peak_sample_bytes=proof['peak_sample_bytes'], diagnostic_requests=len(diagnostic))
    for left, right in (('A', 'B'), ('A', 'C'), ('B', 'C')):
        if left in data and right in data:
            changes[f'{right}-{left}'] = {}
            for field in ('ttft_ms', 'prefill_weight_copies', 'tpot_ms'):
                pairs = [(before[field], after[field]) for before, after in zip(data[left], data[right], strict=True)
                         if before[field] is not None and after[field] is not None]
                changes[f'{right}-{left}'][field] = paired_delta(*zip(*pairs, strict=True))
    return dict(averages=averages, paired=changes)


def select(result):
    ttft = {arm: row['ttft_ms'] for arm, row in result['averages'].items()}
    if ttft['C'] < min(ttft['A'], ttft['B']):
        return ('A', 'B', 'C')
    if ttft['B'] < ttft['A']:
        return ('A', 'B')
    return ()


def report(screen, confirm, chosen):
    lines = ['# DeepSeek ReTrace Prefill 对照', '',
             '三组使用相同的统一版 Decode、独立 WildChat 输入顺序和初始缓存，组内跨请求保留专家与细库。'
             'A 保留当前的真实专家分组、下一专家提前搬运和共享 FFN 重叠。单 Token 输入沿用三组共有的原执行路径。', '',
             'TTFT 为生成开始至 CPU 收到首 Token，TPOT 为首尾 Token 时间差除以生成间隔数。'
             '权重搬运包含所有 Prefill H2D。权重等待为两道独立校验题中，模型流等待真实专家权重事件的累计时间。', '']
    for label, value in (('16 题筛选', screen), ('80 题复测', confirm)):
        if value is None:
            continue
        lines.extend([f'## {label}', '', '| 方法 | TTFT ms/题 | Prefill 搬运次数/题 | 权重等待 ms/题 | TPOT ms/Token |',
                      '|---|---:|---:|---:|---:|'])
        for arm, m in value['averages'].items():
            lines.append(f"| {ARMS[arm]} | {m['ttft_ms']:.3f} | {m['prefill_weight_copies']:.2f} | "
                         f"{m['weight_wait_ms']:.3f} | {m['tpot_ms']:.3f} |")
        lines.append('')
        for pair, deltas in value['paired'].items():
            first, later = deltas['ttft_ms'], deltas['tpot_ms']
            lines.append(f"{pair} 的 TTFT 差值为 {first['per_request']:+.3f} ms/题，95% 区间 "
                         f"[{first['lower95']:+.3f}, {first['upper95']:+.3f}]。TPOT 差值为 "
                         f"{later['per_request']:+.3f} ms/Token，95% 区间 [{later['lower95']:+.3f}, {later['upper95']:+.3f}]。")
        lines.append('')
    if not chosen:
        lines.extend(['两种修改在 16 题上的平均 TTFT 均未下降，按预设规则保留当前 Prefill。', ''])
    else:
        lines.extend([f"进入 80 题的组别为 {'、'.join(chosen)}。", ''])
    out = ROOT / 'report'
    atomic_json(out / 'metrics.json', dict(screen=screen, confirm=confirm, advanced=chosen))
    temporary = out / 'summary.tmp'
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temporary.replace(out / 'summary.md')


def run():
    queue.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = ROOT / 'complete.json'
        if seal.exists():
            queue.checked_outputs(ROOT, read_json(seal)['files'])
            return
        groups = cohorts()
        budget(24 << 20)
        sources = {source.name: sha_file(source) for source in SOURCES}
        freeze(ROOT / 'schedule.json', dict(upstream=str(upstream.ROOT / 'complete.json'), sources=sources,
            screening={name: [row['id'] for row in records] for name, records in groups.items()},
            selection='lower paired mean TTFT; confirm A/B/C if C best, A/B if B best'))
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        for path in SOURCES:
            if not (snapshot / path.name).exists():
                copyfile(path, snapshot / path.name)
        queue.checked_outputs(snapshot, sources)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        progress('waiting_for_unified_1600', upstream_unit=upstream.UNIT)
        original, reference = wait_for_upstream()
        queue.checked_outputs(SOURCE, sources)
        cpu = rebind(queue.stage_attempt, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=progress)
        cpu('prefill-build', ROOT / 'native.json', ['python3', '-B', '-m', ENTRY, 'build',
                                                  '--job', str(Path(original['cache_extension']).parent)])
        native = read_json(ROOT / 'native.json')
        binary = Path(native['binary'])
        queue.checked_outputs(binary.parent, read_json(binary.parent / 'build.json')['files'])
        if native['binary_sha256'] != sha_file(binary) or native['build_sha256'] != sha_file(binary.parent / 'build.json'):
            raise ValueError('The private Prefill cache build changed')
        configs = {(phase, arm): cfg for phase, arm, cfg in configurations(original, reference, groups, sources, binary)}
        files = ['schedule.json', 'native.json', 'REPRODUCE.txt', 'report/summary.md', 'report/metrics.json']

        def execute_phase(phase, arms):
            for arm in arms:
                folder = ROOT / phase / arm
                cfg = configs[phase, arm]
                freeze(folder / 'config.json', cfg)
                if accepted(phase, arm) is None:
                    run_stage(phase, arm, cfg)
                if accepted(phase, arm) is None:
                    raise ValueError(f'Incomplete Prefill measurement for {phase}/{arm}')
                files.extend((f'{phase}/{arm}/config.json', f'{phase}/{arm}/measurement.json',
                              f'owners/prefill-{phase}-{arm}.json'))
            return timings(phase, arms)

        screen = execute_phase('screen', tuple(ARMS))
        chosen = select(screen)
        freeze(ROOT / 'screen/decision.json', dict(advance=list(chosen), results=screen))
        files.append('screen/decision.json')
        report(screen, None, chosen)
        confirm = execute_phase('confirm', chosen) if chosen else None
        report(screen, confirm, chosen)
        atomic_json(seal, dict(passed=True, screened=48, confirmed=80 * len(chosen),
                               files={name: sha_file(ROOT / name) for name in files}, at=now()))
        progress('complete', screened=48, confirmed=80 * len(chosen))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'build', 'launch', 'run', 'worker', 'engine', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        try:
            run()
        except Exception as error:
            progress('interrupted', error=repr(error))
            raise
    elif args.action == 'build':
        native_build(args.job)
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    elif args.action == 'audit':
        for phase, rows in cohorts().items():
            print(phase, len(rows), dict(sorted(Counter(row['category'] for row in rows).items())))
        print(budget(24 << 20))
    else:
        print(read_json(ROOT / 'status.json') if (ROOT / 'status.json').exists() else {'phase': 'not_started'})


if __name__ == '__main__':
    main()
