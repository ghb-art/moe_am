"""Follow the Prefill ablation with a matched 1,600-request WildChat run."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
from pathlib import Path
import shlex
from shutil import disk_usage
from statistics import fmean
import subprocess
from time import monotonic, sleep
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import retrace_prefill_ablation as prefill, retrace_prefill_inference_repair as repaired
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.retrace_prefill_wildchat1600'
UNIT = 'moe-retrace-prefill-wildchat1600-20261215-v1'
ROOT = prefill.ROOT.with_name('deepseek_retrace_prefill_wildchat1600_v1')
EXECUTION = prefill.EXECUTION.with_name(ROOT.name)
SOURCE = Path(__file__).resolve()
SCOPE = 'full'
COUNT = 1600
RESERVE = 24 << 20
METRICS = ('ttft_ms', 'prefill_weight_copies', 'tpot_ms')
DISK_ERROR = '20 GiB free disk reserve would be violated'
budget = rebind(prefill.budget, ROOT=ROOT, EXECUTION=EXECUTION)
progress = rebind(prefill.progress, ROOT=ROOT)
launch = rebind(prefill.launch, ENTRY=ENTRY, UNIT=UNIT)
stage = rebind(repaired.launch_stage, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, progress=progress, ENTRY=ENTRY)


def measurements(arm):
    folder = ROOT / SCOPE / arm
    cfg, proof = (read_json(folder / name) for name in ('config.json', 'measurement.json'))
    owner = read_json(ROOT / 'owners' / f'prefill-{SCOPE}-{arm}.json')
    if (not proof['passed'] or proof['requests'] != COUNT or proof['binding'] != digest(cfg)
            or owner['sha256'] != sha_file(folder / 'measurement.json') or not usable(Path(owner['attempt']), True)
            or proof['peak_sample_bytes'] > cfg['gpu_sample_bytes']):
        raise ValueError(f'The Prefill result, binding, memory cap or release differs for {arm}')
    checked_outputs(folder, proof['files'])
    rows = prefill.queue.completed_rows(folder, prefill.queue.cohort()[0], proof['binding'])
    if len(rows) != COUNT or [row['id'] for row in rows] != cfg['request_ids']:
        raise ValueError(f'Incomplete WildChat receipt sequence for {arm}')
    return rows, read_json(folder / 'smoke.json'), proof


def cohort():
    return {SCOPE: prefill.queue.cohort()[0]}


def baseline(phase, arm):
    if phase != SCOPE or arm != 'A':
        raise ValueError('Expected the matched full-stream baseline')
    return measurements(arm)


initialize_request = rebind(prefill.Requests.__init__, ROOT=ROOT, cohorts=cohort, accepted=baseline)


class Requests(prefill.Requests):
    def __init__(self, job):
        initialize_request(self, job)
        self.prefix = prefill.queue.completed_rows(self.folder, self.rows, job['binding'])
        self.index = len(self.prefix)
        self.pending = self.rows[self.index:]

    progress = rebind(prefill.Requests.progress, progress=progress)
    save = _derive(prefill.Requests.save, ((
        "atomic_json(self.attempt / 'requests' / f'{self.index:04d}.json', result)",
        "path = self.folder / 'requests' / f'{self.index:04d}.json'\n"
        "    if path.exists():\n        raise ValueError(f'A completed request would be overwritten: {path}')\n"
        "    atomic_json(path, result)",
    ),), ROOT=ROOT)


def smoke(run, engine, measure):
    prefill.runtime.smoke(run, engine, measure)
    current = read_json(run.attempt / 'smoke.json')
    saved = run.folder / 'smoke.json'
    if saved.exists():
        for before, after in zip(read_json(saved), current, strict=True):
            if any(before[key] != after[key] for key in prefill.SMOKE_FIELDS):
                raise ValueError('A restarted Prefill engine changed its smoke fingerprints')
    else:
        atomic_json(saved, current)
    if not run.prefix:
        return

    # The iterator begins after the shared runtime has reset its smoke history.
    def resume_measuring():
        run.progress('restoring_warm_prefix')
        started = monotonic()
        for index, old in enumerate(run.prefix):
            run.guard()
            item = measure(engine, run.rows[index], run.cfg['max_new_tokens'])
            stats = engine.summarize(item['decode_steps'])
            item = dict(item, model_input_sha256=item['input_ids_sha256'], native_sha256=digest(stats['native_ids']),
                        prompt_routes_sha256=stats['prompt_routes_sha256'], forecast_sha256=digest(stats['ranked_ids']))
            if any(item[key] != old[key] for key in prefill.NATIVE_FIELDS):
                raise ValueError(f'Warm-prefix replay changed a recorded request at index {index}')
        atomic_json(run.attempt / 'prefix.json', dict(requests=len(run.prefix), seconds=monotonic()-started))
        run.progress('measuring')
        yield from run.rows[len(run.prefix):]

    run.pending = resume_measuring()


worker = _derive(prefill.live.worker, (
    ("        queue.progress(run.family, run.method, 'initializing', completed=first, total=queue.COUNT)",
     "        run.progress('initializing')"),
    ("    atomic_json(run.folder / 'measurement.json', dict(",
     "    files['smoke.json'] = sha_file(run.folder / 'smoke.json')\n"
     "    atomic_json(run.folder / 'measurement.json', dict("),
), Requests=Requests)


def deep_engine(run, lifetime):
    lifetime.enter_context(patch.object(prefill.upstream, 'deep_adapter', repaired.previous.deep_adapter))
    if run.method in ('B', 'C'):
        lifetime.enter_context(patch.object(prefill.runtime, 'rolling_prompt', repaired.rolling_prompt))
    rebind(prefill.runtime.engine, smoke=smoke)(run, lifetime, budget)


engine = rebind(prefill.live.engine, Requests=Requests, deep_engine=deep_engine)


@contextmanager
def workspace(job):
    if (job['phase'], job['arm']) not in {(SCOPE, arm) for arm in prefill.ARMS}:
        raise ValueError('The worker is outside the full Prefill comparison')
    with patch.multiple(prefill.queue, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION):
        yield


def wait_for_small_run():
    upstream = prefill.ROOT / 'complete.json'
    progress('waiting_for_prefill_screen', upstream=str(upstream), requests_per_arm=COUNT)
    while not upstream.is_file():
        sleep(30)
    with (prefill.EXECUTION / 'controller.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if (prefill.EXECUTION / 'gpu_inflight_or_unknown.json').exists():
            raise RuntimeError('The preceding Prefill run has no confirmed GPU release')
        seal = read_json(upstream)
        if not seal['passed'] or seal['screened'] != 48:
            raise ValueError('The 16-question screen and its scheduled follow-up are incomplete')
        checked_outputs(prefill.ROOT, seal['files'])
    return upstream


def wait_for_space():
    floor = prefill.storage.FREE_RESERVE + RESERVE
    if disk_usage(ROOT.parent).free < floor:
        print('Prefill confirmation is waiting for the existing disk reserve', flush=True)
        while disk_usage(ROOT.parent).free < floor:
            sleep(30)
    budget(RESERVE)


def run_arm(phase, arm, cfg):
    while True:
        wait_for_space()
        try:
            stage(phase, arm, cfg)
            return
        except RuntimeError as error:
            if (str(error) not in (DISK_ERROR, 'Experiment storage budget: ' + DISK_ERROR)
                    or (EXECUTION / 'gpu_inflight_or_unknown.json').exists()):
                raise
            print(f'{arm} paused at the disk reserve. Saved requests will be reused.', flush=True)
            sleep(30)


def report(excluded):
    from .paper1600_report import paired_system

    measured = {arm: measurements(arm) for arm in prefill.ARMS}
    panels = {}
    for label, keep in [('全量 1,600 题', lambda _: True), ('剔除固定 16／80 题', lambda row: row['id'] not in excluded)]:
        rows = {arm: [dict(row, request_id=row['id']) for row in data[0] if keep(row)]
                for arm, data in measured.items()}
        panels[label] = dict(requests=len(rows['A']), averages={arm: {
            key: fmean(row[key] for row in block if row[key] is not None) for key in METRICS}
            for arm, block in rows.items()}, paired={
            right + '-' + left: {key: paired_system(rows[left], rows[right], key, block_size=40) for key in METRICS}
            for left, right in [('A', 'B'), ('A', 'C'), ('B', 'C')]})
    diagnostics = {arm: dict(weight_wait_ms=fmean(row['weight_wait_ms'] for row in smoke_rows),
                             diagnostic_requests=len(smoke_rows), gpu_peak_bytes=proof['peak_sample_bytes'],
                             segments=len(proof['segments'])) for arm, (_, smoke_rows, proof) in measured.items()}
    lines = ['# DeepSeek Prefill 1,600 题复测', '',
             '三组复用相同的 13 GB、428 槽、固定 WildChat 顺序和 Decode。组内保留跨请求缓存。'
             'GPU 中断后重放已保存的前缀以恢复暖缓存，重放耗时另存。', '',
             'TTFT 截止于 CPU 收到首 Token。TPOT 按首尾 Token 之间的生成间隔统计。'
             '权重等待在每组两道诊断请求上测量。区间采用类内连续 40 题的 2,000 次配对块 bootstrap。', '']
    for label, panel in panels.items():
        lines.extend([f"## {label}（{panel['requests']} 题）", '',
                      '| 方法 | TTFT ms/题 | Prefill 搬运次数/题 | TPOT ms/Token |',
                      '|---|---:|---:|---:|'])
        for arm, values in panel['averages'].items():
            lines.append(f"| {prefill.ARMS[arm]} | {values['ttft_ms']:.3f} | "
                         f"{values['prefill_weight_copies']:.2f} | {values['tpot_ms']:.3f} |")
        lines.append('')
        for pair, value in panel['paired'].items():
            d = value['ttft_ms']
            lines.append(f"{pair} 的 TTFT 差值为 {d['difference']:+.3f} ms/题，"
                         f"95% 区间 [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]。")
        lines.append('')
    lines.extend(['## 权重等待诊断', ''])
    for arm, value in diagnostics.items():
        lines.append(f"- {prefill.ARMS[arm]}在两道诊断题上平均等待 {value['weight_wait_ms']:.3f} ms/题。")
    output = ROOT / 'report'
    atomic_json(output / 'metrics.json', dict(panels=panels, diagnostics=diagnostics))
    temporary = output / 'summary.tmp'
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temporary.replace(output / 'summary.md')


def run():
    prefill.queue.require_controller_limits()
    wait_for_space()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = ROOT / 'complete.json'
        if seal.exists():
            checked_outputs(ROOT, read_json(seal)['files'])
            return
        predecessor = wait_for_small_run()
        wait_for_space()
        original, reference = prefill.upstream_configuration()
        rows, stream = prefill.queue.cohort()
        small = read_json(prefill.ROOT / 'schedule.json')
        excluded = sorted({rid for ids in small['screening'].values() for rid in ids})
        if len(rows) != COUNT or len(excluded) != 96 or not set(excluded) <= {row['id'] for row in rows}:
            raise ValueError('The frozen 1,600-question cohort or development subset differs')
        native = read_json(prefill.ROOT / 'native.json')
        binary = Path(native['binary'])
        if not native['passed'] or sha_file(binary) != native['binary_sha256']:
            raise ValueError('The validated Prefill cache binary changed')
        source_files = (SOURCE, Path(repaired.__file__), Path(repaired.labels.__file__))
        sources = {**small['sources'], **{p.name: sha_file(p) for p in source_files}}
        checked_outputs(prefill.SOURCE, sources)
        prefill.freeze(ROOT / 'schedule.json', dict(requests_per_arm=COUNT, arms=list(prefill.ARMS),
            requests_sha256=stream['rows_sha256'], order_sha256=stream['order_sha256'], sources=sources,
            predecessor=str(predecessor), predecessor_sha256=sha_file(predecessor), development_ids=excluded))
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        files = ['schedule.json', 'REPRODUCE.txt', 'report/summary.md', 'report/metrics.json']
        for phase, arm, cfg in prefill.configurations(original, reference, {SCOPE: rows}, sources, binary):
            path = ROOT / phase / arm
            prefill.freeze(path / 'config.json', cfg)
            owner = ROOT / 'owners' / f'prefill-{phase}-{arm}.json'
            if not owner.exists():
                run_arm(phase, arm, cfg)
            measurements(arm)
            files.extend((f'{phase}/{arm}/config.json', f'{phase}/{arm}/measurement.json', str(owner.relative_to(ROOT))))
        report(set(excluded))
        atomic_json(seal, dict(passed=True, requests_per_arm=COUNT, requests=COUNT*len(prefill.ARMS),
                               files={name: sha_file(ROOT / name) for name in files}, at=now()))
        progress('complete', requests_per_arm=COUNT, completed=COUNT*len(prefill.ARMS))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'engine', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        print(dict(arms=list(prefill.ARMS), requests=len(cohort()[SCOPE]), storage=budget(RESERVE)))
    elif args.action == 'status':
        path = ROOT / 'status.json'
        print(read_json(path) if path.is_file() else {'phase': 'not_started'})
    elif args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action in ('worker', 'engine'):
        with workspace(read_json(args.job)):
            (worker if args.action == 'worker' else engine)(args.job)
    else:
        try:
            run()
        except Exception as error:
            progress('interrupted', error=repr(error))
            raise
