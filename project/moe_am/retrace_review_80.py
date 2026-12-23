"""Guarded 80-question DeepSeek review and replacement-attribution benchmark."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import fcntl
from pathlib import Path
import random
import shlex
import shutil
import subprocess
from unittest.mock import patch
from uuid import uuid4

from paper80_v2.resident import _derive

from . import retrace_hyperparams as previous
from . import wildchat1600_runtime as live
from .cache_followup_queue import stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper_wildchat_supervisor import budget as project_budget
from .retrace_review_pressure import calibrate


ROOT = previous.ROOT.with_name('deepseek_retrace_review_80_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
SOURCE = Path(__file__).resolve().parent
REFERENCE = previous.REFERENCE
QUEUE = previous.queue
ENTRY = 'moe_am.retrace_review_80'
UNIT = 'moe-retrace-review-80-20261212-v2'
CORE = ('demand', 'anchor_prob', 'protected', 'probability', 'history', 'prob_only', 'anchor')
PRESSURE = ('static5', 'observe', 'adaptive')
OPTIMIZATIONS = ('tail7', 'wake', 'packed', 'double_pack', 'batch_demand', 'batch')
PROBES = ('demand', 'probability', 'adaptive', 'tail7')
SOURCES = ('retrace_review_80.py', 'retrace_review_native.py', 'retrace_review_runtime.py',
           'retrace_review_pressure.py', 'retrace_review_dali.py', 'retrace_review_report.py')
launch = rebind(previous.launch, UNIT=UNIT, ENTRY=ENTRY)


def budget(extra=0):
    data = project_budget(extra, root=ROOT, execution=EXECUTION)
    if data['new_bytes'] + extra > 128 << 20:
        raise RuntimeError('The 80-question review exceeds the 128 MiB campaign allowance')
    return data


def progress(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **fields))


def cohort(policy):
    if policy == 'calibration':
        rows, meta = previous.official_cohort()
        groups = defaultdict(list)
        for row in rows:
            groups[row['category']].append(row)
        rng = random.Random(17)
        ids = {r['id'] for group in groups.values() for r in rng.sample(group, 2)}
        selected = [r for r in rows if r['id'] in ids]
        assert len(selected) == 16
        source = Path(meta['path'])
    else:
        selected, _ = previous.stream()
        source = previous.VALIDATION
        if policy == 'diagnostic':
            per_category = {}
            for row in selected:
                per_category.setdefault(row['category'], row)
            selected = list(per_category.values())
            assert len(selected) == 8
    return selected, dict(path=str(source), rows_sha256=sha_file(source),
                          order_sha256=QUEUE.order_sha256([r['id'] for r in selected]))


def schedule():
    first = CORE + PRESSURE
    runs = []
    for round_no in range(3):
        rotate = round_no * 3
        for method in first[rotate:] + first[:rotate]:
            runs.append((f'r{round_no}-{method}', method, 'timing', round_no))
    runs.extend((f'opt-{m}', m, 'timing', 0) for m in OPTIMIZATIONS)
    runs.append(('dali-service', 'dali', 'timing', 0))
    runs.extend((f'diag-{m}', m, 'diagnostic', 0) for m in PROBES)
    return runs


def build():
    from .retrace_review_native import freeze_build

    freeze_build(REFERENCE, EXECUTION / 'native' / uuid4().hex, ROOT / 'native.json')


def config(arm, policy, source_digests, thresholds):
    rows, meta = cohort(policy)
    original = (previous.ROOT.parent / 'deepseek_qwen36_wildchat1600_v2/deepseek/dali/config.json'
                if arm == 'dali' else REFERENCE)
    cfg = read_json(original)
    proof = read_json(original.with_name('measurement.json'))
    if proof['binding'] != digest(cfg) or not proof['passed']:
        raise ValueError('The sealed configuration and receipt differ')
    cfg.update(method=arm, requests=len(rows), request_ids=[r['id'] for r in rows],
               input_path=meta['path'], input_sha256=meta['rows_sha256'],
               order_sha256=meta['order_sha256'], queue_sources={**cfg['queue_sources'], **source_digests},
               reference_files={**cfg['reference_files'], str(original): sha_file(original)})
    if arm == 'dali':
        return cfg
    build = read_json(ROOT / 'native.json')['builds']['trace' if policy == 'diagnostic' else 'formal']
    cfg['cache_extension'] = build['path']
    cfg['reference_files'].update({build['path']: build['sha256'], build['manifest']: build['manifest_sha256']})
    predict = arm not in ('demand', 'batch_demand')
    history = predict and arm not in ('anchor', 'anchor_prob')
    protect = predict and arm not in ('anchor', 'history', 'prob_only')
    probabilities = predict and arm not in ('anchor', 'history', 'protected')
    coarse, fine = (384, 64) if history else (0, 0)
    cfg.update(predict_enabled=predict, history_enabled=history, coarse_records=coarse, fine_records=fine,
               forecast_protection=protect, probability_eviction=probabilities,
               predictor=dict(cfg['predictor'], coarse=coarse, fine=fine),
               pressure_mode={'observe': 'observe', 'adaptive': 'adaptive'}.get(arm, 'off'),
               pressure_thresholds=thresholds if arm in ('observe', 'adaptive') else None,
               history_pack_slots={'packed': 1, 'double_pack': 2}.get(arm, 0),
               wake_on_gate=arm == 'wake', timing_nodes=7 if arm == 'tail7' else 13 if arm.startswith('batch') else 5)
    if policy == 'calibration':
        cfg['pressure_mode'] = 'calibrate'
    if arm == 'static5':
        cfg.update(caps=[5] * 26, rank6_layers=[])
    if not predict:
        cfg['rank6_layers'] = []
    return cfg


def case_folder(case):
    return ROOT / 'system' / case


class Requests(live.Requests):
    def progress(self, phase):
        progress(phase, case=self.job['stage'], method=self.method, completed=self.index, total=len(self.rows))

    def save(self, item, stats):
        from .retrace_review_report import receipt

        self.guard()
        row = self.rows[self.index]
        saved = receipt(self, row, item, stats)
        path = self.folder / 'requests' / f'{self.index:04d}.json'
        if path.exists() or shutil.disk_usage(ROOT).free < (20 << 30) + (4 << 20):
            raise RuntimeError(f'Cannot safely commit request {path}')
        atomic_json(path, saved)
        self.index += 1
        if self.index == 1 or self.index % 10 == 0 or self.index == len(self.rows):
            self.progress('measuring')
            print(f'{self.job["stage"]} {self.index}/{len(self.rows)}', flush=True)

    def smoke(self, _run, engine, measure):
        from .finemoe_prefill_overlap import audit_prefill
        from .retrace_review_report import verify_generation

        fingerprints = []
        for row in self.rows[:2]:
            self.guard()
            item = audit_prefill(measure)(engine, row, 9)
            stats = engine.summarize(item['decode_steps'])
            if item['decode_steps'] != 8:
                raise ValueError('Expected eight real decode steps per smoke input')
            fingerprints.append(dict(id=item['id'], generated_ids=item['generated_ids'],
                                     stop_reason=item['stop_reason'], native_sha256=digest(stats['native_ids']),
                                     prefill_gate_sha256=item['prefill_gate_sha256'],
                                     prefill_moe_sha256=item['prefill_moe_sha256']))
        path = self.folder / 'smoke.json'
        if path.exists():
            for a, b in zip(read_json(path), fingerprints, strict=True):
                verify_generation(a, b)
        ref = case_folder('r0-demand') / 'smoke.json'
        if ref.exists() and self.job['policy'] == 'timing':
            for a, b in zip(read_json(ref), fingerprints, strict=True):
                verify_generation(a, b)
                if a != b:
                    raise ValueError('The arm changed prefill Gate or BF16 MoE output')
        atomic_json(self.attempt / 'smoke.json', fingerprints)
        if not path.exists():
            atomic_json(path, fingerprints)
        engine.cache.clear()
        if engine.enabled:
            model = engine.predictor.model
            engine.predictor.model = type(model)(self.cfg['rank6_score'], {})

    def replay_prefix(self, engine, measure):
        from .retrace_review_report import verify_generation

        if not self.index:
            return
        self.progress('restoring_warm_prefix')
        for index, row in enumerate(self.rows[:self.index]):
            self.guard()
            observed = measure(engine, row, self.cfg['max_new_tokens'])
            stats = engine.summarize(observed['decode_steps'])
            observed['native_sha256'] = digest(stats['native_ids'])
            verify_generation(read_json(self.folder / 'requests' / f'{index:04d}.json'), observed)
        atomic_json(self.attempt / 'prefix.json', dict(completed=self.index, at=now()))


def environment(run):
    env = live.environment(run)
    if run.method == 'dali':
        env['FLASHINFER_WORKSPACE_BASE'] = str(run.attempt / 'flashinfer-cache')
    return env


def deepseek(run, lifetime):
    if run.method == 'dali':
        from .retrace_review_dali import engine

        engine(run)
    else:
        from .retrace_review_runtime import build_engine

        build_engine(run, lifetime, budget)


worker = rebind(live.worker, Requests=Requests, environment=environment)
engine = rebind(live.engine, Requests=Requests, deep_engine=deepseek)


@contextmanager
def workspace(job):
    key = job['stage']
    rows, meta = cohort(job['policy'])
    with patch.multiple(QUEUE, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, COUNT=len(rows),
                        directory=lambda _family, _method: case_folder(key),
                        cohort=lambda: (rows, meta), budget=budget):
        yield


def run_stage(case, arm, policy, round_no, cfg):
    from .six_method_ttft_80 import mounts

    folder = case_folder(case)
    previous.freeze(folder / 'config.json', cfg)
    job = dict(stage=case, arm=arm, policy=policy, family='deepseek', method=arm,
               round=round_no, binding=digest(cfg))
    recover = rebind(previous.recover_completed, TIMING_REQUESTS=cfg['requests'])
    # stage is derived with a literal worker module. Use the same guarded
    # recovery path with this entry point, without modifying the frozen module.
    operations = _derive(stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
        ("if done['passed'] is not True or not usable(path,gpu):",
         "if not usable(path,gpu) or (done['passed'] is not True and not recover_completed(path,job,proof)):"),
        ("        if owner.exists():\n            if read_json(owner)!=accepted:",
         "        if done['passed'] is not True:\n"
         "            accepted['original_guard_revocation_sha256'] = sha_file(path/'complete.json')\n"
         "        if owner.exists():\n            if read_json(owner)!=accepted:"),
        ("            if proof.exists():\n"
         "                raise RuntimeError(f'{label}: scientific result saved but platform revoked before clean exit; inspect {path}')",
         "            if proof.exists():\n                return accept(path)"),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=progress, recover_completed=recover)
    progress('waiting_for_gpu', case=case, method=arm, total=cfg['requests'])
    with mounts('dali') if arm == 'dali' else nullcontext():
        operations(case, folder / 'measurement.json', None, gpu=True, job=job)


def fit():
    from .retrace_review_report import accepted

    records, _ = accepted('calibration', 'calibration')
    errors = [guess - actual for r in records
              for guess, actual in zip(r['pressure']['misses'], r['pressure']['actual'], strict=True)]
    thresholds = calibrate([r['pressure']['misses'] for r in records])
    thresholds.update(calibration_tokens=len(errors), exact_tokens=sum(e == 0 for e in errors),
                      mean_absolute_error=sum(abs(e) for e in errors) / len(errors),
                      max_absolute_error=max(map(abs, errors)))
    path = ROOT / 'thresholds.json'
    previous.freeze(path, thresholds)
    return thresholds


def freeze():
    sources = {name: sha_file(SOURCE / name) for name in SOURCES}
    settings = dict(sources=sources, schedule=schedule(),
                    input_orders={p: cohort(p)[1] for p in ('timing', 'calibration', 'diagnostic')},
                    reference_sha256=sha_file(REFERENCE), seed=17)
    # Tuples are JSON lists in the immutable receipt.
    settings['schedule'] = [list(x) for x in settings['schedule']]
    previous.freeze(ROOT / 'config.json', settings)
    snapshot = EXECUTION / 'source'
    snapshot.mkdir(exist_ok=True)
    for name in SOURCES:
        if not (snapshot / name).exists():
            shutil.copyfile(SOURCE / name, snapshot / name)
    QUEUE.checked_outputs(snapshot, sources)
    return sources


def run():
    from .retrace_review_report import report

    QUEUE.require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / 'complete.json').exists():
            QUEUE.checked_outputs(ROOT, read_json(ROOT / 'complete.json')['files'])
            return
        try:
            budget(48 << 20)
            sources = freeze()
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
            progress('building')
            compile_stage = rebind(previous.stage, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget,
                                   publish=progress)
            compile_stage('native', ROOT / 'native.json', ['python3', '-B', '-m', ENTRY, 'build'])
            case = 'calibration'
            run_stage(case, 'demand', case, 0, config('demand', case, sources, None))
            thresholds = fit()
            for label, arm, policy, round_no in schedule():
                run_stage(label, arm, policy, round_no, config(arm, policy, sources, thresholds))
                report()
            files = report()
            atomic_json(ROOT / 'complete.json', dict(passed=True, files=files, at=now()))
            progress('complete', cases=len(schedule()))
        except Exception as error:
            progress('interrupted', error=repr(error))
            raise


def status():
    phase = read_json(ROOT / 'status.json') if (ROOT / 'status.json').exists() else None
    files = list((ROOT / 'system').glob('*/measurement.json'))
    print(dict(state=phase, accepted=sum(1 for p in (ROOT / 'owners').glob('*.json') if p.stem != 'native'),
               scheduled=len(schedule()) + 1, completed_receipts=len(files)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'build', 'status', 'worker', 'engine', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    elif args.action == 'build':
        build()
    elif args.action == 'report':
        from .retrace_review_report import report

        report()
    elif args.action == 'status':
        status()
    else:
        job = read_json(args.job)
        with workspace(job):
            (worker if args.action == 'worker' else engine)(args.job)


if __name__ == '__main__':
    main()

