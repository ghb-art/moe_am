"""Optional two-fresh-worker confirmation of Event/cold versus fair LRU.

This entry reuses the sealed cold runtime unchanged. A second GPU worker is
allowed only after batch1 passes all three predeclared relative-gain bounds
for at least one candidate. Completing workers never updates the user goal.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from . import prefetch_cold_insert_bench as prior

BASE = prior.BASE
ROOT = Path('/opt/moe/data/results/deepseek_prefetch_cold_confirm_v1')
EX = Path('/opt/moe/data/execution/deepseek_prefetch_cold_confirm_v1')
PRIOR = prior.ROOT
CPU, CPU_EX = prior.CPU, prior.CPU_EX
EVENT_CPU, EVENT_CPU_EX, EVENT_BUILD = prior.EVENT_CPU, prior.EVENT_CPU_EX, prior.EVENT_BUILD
STABLE_EX, MODEL = prior.STABLE_EX, prior.MODEL
PILOT = ROOT.parent/'deepseek_prefetch_stable_v1/inputs/confirmation10.json'
MANIFEST_SHA256 = '13a3ef5ac39f91104b8e648f97bd65b69b0f235cf982af31eef9b9158b0e52d9'
SOURCE_MANIFEST_SHA256 = 'c79856123b6eca728026c4dcfb0903c215d14a37f5e0e62b03ec746e0e8fb81f'
REQUEST_IDS = tuple('gsm8k:test:' + str(i) for i in (464, 410, 341, 504, 992, 635, 672, 737, 567, 203))
CAP = 128 << 20
PHASES = ('audit', 'confirm1', 'report1', 'confirm2', 'report2', 'report')
FILES = ('moe_am/prefetch_cold_confirm.py', 'moe_am/prefetch_cold_confirm_report.py',
         'tests/test_prefetch_cold_confirm.py')
require = prior.require
prediction_reference, save = prior.prediction_reference, prior.save


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Expected nonnegative artifact reservation')
    used = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    require(used + additional <= CAP and total + additional <= 36 << 30 and free-additional >= 20 << 30,
            'Cold confirmation128MiB/global36GiB/free20GiB protection reached')
    return dict(new_bytes=used, global_bytes=total, free_bytes=free)


def plan_for():
    # Same exact native/predictor/copy-budget configuration as the sealed pilot.
    return prior.plan_for()


def config():
    from .speculating_experts import usable
    previous = read_json(PRIOR/'config.json')
    retained = prior._merge(previous['retained'], previous['sources'])
    for phase in ('audit', 'pilot', 'report'):
        proof = read_json(PRIOR/'receipts'/(phase+'.json'))
        output = PRIOR/'phases'/(phase+'.json')
        attempt = Path(proof['attempt'])
        require(proof['passed'] and proof['identity'] == previous['identity']
                and proof['output_sha256'] == sha_file(output)
                and proof['terminal_sha256'] == sha_file(attempt/'terminal.json')
                and proof['release_sha256'] == sha_file(attempt/'release.json')
                and usable(attempt, phase == 'pilot'), 'Sealed cold pilot exit/source evidence changed')
    fresh = read_json(PILOT)
    require(sha_file(PILOT) == MANIFEST_SHA256 and tuple(fresh['request_ids']) == REQUEST_IDS
            and fresh['request_ids'] == [r['id'] for r in fresh['requests']]
            and len({r['document_group'] for r in fresh['requests']}) == 10
            and str(fresh['source_manifest_path']) != str(PILOT)
            and fresh['source_manifest_sha256'] == SOURCE_MANIFEST_SHA256
            and sha_file(fresh['source_manifest_path']) == SOURCE_MANIFEST_SHA256,
            'All ten original requests and original50 source-manifest binding are required')
    original5 = read_json(previous['pilot_manifest'])
    require(len(original5['requests']) == 5
            and {r['document_group'] for r in original5['requests']}.isdisjoint(
                r['document_group'] for r in fresh['requests']), 'Exploratory five and confirmation groups overlap')
    value = {k: v for k, v in previous.items() if k not in ('identity', 'sources', 'retained')}
    value.update(sources={str(BASE/name): sha_file(BASE/name) for name in FILES}, retained=retained,
        prior_config_sha256=sha_file(PRIOR/'config.json'), prior_report_receipt_sha256=sha_file(PRIOR/'receipts/report.json'),
        pilot_manifest=str(PILOT), pilot_manifest_sha256=MANIFEST_SHA256,
        request_ids=list(REQUEST_IDS), source_manifest_path=fresh['source_manifest_path'],
        source_manifest_sha256=SOURCE_MANIFEST_SHA256,
        plan='Each fresh worker:6real8Dsmokes+3warm8D+10requestsx3armsx3rounds=99raw/97200forecastrefs/66Event scopes/33cold metadata',
        phases=list(PHASES), new_limit=CAP, global_limit=36 << 30, disk_reserve=20 << 30,
        confirmation_rule='For Event and Cold separately: request-equal mean of three rounds;2000 whole-request seed17 bootstrap; lower95>=0.02 for request_ms,decode_ms_per_token,service_wall_ms in EACH of two fresh workers.',
        second_worker_rule='Run batch2 only if at least one candidate passes all three batch1 bounds; repeat all ten requests and all three arms unchanged.',
        preference_rule='If both confirm twice, prefer Event unless Cold-Event difference upper95<0 for all three boundaries in both workers.',
        scope='Ten fixed original50 requests, not unseen/new independent data. No ID removal, tuning, reused timings or autonomous goal completion.')
    value['identity'] = digest(value)
    path = ROOT/'config.json'
    if path.exists():
        require(read_json(path) == value, 'Frozen cold confirmation configuration changed')
    else:
        budget(256 << 10)
        atomic_json(path, value)
        for name in FILES:
            target = EX/'source'/value['identity']/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/name, target)
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = CAP
            yield guard
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = before


def decision():
    cfg = config()
    path = ROOT/'phases/report1.json'
    proof = read_json(ROOT/'receipts/report1.json')
    stage = read_json(path)
    attempt = Path(proof['attempt'])
    from .speculating_experts import usable
    require(proof['passed'] and stage['passed'] and proof['gpu'] is False
            and proof['identity'] == stage['identity'] == cfg['identity']
            and proof['output_sha256'] == sha_file(path)
            and proof['terminal_sha256'] == sha_file(attempt/'terminal.json')
            and proof['release_sha256'] == sha_file(attempt/'release.json')
            and usable(attempt, False), 'Verified batch1 CPU report is required before batch2')
    from .prefetch_cold_confirm_report import candidate_gate
    eligible = candidate_gate(stage['result']['paired'], phase='confirm1')
    require(eligible == stage['result']['eligible_methods'], 'Saved confirmation gate differs from actual paired bounds')
    result = dict(identity=cfg['identity'], report1_sha256=sha_file(path), eligible_methods=eligible,
        second_worker_enabled=bool(eligible),
        reason='At least one candidate passed every predeclared bound' if eligible else
            'No candidate passed all three batch1 lower95>=2% bounds; second worker not measured',
        all_ten_request_ids=list(REQUEST_IDS), no_request_exclusion=True)
    dest = ROOT/'confirmation_decision.json'
    if dest.exists():
        require(read_json(dest) == result, 'Frozen batch1 continuation decision changed')
    else:
        atomic_json(dest, result)
    return result


def worker(phase, lease):
    import torch
    torch.set_num_threads(1)
    check_lease(lease)
    cfg = config()
    if phase == 'audit':
        suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_prefetch_cold_confirm')
        tests = unittest.TextTestRunner(verbosity=2).run(suite)
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(), 'Confirmation host contracts failed')
        result = dict(passed=True, tests=tests.testsRun, cuda_initialized=False)
    elif phase in ('report1', 'report2'):
        from .prefetch_cold_confirm_report import report_batch
        result = report_batch('confirm'+phase[-1])
    elif phase == 'report':
        from .prefetch_cold_confirm_report import report
        result = report()
    else:
        from .prefetch_cold_insert_runtime import run
        result = run(phase, lease, experiment=__import__('moe_am.prefetch_cold_confirm', fromlist=['run']),
                     plan=plan_for(), manifest=PILOT)
    require(result['passed'] and config() == cfg, 'Confirmation source/configuration changed')
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], result=result, at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES, 'Unknown confirmation phase')
    cfg = config()
    if phase in ('confirm2', 'report2'):
        require(decision()['second_worker_enabled'], 'Batch1 failed its predeclared bounds; batch2 must remain unmeasured')
    gpu = phase in ('confirm1', 'confirm2')
    out, seal = ROOT/'phases'/(phase+'.json'), ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof = read_json(seal)
        require(proof['passed'] and proof['identity'] == cfg['identity'] and proof['output_sha256'] == sha_file(out), 'Sealed confirmation phase changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
            if not gpu:
                argv += ['CUDA_VISIBLE_DEVICES=']
            argv += ['python3', '-m', 'moe_am.prefetch_cold_confirm', phase, '--worker', '--lease-path', str(monitor.path)]
            while True:
                before = set((EX/'guard/attempts').glob('cold-confirm-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard, EX/(phase+'_exit.json'), lambda: check_lease(monitor.path) or True):
                            attempt = guard.run_gpu_container(monitor, argv, label='cold-confirm-'+phase)
                    else:
                        attempt = run_cpu_container(monitor, argv, label='cold-confirm-'+phase)
                    break
                except (BusinessBusy, RuntimeError) as error:
                    made = set((EX/'guard/attempts').glob('cold-confirm-'+phase+'_*')) - before
                    accepted = [p for p in made if out.exists() and usable(p, gpu)]
                    if len(accepted) == 1:
                        attempt = accepted[0]
                        break
                    if isinstance(error, BusinessBusy):
                        monitor.rearm()
                        continue
                    raise
    require(usable(attempt, gpu), 'Actual confirmation worker exit/release unverified')
    atomic_json(seal, dict(passed=True, identity=cfg['identity'], attempt=str(attempt), gpu=gpu,
        output_sha256=sha_file(out), terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json')))


def run_campaign():
    for phase in ('audit', 'confirm1', 'report1'):
        launch(phase)
    continuation = decision()
    if continuation['second_worker_enabled']:
        for phase in ('confirm2', 'report2'):
            launch(phase)
    launch('report')
    atomic_json(ROOT/'campaign_complete.json', dict(passed=True, identity=config()['identity'],
        requested_campaign_complete=True, objective_complete=False,
        second_worker_measured=continuation['second_worker_enabled'], at=now()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=(*PHASES, 'run', 'status'))
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    if args.worker:
        return worker(args.command, args.lease_path)
    if args.command == 'status':
        print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(stage='prepared_not_started')))
    elif args.command == 'run':
        run_campaign()
    else:
        launch(args.command)


if __name__ == '__main__':
    main()
