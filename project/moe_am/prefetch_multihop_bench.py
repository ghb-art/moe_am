"""Guarded multi-hop pilot followed by one frozen held-out system comparison."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import gzip
import json
import shutil
import unittest

from .common import (BusinessBusy, atomic_json, check_lease, digest, now,
                     read_json, sha_file)

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_prefetch_multihop_v1')
EX = Path('/opt/moe/data/execution/deepseek_prefetch_multihop_v1')
QUALITY = ROOT.parent/'deepseek_prefetch_multihop_quality_v1'
QUALITY_EX = EX.parent/'deepseek_prefetch_multihop_quality_v1'
NATIVE_ROOT = ROOT.parent/'deepseek_prefetch_native_h2d_v1'
PARENT = ROOT.parent/'deepseek_speculating_experts_v1'
MODEL = BASE/'models/DeepSeek-V2-Lite-604d5664'
CONFIRMATION = EX.parent/'deepseek_prefetch_native_h2d_v1/future_confirmation_requests.json'
CONFIRMATION_SHA256 = '12382dfae96edaffa3ee6e93e071ceea617adc95c543f5d7bcae369bb9a4aace'
QUALITY_IDENTITY = '7c3a7b3e02c08c9edb37e2085be63d9592c78e1dafe3548ea0eeca7d5efd3209'
NATIVE_IDENTITY = 'c98e2608eb626d3031b15a9ceda4504ec68a8a893f7469eb6b57ba8c2368e45f'
ARMS = ('demand',)+tuple(f'd{d}k{k}' for d in (1,2,3,4) for k in (3,4,6))
ARM_META = dict(demand=dict(lead=0,k=0), **{
    f'd{d}k{k}':dict(lead=d,k=k) for d in (1,2,3,4) for k in (3,4,6)})
PHASES = ('audit','smoke','pilot','select','timing','report')
FILES = ('moe_am/prefetch_multihop_bench.py','moe_am/prefetch_multihop_gpu.py',
         'moe_am/prefetch_multihop_live.py','moe_am/prefetch_multihop_report.py',
         'tests/test_prefetch_multihop_bench.py','tests/test_prefetch_multihop_live.py',
         'tests/test_prefetch_multihop_report.py','tests/test_prefetch_multihop_gpu.py')
TESTS = ('tests.test_prefetch_multihop_bench','tests.test_prefetch_multihop_live',
         'tests.test_prefetch_multihop_report','tests.test_prefetch_multihop_gpu')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if type(additional) is not int or additional < 0:
        raise ValueError('Expected a nonnegative artifact reservation')
    system = tree_bytes(ROOT)+tree_bytes(EX)
    quality = tree_bytes(QUALITY)+tree_bytes(QUALITY_EX)
    total = tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    if system+quality+additional > 128<<20 or total+additional > 36<<30 or free-additional < 20<<30:
        raise RuntimeError('Joint CPU-quality/system128MiB, total36GiB or free20GiB protection reached')
    return dict(new_bytes=system+quality,system_bytes=system,quality_bytes=quality,
                global_bytes=total,free_bytes=free)


def _frozen_parent(root, identity):
    cfg = read_json(root/'config.json')
    payload = dict(cfg)
    actual = payload.pop('identity')
    if actual != identity or digest(payload) != identity:
        raise ValueError('Frozen parent configuration identity changed')
    final = read_json(root/'final_complete.json')
    complete = read_json(root/'complete.json')
    if not final['passed'] or final['identity'] != identity or not complete['passed'] or complete['identity'] != identity:
        raise ValueError('Completed parent science is required')
    return cfg


def parent_sources():
    quality = _frozen_parent(QUALITY,QUALITY_IDENTITY)
    native = _frozen_parent(NATIVE_ROOT,NATIVE_IDENTITY)
    if len(quality['sources']) != 5 or len(native['sources']) != 12:
        raise ValueError('Wrong CPU-quality/native source inventory')
    retained = {}
    for source in (native['sources'],native['retained'],quality['sources'],quality['retained']):
        for path, expected in source.items():
            if (path in retained and retained[path] != expected) or sha_file(path) != expected:
                raise ValueError('Frozen retained source changed: '+path)
            retained[path] = expected
    evidence = dict(quality_complete_sha256=sha_file(QUALITY/'final_complete.json'),
        quality_config_sha256=sha_file(QUALITY/'config.json'),
        quality_summary_sha256=sha_file(QUALITY/'quality/summary.json'),
        previous_complete_sha256=sha_file(NATIVE_ROOT/'final_complete.json'))
    return retained,evidence


def data_evidence():
    if sha_file(CONFIRMATION) != CONFIRMATION_SHA256:
        raise ValueError('Predetermined confirmation request manifest changed')
    fresh = read_json(CONFIRMATION)
    pilot = read_json(PARENT/'inputs.json')
    source_path = Path(fresh['source_manifest_path'])
    if sha_file(source_path) != fresh['source_manifest_sha256']:
        raise ValueError('Original fifty-request source manifest changed')
    by_id = {row['id']:row for row in read_json(source_path)['traces']}
    pilot_ids = [row['id'] for row in pilot['requests']]
    ids = [row['id'] for row in fresh['requests']]
    if (len(by_id) != 50 or len(pilot_ids) != len(set(pilot_ids)) or len(pilot_ids) != 5
            or len(ids) != len(set(ids)) or len(ids) != 5 or ids != fresh['request_ids']
            or set(pilot_ids)&set(ids) or not set(pilot_ids+ids) <= set(by_id)):
        raise ValueError('Pilot/confirmation identities are incomplete or overlap')
    pilot_groups = {by_id[rid]['document_group'] for rid in pilot_ids}
    for row in fresh['requests']:
        original = by_id[row['id']]
        if row['document_group'] in pilot_groups or any(row[k] != original[k] for k in
                ('document_group','trace_path','trace_sha256','metadata_path','metadata_sha256')):
            raise ValueError('Confirmation group or original trace identity differs')
    return dict(inputs_sha256=sha_file(PARENT/'inputs.json'),
        confirmation_path=str(CONFIRMATION),confirmation_sha256=CONFIRMATION_SHA256,
        source_manifest_path=str(source_path),source_manifest_sha256=fresh['source_manifest_sha256'],
        pilot_request_ids=pilot_ids,confirmation_request_ids=ids)


def config():
    retained,parents = parent_sources()
    value = dict(sources={str(BASE/name):sha_file(BASE/name) for name in FILES},
        retained=retained,**parents,**data_evidence(),
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,
        arms=ARMS,arm_meta=ARM_META,
        resident=dict(layer=1,experts=64,slots=310,payload_bytes=5363466240),
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        pilot=dict(requests=5,rounds=1,arms=ARMS,trials=65,scope='exploratory_only'),
        smoke=dict(requests=2,arms=ARMS,max_new_tokens=9,trials=26),
        timing=dict(requests=5,rounds=4,arms='demand and frozen selected predictor',trials=40,
                    scope='heldout request identities; same conditional fifty-request history'),
        selection_rule='Request-equal mean request_ms, then decode_ms_per_token, then larger K, shorter lead, method name; exact ties only; no pilot inference',
        prediction='CPU gamma-only joint paired retrieval, maxlead1/2/3/4; targets2..26 once; source=max(0,target-lead); actual shallow distance retained',
        real_routing='Native BF16 Top6 and true generation unchanged',
        shared_prediction_execution='One full50 leave-one/group CPU history; no estimated online keys; source0 shares one prefix; no Gate1/intermediate Gate beyond delivered targets',
        common_execution='All arms best native H2D + idempotent completion, thin O1 cache, native expert compute order, demand-copy-before-shared, 310-slot resident1 layout',
        prefetch='Full ranked6 forecast; copy prefix K3/4/6, nearest-target score order, at most2 inflight, demand priority, ready/inflight deduplication, no lower-rank backfill',
        artifact_limit=128<<20,budget_joint_roots=[QUALITY.name,ROOT.name],
        global_limit=36<<30,disk_reserve=20<<30)
    value = json.loads(json.dumps(value))
    value['identity'] = digest(value)
    path = ROOT/'config.json'
    if path.exists():
        if read_json(path) != value:
            raise ValueError('Frozen multi-hop system experiment changed')
    else:
        budget()
        atomic_json(path,value)
        for name in FILES:
            destination = EX/'source'/value['identity']/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,destination)
    return value


def prediction_reference(arm, rid):
    if arm not in ARMS:
        raise ValueError('Unknown prediction reference arm')
    lead = ARM_META[arm]['lead']
    if not lead:
        return {}
    if lead == 1:
        from .twoahead_resident import prediction_reference as previous
        return previous('one',rid)
    folder = QUALITY/'quality'/f'd{lead}'
    key = rid.replace(':','_')
    marker = folder/'requests'/(key+'.json')
    events = folder/'events'/(key+'.jsonl.gz')
    summary = read_json(QUALITY/'quality/summary.json')
    receipt = read_json(marker)
    if (summary['request_receipts'].get(f'd{lead}:{rid}') != sha_file(marker)
            or not receipt['passed'] or receipt['request_id'] != rid or receipt['max_lead'] != lead
            or receipt['events'] != 1600 or receipt['events_sha256'] != sha_file(events)):
        raise ValueError('Frozen request quality ledger changed')
    result = {}
    with gzip.open(events,'rt') as file:
        for line in file:
            row = json.loads(line)
            index = row['decode_step'],row['target_layer']
            if row['request_id'] != rid or row['max_lead'] != lead or index in result:
                raise ValueError('Invalid or duplicated quality reference event')
            result[index] = row
    if set(result) != {(t,l) for t in range(64) for l in range(2,27)}:
        raise ValueError('Quality reference event grid is incomplete')
    return result


def selection(cfg=None):
    cfg = config() if cfg is None else cfg
    receipt = read_json(ROOT/'receipts/select.json')
    phase_path = ROOT/'phases/select.json'
    phase = read_json(phase_path)
    value = read_json(ROOT/'selection.json')
    if (not receipt['passed'] or receipt['identity'] != cfg['identity']
            or receipt['output_sha256'] != sha_file(phase_path)
            or not phase['passed'] or phase['identity'] != cfg['identity']
            or phase['result']['selection_sha256'] != sha_file(ROOT/'selection.json')
            or not value['passed'] or value['identity'] != cfg['identity']
            or value['selected_arm'] not in ARMS[1:]
            or phase['result']['selected_arm'] != value['selected_arm']
            or value['confirmation_sha256'] != cfg['confirmation_sha256']
            or sha_file(CONFIRMATION) != cfg['confirmation_sha256']):
        raise ValueError('Frozen pilot selection or confirmation identity changed')
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    previous = shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space = ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = 128<<20
            yield guard
    finally:
        shared.ROOT,shared.EXECUTION,shared.space = previous


def save(path,value):
    from .fate_paper_run import save as write
    write(path,value)


def worker(phase,lease):
    import torch
    torch.set_num_threads(1)
    cfg = config()
    check_lease(lease)
    if phase == 'audit':
        from .prefetch_direct_inputs import load
        from .prefetch_native_h2d import load as native_load
        from .oneahead_top3_policy import load as matcher_load
        load();native_load();matcher_load()
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
            raise RuntimeError('New CPU contracts failed')
        value = dict(passed=True,tests=result.testsRun,cuda_initialized=False)
    elif phase in ('select','report'):
        from .prefetch_multihop_report import select,report
        value = select() if phase == 'select' else report()
    elif phase in ('smoke','pilot','timing'):
        from .prefetch_multihop_gpu import run
        if phase == 'timing':
            chosen = selection(cfg)
            value = run(phase,lease,items=read_json(CONFIRMATION)['requests'],
                        arms=('demand',chosen['selected_arm']),rounds=4)
        else:
            value = run(phase,lease)
    else:
        raise ValueError('Unknown worker phase')
    if config() != cfg:
        raise ValueError('Source changed during multi-hop stage')
    atomic_json(ROOT/'phases'/(phase+'.json'),
                dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg = config()
    gpu = phase in ('smoke','pilot','timing')
    out = ROOT/'phases'/(phase+'.json')
    seal = ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof = read_json(seal)
        if proof['identity'] != cfg['identity'] or proof['output_sha256'] != sha_file(out):
            raise ValueError('Stage receipt changed')
        return
    if phase == 'timing':
        selection(cfg)
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv = ['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:
                argv += ['CUDA_VISIBLE_DEVICES=']
            argv += ['python3','-m','moe_am.prefetch_multihop_bench',phase,
                     '--worker','--lease-path',str(monitor.path)]
            while True:
                previous = set((EX/'guard/attempts').glob('multihopsystem-'+phase+'_*'))
                try:
                    if gpu:
                        def allowed():
                            check_lease(monitor.path)
                            return True
                        with exit_control(guard,EX/(phase+'_exit.json'),allowed):
                            attempt = guard.run_gpu_container(monitor,argv,label='multihopsystem-'+phase)
                    else:
                        attempt = run_cpu_container(monitor,argv,label='multihopsystem-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created = set((EX/'guard/attempts').glob('multihopsystem-'+phase+'_*'))-previous
                    accepted = [p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted) == 1:
                        attempt = accepted[0]
                        break
                    if isinstance(error,BusinessBusy):
                        monitor.rearm()
                        continue
                    raise
    if not usable(attempt,gpu):
        raise RuntimeError('Worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),
                         output_sha256=sha_file(out)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    if args.worker:
        return worker(args.command,args.lease_path)
    if args.command == 'status' or (args.command == 'run' and (ROOT/'complete.json').exists()):
        path = ROOT/'complete.json' if (ROOT/'complete.json').exists() else ROOT/'progress.json'
        value = read_json(path) if path.exists() else dict(stage='not_started',
            stages_committed=[p for p in PHASES if (ROOT/'receipts'/(p+'.json')).exists()],
            note='Committed files only; controller/process inspection determines liveness')
        print(json.dumps(value))
        return
    phases = PHASES if args.command == 'run' else PHASES[:PHASES.index(args.command)+1]
    for phase in phases:
        launch(phase)
    if args.command == 'run':
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],
            automatic_resume=False,system_experiment_complete=True,
            scope='Pilot plus one independent held-out system pair; goal decision requires final independent audit',
            resources=budget(),at=now()))


if __name__ == '__main__':
    main()
