"""Run one new ReTrace job on the exact WildChat D1 cohort. No baseline writes."""
import argparse
import json
import subprocess
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from . import wc_run as w, wc_report, wc_d1_finish
from .common import atomic_json, digest, read_json, sha_file
from .deepseek_grouped_13g import rebind

SCHEMA = 'wc_retrace_d1_v1'
ROOT = w.ROOT.with_name(SCHEMA)
EXECUTION = w.EXECUTION.with_name(SCHEMA)
ENTRY = 'moe_am.wc_retrace_d1'
UNIT = 'moe-wildchat-retrace-d1'
PLAN = {'deepseek': 'wc_retrace_deep', 'qwen': 'wc_retrace_qwen'}
HISTORY = w.ROOT.parent/'deepseek_qwen36_retrace_unified1600_v1/history/plan.json'
HISTORY_DIGEST = '0a28be2519b4d70041dbdab2462ba9dce1858f7caede8fcebaac3cbbfeacf176'


def location(family, task, tier):
    if family not in PLAN or tier != 'd1' or task != 'retrace':
        raise ValueError('Only D1 ReTrace runs on the two frozen models are supported')
    return ROOT/tier/family/task, 'wc-retrace-d1-'+family


def adapter(family):
    return import_module('.'+PLAN[family], __package__)


def configuration(family, task, tier):
    from . import retrace_wildchat_bank as bank
    location(family, task, tier)
    # The WildChat history must be independent even of the full, nested D3 set.
    rows, plan = bank.inputs(w.datasets()['d3'])
    if plan != read_json(HISTORY) or digest(plan) != HISTORY_DIGEST:
        raise ValueError('ReTrace representative selection changed')
    if family == 'deepseek':
        policy = w.ROOT.parent/'deepseek_retrace_prefill_wildchat1600_v1/full/B/config.json'
        pin = '9517133a9b4ed46246f0a7ab87eda7acf885235bac1bf1ccb96a8b1493a729a6'
    else:
        policy = w.ROOT.parent/'deepseek_qwen36_retrace_unified1600_v1/qwen/ours/config.json'
        pin = '86e5c7b699dba8430faa46b33f70616e86ec261d5a5698c83aca50552a0c8be4'
    if sha_file(policy) != pin:
        raise ValueError('Frozen ReTrace policy was changed')
    original = read_json(policy)
    if original['shared_history_plan_sha256'] != digest(plan):
        raise ValueError('Different offline history')
    if family == 'deepseek':
        widths = [len(g['targets']) for g in original['groups']]
        if (original['expert_slots'] != 428 or original['prefill_arm'] != 'B'
                or original['rolling_demand'] != 3 or widths != [3,3,3,3,3,3,4,4]):
            raise ValueError('Expected unchanged ReTrace eight-group B settings')
    else:
        widths = [len(g) for g in original['groups']]
        if original['expert_slots'] != 2400 or widths != [1]+[3]*13:
            raise ValueError('Expected original Qwen unified settings')
    module = adapter(family)
    cfg = rebind(w.configuration, SCHEMA=SCHEMA, location=location,
                 base=SimpleNamespace(INDEX=w.base.INDEX, METHODS={task: None}),
                 implementation=lambda f, t: module.settings(), options=lambda f,t: {})(family, task, tier)
    cfg['history'] = dict(cohort='WildChat', prompts=len(rows), plan_sha256=digest(plan),
                          selection_sha256=plan['selection_sha256'], disjoint=plan['tested_independence'])
    cfg['original_policy_sha256'] = sha_file(policy)
    cfg['layers_per_lookup'] = widths
    # The other model adapter is unrelated to this run.
    for other in set(PLAN.values())-{PLAN[family]}:
        cfg['sources'].pop(other, None)
    files = [Path(__file__), Path(module.__file__)]
    files.extend(w.PACKAGE.glob('retrace_*.py'))
    cfg['sources'].update({p.stem: sha_file(p) for p in files})
    cfg['mounts'] = [[str(a), str(b)] for a,b in module.mounts()]
    if hasattr(module, 'environment'):
        cfg['environment'] = module.environment(family)
    for source,expected in original['queue_sources'].items():
        if sha_file(w.PACKAGE/source) != expected:
            raise ValueError('Source differs from original B: '+source)
        cfg['sources'][source.removesuffix('.py')] = expected
    # Use the same protocol and image as the actual five-method campaign.
    ref = read_json(w.ROOT/'d1'/family/'promoe/config.json')
    for key in ('model_index_sha256','model','dataset_manifest','input_stream','row_order','image',
                'batch_size','max_new_tokens','top_k','requests','budget_bytes','timing','generation'):
        if cfg[key] != ref[key]:
            raise ValueError('Changed protocol field: '+key)
    return json.loads(json.dumps(cfg, allow_nan=False))


def mounts(family, method):
    location(family, method, 'd1')
    return adapter(family).mounts()


def docker_options(family, method, original):
    return rebind(w.base.docker_options, module=lambda _: adapter(family), extra_mounts=mounts)(
        family,method,original)


def process(cfg, job, output, guard):
    module = adapter(cfg['family'])
    return rebind(w.process, module=lambda _: module, status=status)(cfg, job, output, guard)


# Reuse the production-priority observer, resource limits, controller lock, token
# validation and proof verification without modifying either baseline namespace.
paths = dict(ROOT=ROOT, EXECUTION=EXECUTION)
binding = dict(location=location, configuration=configuration, SCHEMA=SCHEMA, **paths)
status = rebind(w.status, ROOT=ROOT)
budget = rebind(w.budget, **paths)
accepted = rebind(w.accepted, **binding)
worker = rebind(w.worker, **binding, process=process, status=status)
stage_for = rebind(w.base.stage_for, ENTRY=ENTRY, **paths, budget=budget, progress=status)
preflight = rebind(w.preflight, configuration=configuration, mounts=mounts)
execute = rebind(w.execute, **binding, preflight=preflight, budget=budget, stage_for=stage_for,
                 status=status, docker_options=docker_options, accepted=accepted)
guarded_run = rebind(w.run, **paths, execute=execute, location=location, status=status)
read_requests = rebind(wc_report._requests, wc_run=SimpleNamespace(
    location=location, OLD=w.OLD, tokens=w.tokens))


def verify(family, cleanup=False):
    result = accepted(family,'retrace','d1')
    output, cfg, proof = result
    rows = read_requests(family,'retrace',w.datasets()['d1'],result,'d1')
    memory = wc_report._memory(result)
    if len(rows) != 80 or len({x['id'] for x in rows}) != 80:
        raise ValueError('Unexpected D1 run size')
    if cleanup:
        view = SimpleNamespace(ENTRY=ENTRY, **paths, accepted=accepted)
        check = rebind(wc_d1_finish.validated_container, wc_run=view)
        remove = rebind(wc_d1_finish.remove_exited, validated_container=check)
        collect = rebind(wc_d1_finish.collect, wc_run=view, remove_exited=remove)
        destination = ROOT/'receipts'/(family+'.json')
        if not destination.exists():
            atomic_json(destination, collect(family,'retrace',True))
        receipt = read_json(destination)
        if not receipt['gpu_release'] or receipt['proof'] != proof or receipt['config'] != cfg:
            raise ValueError('Run receipt differs from the validated data')
    return dict(wc_report._summary(rows,'d1'), **memory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check','launch','run','worker','verify','status'])
    p.add_argument('--family', choices=PLAN)
    p.add_argument('--job', type=Path)
    args = p.parse_args()
    if args.action == 'worker':
        return worker(args.job)
    if args.action == 'status':
        state = ROOT/'live.json'
        print(state.read_text() if state.is_file() else 'No ReTrace D1 attempts yet')
        return
    if not args.family:
        p.error('Specify --family')
    key = args.family, 'retrace', 'd1'
    if args.action == 'verify':
        print(json.dumps(verify(args.family)))
        return
    if args.action == 'run':
        guarded_run(*key)
        print(json.dumps(verify(args.family,cleanup=True)))
        return
    cfg = preflight(*key)
    print(location(*key)[1], digest(cfg), budget(32<<20))
    if args.action == 'launch':
        cmd = rebind(w.OLD.deep.launch, UNIT=UNIT, ENTRY=ENTRY)()
        cmd.insert(1,'--collect')
        subprocess.run(cmd+['--family',args.family],check=True)


if __name__=='__main__':
    main()
