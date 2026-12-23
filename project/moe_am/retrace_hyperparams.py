"""One-factor ReTrace hyperparameter trials on the existing development data."""

from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from paper80_v2.resident import _derive

from . import deepseek_token_cache_ablation as sealed
from . import wildchat1600_queue as queue
from .coarse_sources import input_ids_sha
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper_wildchat_supervisor import budget as project_budget


ENTRY = 'moe_am.retrace_hyperparams'
UNIT = 'moe-retrace-hyperparams-20261212-v2'
ROOT = sealed.ROOT.with_name('retrace_hyperparameters_v1')
EXECUTION = sealed.EXECUTION.with_name(ROOT.name)
REFERENCE = sealed.ROOT / 'deepseek/probability/config.json'
VALIDATION = ROOT.parent / 'deepseek_wildchat_coarse_v1/inputs/validation.jsonl'
SOURCE = Path(__file__).resolve().parent
FILES = ('retrace_hyperparams.py', 'retrace_hyperparam_replay.py', 'retrace_hyperparam_system.py')
GPU_CASES = {'score20': ('mixed', 200_000), 'static5': (5, None), 'static6': (6, None),
             'static_mixed': ('mixed', None), 'score10': ('mixed', 100_000),
             'score30': ('mixed', 300_000)}
TIMING_REQUESTS = 80
official_cohort = rebind(queue.cohort)


def budget(additional=0):
    result = project_budget(additional, root=ROOT, execution=EXECUTION)
    if result['new_bytes'] + additional > 128 << 20:
        raise RuntimeError('Hyperparameter artifacts would exceed 128 MiB')
    return result


def progress(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **fields))


def stream():
    from .history_bank_capacity import cohorts

    dev = cohorts()['development']
    official, _ = official_cohort()
    if ({r['document_group'] for r in dev} & {r['document_group'] for r in official}
            or len(dev) != TIMING_REQUESTS):
        raise ValueError('The development stream overlaps the 1,600-request evaluation')
    with VALIDATION.open(encoding='utf-8') as handle:
        inputs = {row['id']: row for row in map(json.loads, handle)}
    rows = [inputs[row['id']] for row in dev]
    if any(row['document_group'] != trace['document_group']
           or input_ids_sha(row['input_ids']) != row['input_ids_sha256']
           or row['input_ids'] != read_json(Path(trace['metadata_path']))['input_ids']
           for row, trace in zip(rows, dev, strict=True)):
        raise ValueError('The development prompt IDs differ from the trajectory metadata')
    return rows, dev


def configuration():
    from . import qwen36_spec, qwen36_single0_group3_accuracy as triplets
    from .retrace_hyperparam_replay import cases

    rows, traces = stream()
    base = read_json(REFERENCE)
    proof = read_json(REFERENCE.with_name('measurement.json'))
    queue.checked_outputs(sealed.ROOT, read_json(sealed.ROOT / 'complete.json')['files'])
    if (not proof['passed'] or proof['binding'] != digest(base) or base['token_local_weights']
            or base['expert_slots'] != 428 or base['gpu_sample_bytes'] != 13_000_000_000):
        raise ValueError('Expected the sealed 428-slot warm DeepSeek reference')
    qwen = ROOT.parent / 'deepseek_qwen36_wildchat1600_v2/qwen/ours/config.json'
    qwen_trace = qwen36_spec.ROOT / 'trace_manifest.json'
    folded = triplets.ROOT / 'config.json'
    replay = {model: cases(model) for model in ('deepseek', 'qwen')}
    if ([g['targets'] for g in base['groups']] != replay['deepseek']['default']['groups']
            or read_json(qwen)['groups'] != replay['qwen']['default']['groups']):
        raise ValueError('The replay controls differ from the deployed group layouts')
    return dict(
        sources={name: sha_file(SOURCE / name) for name in FILES},
        deepseek_reference_sha256=sha_file(REFERENCE),
        deepseek_measurement_sha256=sha_file(REFERENCE.with_name('measurement.json')),
        qwen_reference_sha256=sha_file(qwen), qwen_trace_sha256=sha_file(qwen_trace),
        qwen_fold_sha256=sha_file(folded), deepseek_input_sha256=sha_file(VALIDATION),
        deepseek_ids=[row['id'] for row in rows],
        deepseek_trace_shas=[row['trace_sha256'] for row in traces],
        gpu_cases={name: list(policy) for name, policy in GPU_CASES.items()},
        replay=replay,
        decode_max_new_tokens=65, seed=17,
    )


def verify_config():
    cfg = read_json(ROOT / 'config.json')
    if cfg != configuration():
        raise ValueError('The frozen hyperparameter configuration changed')
    queue.checked_outputs(EXECUTION / 'source', cfg['sources'])
    return cfg


def timing_config(arm, config):
    cfg = read_json(REFERENCE)
    width, threshold = config['gpu_cases'][arm]
    policy = dict(cfg['rank6_score'])
    if threshold is not None:
        policy['threshold_ns'] = threshold
    return dict(cfg, method=arm, requests=TIMING_REQUESTS, request_ids=config['deepseek_ids'],
                input_path=str(VALIDATION), input_sha256=config['deepseek_input_sha256'],
                order_sha256=queue.order_sha256(config['deepseek_ids']),
                caps=cfg['caps'] if width == 'mixed' else [width] * 26,
                rank6_score=policy, rank6_layers=[] if threshold is None else cfg['rank6_layers'],
                queue_sources={**cfg['queue_sources'], **config['sources']},
                reference_files={**cfg['reference_files'], str(REFERENCE): config['deepseek_reference_sha256']})


def recover_completed(path, job, proof):
    """Accept a zero-exit measurement if revocation happened at finalization."""
    from .rolling_exit import valid_hint

    raw, launch = read_json(path / 'complete.json'), read_json(path / 'launch.json')
    if not job or raw['business_revoked'] is not True or raw['exit_code'] != 0 or raw['failure'] is not None:
        return False
    worker = read_json(Path(launch['argv'][-1]))
    hint = Path(worker['completion_hint'])
    return (worker['identity'] == digest(job) and worker['binding'] == job['binding']
            and valid_hint(hint, nonce=worker['attempt_nonce'], identity=worker['identity'], stage=job['stage'])
            and read_json(hint)['completed'] == TIMING_REQUESTS and proof.stat().st_mtime <= hint.stat().st_mtime)


stage = _derive(queue.stage_attempt, (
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
), ROOT=ROOT, EXECUTION=EXECUTION, publish=progress, budget=budget, recover_completed=recover_completed)

launch = rebind(sealed.launch, ENTRY=ENTRY, UNIT=UNIT)


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Frozen configuration differs at {path}')
    else:
        atomic_json(path, value)


def run():
    queue.require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / 'complete.json').is_file():
            queue.checked_outputs(ROOT, read_json(ROOT / 'complete.json')['files'])
            return
        budget(48 << 20)
        cfg = configuration()
        freeze(ROOT / 'config.json', cfg)
        snap = EXECUTION / 'source'
        snap.mkdir(exist_ok=True)
        for name in FILES:
            if not (snap / name).exists():
                shutil.copyfile(SOURCE / name, snap / name)
        queue.checked_outputs(snap, cfg['sources'])
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        try:
            for model in ('deepseek', 'qwen'):
                progress('waiting_for_cpu', model=model)
                stage(f'replay-{model}', ROOT / 'replay' / model / 'complete.json',
                      ['python3', '-B', '-m', ENTRY, 'replay', '--model', model])
                report()
            for arm in GPU_CASES:
                path = ROOT / 'system' / arm
                case = timing_config(arm, cfg)
                freeze(path / 'config.json', case)
                label = f'schedule-{arm}'
                job = dict(stage=label, arm=arm, policy='timing', family='deepseek',
                           method=arm, round=0, binding=digest(case))
                progress('waiting_for_gpu', arm=arm, total=TIMING_REQUESTS)
                stage(label, path / 'measurement.json', None, gpu=True, job=job)
                report()
            files = report()
            atomic_json(ROOT / 'complete.json', dict(passed=True, at=now(), files=files))
            progress('complete', timing_requests=TIMING_REQUESTS * len(GPU_CASES))
        except Exception as error:
            progress('interrupted', error=repr(error))
            raise


def report():
    from .retrace_hyperparam_system import report_results

    return report_results()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'replay', 'worker', 'engine',
                                          'status', 'report'))
    parser.add_argument('--job', type=Path)
    parser.add_argument('--model', choices=('deepseek', 'qwen'))
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'audit':
        print(dict(binding=digest(configuration()), budget=budget(48 << 20)))
    elif args.action == 'run':
        run()
    elif args.action == 'status':
        path = ROOT / 'status.json'
        print(dict(state=read_json(path) if path.is_file() else None,
                   replay={m: len(tuple((ROOT / 'replay' / m).glob('case-*.json')))
                           for m in ('deepseek', 'qwen')},
                   timing={a: len(tuple((ROOT / 'system' / a / 'requests').glob('*.json')))
                           for a in GPU_CASES}))
    elif args.action == 'report':
        report()
    elif args.action == 'replay':
        from .retrace_hyperparam_replay import worker

        worker(args.model)
    else:
        from .retrace_hyperparam_system import execute

        execute(args.action, args.job)


if __name__ == '__main__':
    main()
