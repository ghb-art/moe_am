"""Guarded, two-pass comparison on the sealed 1600-request WildChat stream."""
from __future__ import annotations

import argparse
import fcntl
import inspect
import json
from pathlib import Path
import time

from .common import atomic_json, digest, now, read_json, sha_file
from . import cache_followup_queue as upstream
from . import paper_wildchat_supervisor as limits
from .paper_wildchat_supervisor import budget as _supervisor_budget

ROOT = limits.ROOT.with_name('deepseek_paper_baselines1600_v4')
EXECUTION = limits.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-paper-baselines1600-v5'
MODES = ('none', 'arc')
METHODS = ('demand', 'local', 'fate', 'dali', 'finemoe', 'moe_infinity', 'speculating')
PUBLISHED = dict(
    fate='https://arxiv.org/html/2502.12224v2',
    dali='https://arxiv.org/html/2602.03495v1',
    finemoe='https://arxiv.org/html/2502.05370v2',
    moe_infinity='https://arxiv.org/html/2401.14361v3',
    speculating='https://arxiv.org/html/2603.19289v1')
OFFICIAL_CODE = dict(
    fate='https://github.com/FFFzy/Fate_open/tree/f7c0eebc9648b0335c2f18a85acf88a438096480',
    dali=None,
    finemoe='https://github.com/IntelliSys-Lab/FineMoE-EuroSys26/tree/80717e96e6f52aaad6032b8844d6973a2daccca6',
    moe_infinity='https://github.com/EfficientMoE/MoE-Infinity/tree/c87fa0a2c94b44725e5639c0598c6ccc37359cde',
    speculating='https://github.com/axonn-ai/yalis/tree/b1970f7881129d92448e2f83b0702fea48644b92')
SPEC_ROOT = limits.ROOT.with_name('deepseek_speculating_experts_v1')/'calibration'
DALI_ROOT = limits.ROOT.with_name('deepseek_dali_accuracy_v1')


def require(condition, text):
    if not condition:
        raise ValueError(text)


def budget(extra=0):
    return _supervisor_budget(extra, root=ROOT, execution=EXECUTION)


def publish(phase, **fields):
    atomic_json(ROOT/'status.json', dict(phase=phase, updated=now(), **fields))


def manifest():
    package = Path(__file__).parent
    paths = set(package.glob('paper_baselines*.py'))
    paths.update((package.parent/'tests').glob('test_paper_baselines*.py'))
    paths.add(package.parent/'docs'/'paper_baselines1600.md')
    return dict(**upstream.source_manifest(), **{
        str(path.relative_to(package.parent)): sha_file(path) for path in sorted(paths)})


def wait_for_upstream():
    publish('waiting_for_existing_cache_study', unit=upstream.UNIT)
    while True:
        status = upstream.service_state(upstream.UNIT)
        if status['ActiveState'] not in ('active', 'activating', 'deactivating', 'reloading'):
            break
        time.sleep(30)
    done = upstream.ROOT/'complete.json'
    prior = read_json(done)
    require(prior.get('passed') is True and status['Result'] == 'success',
            'Existing cache study did not reach an accepted terminal result')
    upstream.checked_outputs(upstream.ROOT, {
        'report/complete.json': prior['report_sha256'],
        'schedule.json': prior['schedule_sha256'],
        'config.json': prior['config_sha256']})
    return sha_file(done)


def configuration(upstream_sha):
    from .paper1600_system_worker import ROOT as sealed, MODEL_REVISION
    from .paper_baselines_reuse import manifest as reuse_manifest
    old = read_json(upstream.ROOT/'config.json')
    history = {key: old[key] for key in ('bank_root', 'coarse', 'fine', 'attention_percent', 'binding')}
    inputs = sealed/'inputs/main.jsonl'
    categories, identifiers = {}, set()
    with inputs.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            require(row['id'] not in identifiers and 1 <= len(row['input_ids']) <= 512,
                    'Changed WildChat request')
            identifiers.add(row['id'])
            categories[row['category']] = categories.get(row['category'], 0)+1
    require(len(identifiers) == 1600 and len(categories) == 8 and set(categories.values()) == {200},
            'The frozen WildChat1600 cohort is incomplete')
    return dict(schema='paper-baselines1600-v1', sources=manifest(), reused_smokes=reuse_manifest(),
                upstream_sha256=upstream_sha, input_sha256=sha_file(inputs), categories=categories,
                reference_sha256=sha_file(sealed/'accuracy/main/complete.json'),
                methods=METHODS, cache_modes=MODES, history=history, model_revision=MODEL_REVISION,
                papers=PUBLISHED, official_code=OFFICIAL_CODE,
                dali_calibration_sha256=sha_file(DALI_ROOT/'calibrate/complete.json'),
                spec_calibration_sha256=sha_file(SPEC_ROOT/'complete.json'),
                spec_defaults_sha256=sha_file(SPEC_ROOT/'defaults.safetensors'),
                targets=list(range(2, 27)), prediction_top_k=6, prefetch_inflight=1,
                common_slots=895, cache_policy='Fate per-layer ARC on original 895-slot layout',
                rng_seed=17, max_new_tokens=65,
                no_reuse='Each routed layer expires after the real decode use of an expert. '
                         'Prefill mappings are dropped before decode. No layer is pinned in this mode.')


def attempt():
    """Use exactly the existing admission, resources and release owner."""
    code = inspect.getsource(upstream.stage_attempt)
    original_module = 'moe_am.cache_followup_live'
    require(code.count(original_module) == 1, 'Guarded worker entrypoint changed')
    scope = dict(upstream.stage_attempt.__globals__, ROOT=ROOT, EXECUTION=EXECUTION,
                 budget=budget, publish=publish)
    exec(compile(code.replace(original_module, 'moe_am.paper_baselines_worker', 1),
                 __file__+'<guarded-attempt>', 'exec'), scope)
    return scope['stage_attempt']


def cell(root, stage, mode, method):
    require(stage in ('smoke', 'full') and mode in MODES and method in METHODS, 'Unknown comparison cell')
    return root/'runs'/stage/mode/method


def verify_smokes(frozen):
    from . import paper1600_stream as stream
    from .paper_baselines_reuse import resolve

    binding = digest(frozen)
    evidence = {}
    for method in METHODS:
        group = []
        for mode in MODES:
            folder, expected_binding = resolve(ROOT, frozen, mode, method)
            source_root = folder.parents[3]
            receipt_path = folder/'complete.json'
            receipt = read_json(receipt_path)
            owner = read_json(source_root/'owners'/f'smoke_{mode}_{method}.json')
            require(receipt['passed'] and receipt['binding'] == expected_binding and receipt['completed'] == 2
                    and owner['sha256'] == sha_file(receipt_path), 'Unaccepted comparison smoke')
            directory = Path(receipt['stream_path'])
            require(directory.is_relative_to(source_root/'system') and not directory.is_symlink(),
                    'Unexpected smoke stream directory')
            upstream.checked_outputs(directory, dict(receipt['ledger'],
                                     **{'stream.json': receipt['stream_sha256']}))
            block = stream._block_path(directory, 0, 2)
            committed = read_json(block/'commit.json')
            upstream.checked_outputs(block, committed['files'])
            rows = [read_json(block/f'requests/{index:04d}/summary.json') for index in range(2)]
            require(all(row['decode_steps'] == 8 for row in rows), 'Smoke must cover eight native decode steps')
            group.append([{key: row[key] for key in ('request_id', 'generated_token_ids', 'stop_reason',
                          'native_expert_sha256', 'prediction_sha256')} for row in rows])
            evidence[mode+'_'+method] = owner['sha256']
        require(group[0] == group[1], f'{method} smoke changed native results or predictions between modes')
    atomic_json(ROOT/'smoke_verified.json', dict(passed=True, binding=binding, arms=evidence))


def run():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            configuration_path = ROOT/'config.json'
            queue_path = ROOT/'queued.json'
            queued = json.loads(json.dumps(configuration(None)))
            if queue_path.exists():
                require(read_json(queue_path) == queued, 'Queued source/data identity changed')
            else:
                atomic_json(queue_path, queued)
            frozen = configuration(wait_for_upstream())
            # Normalize tuples in the in-memory scientific configuration.
            frozen = json.loads(json.dumps(frozen))
            require(dict(frozen, upstream_sha256=None) == queued,
                    'Inputs or source changed while waiting for the previous experiment')
            if configuration_path.exists():
                require(read_json(configuration_path) == frozen, 'Frozen source/data identity changed')
            else:
                atomic_json(configuration_path, frozen)
            budget(32 << 20)
            stage = attempt()
            for phase in ('smoke', 'full'):
                if phase == 'full':
                    verify_smokes(frozen)
                for mode in MODES:
                    for method in METHODS:
                        folder = cell(ROOT, phase, mode, method)
                        label = f'{phase}_{mode}_{method}'
                        if phase == 'smoke' and f'{mode}_{method}' in frozen['reused_smokes']:
                            from .paper_baselines_reuse import resolve
                            reused, _ = resolve(ROOT, frozen, mode, method)
                            publish('smoke_reused', mode=mode, method=method, cell=str(reused))
                            continue
                        publish(phase, mode=mode, method=method, cell=str(folder))
                        stage(label, folder/'complete.json', None, gpu=True,
                              job=dict(stage=phase, policy=mode, arm=method, round=0,
                                       binding=digest(frozen), config_sha256=sha_file(configuration_path)))
            publish('report')
            stage('report', ROOT/'report/complete.json',
                  ['python3', '-B', '-m', 'moe_am.paper_baselines_report'], gpu=False)
            atomic_json(ROOT/'complete.json', dict(passed=True,
                        config_sha256=sha_file(configuration_path),
                        report_sha256=sha_file(ROOT/'report/complete.json')))
            publish('complete')
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'run', 'status'))
    cmd = parser.parse_args().command
    if cmd == 'run':
        run()
    elif cmd == 'audit':
        print(json.dumps(configuration(None), ensure_ascii=False, indent=2))
    else:
        for path in (upstream.ROOT/'status.json', ROOT/'status.json', ROOT/'complete.json'):
            if path.is_file():
                print(path, json.dumps(read_json(path), ensure_ascii=False))


if __name__ == '__main__':
    main()
