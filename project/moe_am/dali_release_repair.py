"""Initialize Marlin's alignment padding and resume the released DALI run."""

import argparse
import fcntl
import shlex
import shutil
import subprocess
from pathlib import Path
from statistics import fmean
from time import sleep
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import dali_release_1600 as release
from . import retrace_alpha1_1600 as alpha
from .cache_followup_queue import checked_outputs, service_state
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_hyperparams import freeze


ENTRY = 'moe_am.dali_release_repair'
UNIT = 'moe-dali-marlin-padding-repair-20261213-v1'
ROOT, EXECUTION = release.ROOT, release.EXECUTION
RECOVERY = ROOT / 'recovery/marlin_padding'
SOURCE = Path(__file__).resolve()
SNAPSHOT = EXECUTION / 'source' / SOURCE.name
MANIFEST = RECOVERY / 'config.json'
FIRST = 792
FAILED = EXECUTION / 'guard/attempts/ecf-dali-release-timing-deepseek_20261213T141855_03edcec8'
COPY = '        padding_input[:,:self.orin_in_features] = x\n'
launch = rebind(release.queue.launch, ENTRY=ENTRY, UNIT=UNIT)
stage = rebind(release.stage, ENTRY=ENTRY)


def padded_forward(original):
    return _derive(original, ((COPY, COPY +
        '        if self.in_features > self.orin_in_features:\n'
        '            padding_input[:, self.orin_in_features:].zero_()\n'),))


def verify_padding(torch, linear, original, repaired, prompt_length):
    if not linear.padding or (linear.orin_in_features, linear.in_features) != (10944, 11008):
        raise ValueError('Unexpected geometry for the DeepSeek dense down projection')
    row = torch.arange(linear.orin_in_features, dtype=torch.float32, device=linear.device)
    sample = (row.remainder(97) * .002 - .096).to(torch.bfloat16)
    sample = sample.expand(prompt_length, -1).contiguous()
    poison = _derive(original, ((COPY, '        padding_input.fill_(float("nan"))\n' + COPY),))
    finite = _derive(original, ((COPY, '        padding_input.fill_(3.)\n' + COPY),))
    dirty = poison(linear, sample)
    clean = repaired(linear, sample)
    intact = finite(linear, sample)
    bad = int((~dirty.isfinite()).sum().item())
    if not bad or not clean.isfinite().all().item() or not torch.equal(clean, intact):
        raise ValueError('Marlin padding did not reproduce the fault and preserve the finite output')
    return dict(rows=prompt_length, input_features=linear.orin_in_features,
                padded_features=linear.in_features, uninitialized_nan_outputs=bad,
                zero_padding_finite=True, finite_tail_matches=True)


def install_padding(model, run, lifetime):
    import torch
    from ktransformers.operators.linear import KLinearMarlin
    from linear_cpugpu import KLinearMarlinCPUGPU

    original = KLinearMarlin.forward
    repaired = padded_forward(original)
    lifetime.enter_context(patch.object(KLinearMarlin, 'forward', repaired))
    for name in ('forward', 'forward_warmup'):
        lifetime.enter_context(patch.object(KLinearMarlinCPUGPU, name,
                                           padded_forward(getattr(KLinearMarlinCPUGPU, name))))
    if run.index != FIRST:
        return None
    projection = model.model.layers[0].mlp.down_proj.generate_linear
    if type(projection) is not KLinearMarlin:
        raise ValueError('The first dense down projection did not select author Marlin')
    proof = verify_padding(torch, projection, original, repaired, len(run.rows[FIRST]['input_ids']))
    atomic_json(run.attempt / 'padding_kernel_test.json', proof)
    return proof


measure_deep = _derive(release.measure_deep, ((
    '    model, tokenizer = author.load_model(run.cfg, chat)\n',
    '    model, tokenizer = author.load_model(run.cfg, chat)\n'
    '    install_padding(model, run, lifetime)\n',
),), install_padding=install_padding)


def verify_resumed_request(run, row, measured, measure):
    run.guard()
    repeat = measure(row, run.index, run.cfg['max_new_tokens'])
    fields = ('generated_ids', 'stop_reason', 'native_sha256', 'dali_layers')
    if not measured['decode_steps'] or any(measured[k] != repeat[k] for k in fields):
        raise ValueError('The repaired request did not repeat its output and native route')
    kernel = run.attempt / 'padding_kernel_test.json'
    atomic_json(run.attempt / 'resumed_request_test.json', dict(passed=True, request_number=FIRST+1,
        id=row['id'], input_ids_sha256=row['input_ids_sha256'], kernel_sha256=sha_file(kernel),
        generation_sha256=digest(measured['generated_ids']), native_sha256=measured['native_sha256'],
        decode_steps=measured['decode_steps'], repetitions=2))


run_engine = _derive(release.run_engine, ((
    "        if run.cfg['policy'] == 'smoke':",
    "        if run.family == 'deepseek' and run.index == FIRST:\n"
    '            verify_resumed_request(run, row, measured, measure)\n'
    "        if run.cfg['policy'] == 'smoke':",
),), measure_deep=measure_deep, FIRST=FIRST, verify_resumed_request=verify_resumed_request)


def execute(action, job):
    identity = read_json(MANIFEST)
    if sha_file(SOURCE) != identity['adapter_sha256'] or sha_file(SNAPSHOT) != identity['adapter_sha256']:
        raise ValueError('The repair adapter differs from its saved identity')
    with release.workspace(read_json(job)['policy']), patch.object(release.queue, 'ENTRY', ENTRY):
        if action == 'worker':
            release.worker(job)
        else:
            rebind(release.base.engine, Requests=release.Requests, deep_engine=run_engine, qwen_engine=run_engine)(job)


def freeze_repair(rows):
    done, terminal, freed = (read_json(FAILED / name) for name in ('complete.json', 'terminal.json', 'release.json'))
    if (done['business_revoked'] or terminal['ExitCode'] != 1 or terminal['OOMKilled']
            or terminal['Pid'] or terminal['Running'] or not freed['released'] or not freed['gpu_release']['verified']):
        raise ValueError('The failed DALI attempt has no verified release')
    job = read_json(Path(read_json(FAILED / 'launch.json')['argv'][-1]))
    if (job['family'], job['policy']) != ('deepseek', 'timing'):
        raise ValueError('The repair is bound to the failed DeepSeek timing stage')
    attempt = EXECUTION / 'workers' / job['attempt_nonce']
    log = attempt / 'engine.log'
    if 'NonFinitePrefill: DALI prefill produced non-finite logits' not in log.read_text():
        raise ValueError('The original prefill failure signature is missing')
    old = release.folder('deepseek', 'timing')
    receipts = release.queue.completed_rows(old, rows, job['binding'])
    if len(receipts) < FIRST or any(row['attempt'] != job['attempt_nonce'] for row in receipts[:FIRST]):
        raise ValueError('A receipt in the accepted 792-request prefix is missing')
    config = dict(adapter_sha256=sha_file(SOURCE), previous_attempt=str(FAILED),
                  previous_release_sha256=sha_file(FAILED / 'release.json'), previous_log_sha256=sha_file(log),
                  deepseek_binding=job['binding'], preserved_requests=FIRST,
                  preserved_prefix_sha256=digest([sha_file(old/'requests'/f'{i:04d}.json') for i in range(FIRST)]),
                  regression_request=dict(index=FIRST, id=rows[FIRST]['id'], input_ids_sha256=rows[FIRST]['input_ids_sha256']),
                  repair='zero only the Marlin input alignment tail')
    if not MANIFEST.is_file():
        freeze(RECOVERY / 'original_status.json', read_json(ROOT / 'status.json'))
    freeze(MANIFEST, config)
    if not SNAPSHOT.exists():
        shutil.copyfile(SOURCE, SNAPSHOT)
    if sha_file(SNAPSHOT) != config['adapter_sha256']:
        raise ValueError('The archived repair source changed')
    (RECOVERY / 'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf-8')


def checked_regression():
    row = read_json(release.folder('deepseek', 'timing') / 'requests' / f'{FIRST:04d}.json')
    attempt = EXECUTION / 'workers' / row['attempt']
    result = read_json(attempt / 'resumed_request_test.json')
    if (not result['passed'] or result['kernel_sha256'] != sha_file(attempt / 'padding_kernel_test.json')
            or result['native_sha256'] != row['native_sha256']
            or result['generation_sha256'] != digest(row['generated_ids'])):
        raise ValueError('The first recovered request differs from its regression proof')
    return result


def report():
    results = release.report()
    location = ROOT / 'report/summary.md'
    if 'deepseek' in results:
        cfg = read_json(release.folder('deepseek', 'timing') / 'config.json')
        rows = release.queue.completed_rows(release.folder('deepseek', 'timing'), release.COHORT()[0], digest(cfg))
        text = location.read_text(encoding='utf-8')
        lines = ['', '## DeepSeek 修复与续跑', '',
                 '前 792 题来自原运行。第 793 题起，对 Marlin 的输入对齐尾部进行零填充。'
                 '第 793 题单独复查了生成和真实路由。各段独立初始化分派用的耗时表。', '',
                 '| 题目段 | 题数 | Prefill ms | Decode ms/Token | 完整请求 s |',
                 '|---|---:|---:|---:|---:|']
        for name, group in (('修复前', rows[:FIRST]), ('修复后', rows[FIRST:])):
            prefill = fmean(r['prefill_ms'] for r in group)
            decode = fmean(r['decode_ms']/r['decode_steps'] for r in group if r['decode_steps'])
            service = fmean(r['service_ms'] for r in group)/1000
            lines.append(f'| {name} | {len(group)} | {prefill:.3f} | {decode:.3f} | {service:.3f} |')
        tmp = location.with_suffix('.tmp')
        tmp.write_text(text + '\n'.join(lines) + '\n', encoding='utf-8')
        tmp.replace(location)
    return results


def run():
    release.queue.require_controller_limits()
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = ROOT / 'complete.json'
        if completed.is_file():
            checked_outputs(ROOT, read_json(completed)['files'])
            return
        release.reserve(16 << 20)
        study = release.configuration()
        if study != read_json(ROOT / 'config.json'):
            raise ValueError('The original DALI configuration changed')
        rows, _ = release.COHORT()
        freeze_repair(rows)
        for model in release.SLOTS:
            if release.metrics(model, 'smoke') is None:
                raise ValueError(f'Missing the accepted {model} smoke result')
        while service_state(alpha.UNIT)['ActiveState'] not in ('inactive', 'failed'):
            release.progress('deepseek', 'dali', 'waiting_for_alpha1', completed=FIRST, total=release.COUNT)
            sleep(30)
        if (alpha.EXECUTION / 'gpu_inflight_or_unknown.json').exists():
            raise RuntimeError('The preceding alpha=1 run has no confirmed GPU release')
        for family in release.SLOTS:
            cfg = release.case_config(family, 'timing', study)
            freeze(release.folder(family, 'timing') / 'config.json', cfg)
            if release.metrics(family, 'timing') is None:
                stage(family, 'timing', cfg)
            if release.metrics(family, 'timing') is None:
                raise ValueError(f'The resumed {family} stage lacks an accepted measurement')
            freeze(RECOVERY / 'validated_request.json', checked_regression())
            report()
        names = ('config.json', 'cpu_contract.json', 'report/metrics.json', 'report/summary.md',
                 *(str(p.relative_to(ROOT)) for p in (MANIFEST, RECOVERY/'validated_request.json', RECOVERY/'REPRODUCE.txt')))
        atomic_json(completed, dict(passed=True, requests=2*release.COUNT, at=now(), storage=release.reserve(),
                    files={name: sha_file(ROOT/name) for name in names}))
        release.progress(None, 'dali', 'complete', total=2*release.COUNT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'engine'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        try:
            run()
        except Exception as error:
            release.progress(None, 'dali', 'repair_interrupted', error=repr(error))
            raise
    else:
        execute(args.action, args.job)


if __name__ == '__main__':
    main()
