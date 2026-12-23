"""Re-run the two repaired Fate backends on the frozen 1,600-request stream."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
import subprocess
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import fate_arc_checkpoint as checkpoint, fate_local_repair as repair, fate_local_smoke as smoke
from . import wildchat1600_queue as sealed, wildchat1600_runtime as runtime
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper_wildchat_supervisor import budget as stream_budget


ENTRY = 'moe_am.fate_repaired_1600'
UNIT = 'moe-fate-repaired-wildchat1600-v1'
ROOT = sealed.ROOT.with_name('deepseek_qwen36_fate_repaired1600_v1')
EXECUTION = sealed.EXECUTION.with_name(ROOT.name)
CALIBRATION = ROOT / 'calibration'
SMOKE_ROOT = smoke.ROOT
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
FAMILIES = tuple(sealed.MODELS)
SOURCE = Path(__file__)
SOURCES = (SOURCE, *(SOURCE.with_name(name) for name in (
    'fate_arc_checkpoint.py', 'fate_local_repair.py', 'wildchat1600_queue.py', 'wildchat1600_runtime.py',
    'native_author_workload.py', 'native_fate_13g.py', 'qwen36_wildchat_other.py', 'qwen36_wildchat_24g.py',
    'qwen36_grouped_runtime.py')))
launch = rebind(sealed.launch, UNIT=UNIT, ENTRY=ENTRY)


@contextmanager
def local_queue():
    # These bindings live in the separate controller or worker process.
    with patch.multiple(sealed, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget):
        yield


def prepare(rows):
    budget(24 << 20)
    configs = {}
    sources = {path.name: sha_file(path) for path in SOURCES}
    saved = EXECUTION / 'source'
    saved.mkdir(parents=True, exist_ok=True)
    for path in SOURCES:
        target = saved / path.name
        if not target.exists():
            shutil.copyfile(path, target)
        if sha_file(target) != sources[path.name]:
            raise ValueError(f'The archived Fate source differs at {target}')
    for family in FAMILIES:
        old = sealed.directory(family, 'fate')
        quality = sealed.directory(family, 'accuracy') / 'measurement.json'
        if sealed.accepted(family, 'fate', rows) is None or sealed.accepted(family, 'accuracy', rows) is None:
            raise ValueError(f'The sealed {family} timing and BF16 accuracy inputs are required')
        smoke_path = SMOKE_ROOT / family / 'smoke.json'
        proof = read_json(smoke_path)
        owner = read_json(SMOKE_ROOT / 'owners' / f'fate-repair-{family}.json')
        if (not proof['passed'] or not sealed.usable(Path(owner['attempt']), True)
                or owner['sha256'] != sha_file(smoke_path)):
            raise ValueError(f'The repaired {family} smoke is unverified')
        original = Path(proof['settings']['calibration_file'])
        record = read_json(original)
        copied = CALIBRATION / original.name
        if not copied.exists():
            atomic_json(copied, record)
        if sha_file(copied) != sha_file(original):
            raise ValueError(f'The copied {family} calibration differs from the tested record')
        cfg = read_json(old / 'config.json')
        cfg.update(queue_sources=sources, repaired_fate=True,
                   calibration=dict(path=str(copied), limit=record['decode_limit'], slots=record['identity']['slots']),
                   resume='drained ARC queues and GPU resident expert IDs, committed per request')
        cfg['reference_files'].update({str(path): sha_file(path) for path in (
            old / 'config.json', old / 'measurement.json', quality, smoke_path, copied)})
        configs[family] = cfg
        path = ROOT / family / 'fate' / 'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError(f'The formal Fate configuration changed at {path}')
        if not path.exists():
            atomic_json(path, cfg)
    return configs


class Requests(runtime.Requests):
    def __init__(self, job):
        super().__init__(job)
        self.guard()
        self.index, self.saved_cache = checkpoint.recover(
            self.folder, self.index, self.rows, self.job['binding'])
        self.pending = self.rows[self.index:]

    save = _derive(runtime.Requests.save, (
        ('    atomic_json(path, values)', '    self.commit(path, values, item)'),
    ))

    def commit(self, path, values, item):
        for key in ('prefill_demand_copies', 'prefill_prefetch_copies', 'decode_demand_copies',
                    'decode_prefetch_copies', 'prefetch_submitted', 'prefetch_consumed'):
            if key in item:
                values[key] = item[key]
        checkpoint.commit(self.folder / 'arc_checkpoint.json', path, values, self.cache_layers())


def attach(run, settings, layers, copy, torch):
    cfg = run.cfg['calibration']
    actual = (settings['calibration_file'], settings['decode_limit'], [arc.max_size for arc, _ in layers()])
    if actual != (cfg['path'], cfg['limit'], cfg['slots']):
        raise ValueError('The Fate calibration or expert layout differs from the verified smoke')
    run.cache_layers = layers
    count = 0
    started = monotonic()
    if run.saved_cache is not None:
        count = checkpoint.restore(layers(), run.saved_cache, copy)
        torch.cuda.synchronize()
    atomic_json(run.attempt / 'setup.json', dict(settings, resumed_after=run.index,
                restored_weights=count, restore_seconds=monotonic()-started))


def deep_engine(run, _lifetime):
    import torch
    from . import native_author_workload as workload

    sealed.checked_outputs(Path(run.cfg['author_path']), run.cfg['author_sha256'])

    def build(model, cfg):
        engine = repair.build_deepseek(model, cfg, CALIBRATION)
        try:
            attach(run, engine.receipt(), lambda: [(layer.arc, layer.cache) for layer in engine.layers],
                   lambda layer, expert: engine.layers[layer].copy(expert, 4), torch)
        except BaseException:
            engine.close()
            raise
        return engine

    def measure(engine, row, maximum):
        submitted, consumed = engine.prefetch_submitted, engine.prefetch_copies
        result = workload.measure(engine, row, maximum)
        return dict(result, prefetch_submitted=engine.prefetch_submitted-submitted,
                    prefetch_consumed=engine.prefetch_copies-consumed)

    args = SimpleNamespace(config=run.path, output=run.attempt / 'formal',
                           model=Path(run.cfg['model_directory']), smoke=False, lease=run.job['lease_path'])
    rebind(workload.run, inputs=lambda _: run.pending, atomic_json=run.write, measure=measure)(args, build)


def qwen_engine(run, lifetime):
    import torch
    from .cache_transfer_probe import nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .qwen36_grouped_24g import enforce
    from .qwen36_grouped_runtime import load_model
    from .qwen36_wildchat_24g import measure
    from .token_endpoint_timing import hf_endpoints

    guard = SampledMemoryGuard(nvml_snapshot, enforce, run.job['lease_path'],
                               fault_path=run.attempt / 'memory_fault.json').start()
    lifetime.callback(guard.stop)
    lifetime.enter_context(torch.inference_mode())
    lifetime.enter_context(hf_endpoints())
    model, modules, tokenizer, setup = load_model(Path(run.cfg['model_directory']), guard)
    engine, scorer, bank, metadata = repair.build_qwen(model, modules, guard, CALIBRATION)
    lifetime.callback(engine.close)
    backend = engine.backend
    attach(run, dict(setup, **metadata), lambda: list(zip(backend.arcs, backend.cache, strict=True)),
           lambda layer, expert: backend.copy(layer, expert, 4, False), torch)
    for row in run.pending:
        guard()
        result, _ = measure(model, tokenizer, engine, scorer, bank, row, guard, run.cfg['max_new_tokens'])
        run.save(result)


def execute(action, path):
    with local_queue():
        if action == 'worker':
            rebind(runtime.worker, Requests=Requests)(path)
        else:
            rebind(runtime.engine, Requests=Requests, deep_engine=deep_engine, qwen_engine=qwen_engine)(path)


def report(rows):
    comparisons = {}
    lines = ['# Fate 修订版复测', '',
             '每个模型使用同一冻结顺序的 WildChat 1600 题。计时沿用旧表口径。'
             '准确率引用原独立 BF16 预测核心评估。', '']
    for family in FAMILIES:
        label, _, cap, top_k, _ = sealed.MODELS[family]
        original, _ = sealed.accepted(family, 'fate', rows)
        bf16, _ = sealed.accepted(family, 'accuracy', rows)
        quality = [row['scores']['fate'] for row in bf16]
        old = sealed.summarize(original, quality)
        with local_queue():
            repaired = sealed.accepted(family, 'fate', rows)
        metrics = dict(original=old)
        comparisons[family] = metrics
        lines.extend((f'## {label} · {cap // 1_000_000_000} GB', '',
            f'| 版本 | 题数 | Recall@{top_k} | 完整 Top-{top_k} | Prefill ms | Decode ms/Token | Token/s | 请求秒 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|'))
        variants = [('修复前', old)]
        if repaired is not None:
            fixed, proof = repaired
            revised = sealed.summarize(fixed, quality)
            revised['peak_sample_bytes'] = proof['peak_sample_bytes']
            pairs = list(zip(original, fixed, strict=True))
            metrics.update(repaired=revised, generation_changed=sum(
                a['generated_ids'] != b['generated_ids'] for a, b in pairs),
                length_changed=sum(a['decode_steps'] != b['decode_steps'] for a, b in pairs),
                stop_reason_changed=sum(a['stop_reason'] != b['stop_reason'] for a, b in pairs))
            variants.append(('修订版', revised))
        for name, stats in variants:
            score = stats['accuracy']
            lines.append(f"| {name} | {stats['requests']} | {score['recall']:.2f}% | {score['exact']:.2f}% | "
                         f"{stats['prefill_ms']:.3f} | {stats['decode_ms_per_token']:.3f} | "
                         f"{stats['decode_tokens_per_second']:.2f} | {stats['request_seconds']:.3f} |")
        lines.append('')
        if repaired is not None:
            lines.extend((f"同题生成序列变化 {metrics['generation_changed']} 题，步数变化 "
                          f"{metrics['length_changed']} 题，停止原因变化 {metrics['stop_reason_changed']} 题。", ''))
    output = ROOT / 'report'
    atomic_json(output / 'metrics.json', dict(models=comparisons, at=now()))
    pending = output / 'summary.tmp'
    pending.write_text('\n'.join(lines), encoding='utf-8')
    pending.replace(output / 'summary.md')
    return comparisons


def run():
    sealed.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, _ = sealed.cohort()
        configs = prepare(rows)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        for family in FAMILIES:
            with local_queue():
                if sealed.accepted(family, 'fate', rows) is None:
                    sealed.progress(family, 'fate', 'waiting_for_gpu', total=sealed.COUNT)
                    try:
                        sealed.run_stage(family, 'fate', configs[family])
                    except BaseException as error:
                        sealed.progress(family, 'fate', 'interrupted', error=repr(error))
                        raise
                    if sealed.accepted(family, 'fate', rows) is None:
                        raise ValueError(f'The {family} stage has no confirmed release receipt')
            report(rows)
        atomic_json(ROOT / 'complete.json', dict(passed=True, requests=2 * sealed.COUNT,
                    report_sha256=sha_file(ROOT / 'report' / 'metrics.json'), storage=budget(), at=now()))
        with local_queue():
            sealed.progress(None, None, 'complete', total_requests=2 * sealed.COUNT)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'engine', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    elif args.action == 'report':
        report(sealed.cohort()[0])
    else:
        status = ROOT / 'status.json'
        print(dict(state=read_json(status) if status.is_file() else None, requests={
            family: sum(1 for _ in (ROOT / family / 'fate' / 'requests').glob('*.json'))
            for family in FAMILIES}))


if __name__ == '__main__':
    main()
