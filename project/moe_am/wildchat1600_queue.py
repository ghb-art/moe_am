"""Run both frozen six-engine comparisons as one resumable platform-priority queue."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from statistics import fmean
import fcntl
import json
import shlex
import shutil
import subprocess

from paper80_v2.resident import _derive

from . import deepseek_fixed_groups_80 as deep, native_dali_paper_80 as dali
from . import qwen36_spec as qwen, six_method_ttft_80 as six
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, now, read_json, sha_file
from .paper1600_dataset_verify import order_sha256
from .paper1600_run_control import MODEL_PATH, require_controller_limits
from .paper_wildchat_supervisor import budget as stream_budget


ENTRY = 'moe_am.wildchat1600_queue'
UNIT = 'moe-wildchat1600-two-models-v2'
ROOT = deep.ROOT.with_name('deepseek_qwen36_wildchat1600_v2')
EXECUTION = deep.EXECUTION.with_name(ROOT.name)
DATA = ROOT.with_name('deepseek_paper_wildchat1600_v1') / 'inputs/frozen_evaluation.json'
QWEN_RETEST = ROOT.with_name('qwen36_wildchat_retest_80_v1')
QWEN_ORIGINAL = ROOT.with_name('qwen36_wildchat_24g_v1')
SOURCES = tuple(Path(__file__).with_name(name) for name in
                ('wildchat1600_queue.py', 'wildchat1600_runtime.py', 'wildchat1600_quality.py'))
METHODS = dict(ours='我们的方法', finemoe='FineMoE', dali='DALI', fate='Fate',
               infinity='MoE-Infinity', mixtral='Mixtral Offloading')
MODELS = {'deepseek': ('DeepSeek-V2-Lite', MODEL_PATH, 13_000_000_000, 6, 26),
          'qwen': ('Qwen3.6-35B-A3B', qwen.MODEL_PATH, 24_000_000_000, 8, 39)}
ORDER = tuple((family, method) for family in MODELS for method in (*METHODS, 'accuracy'))
COUNT = 1600
OUTPUT_LIMIT = 256 << 20
START_RESERVE = 192 << 20


def budget(additional=0):
    limits = stream_budget(additional, root=ROOT, execution=EXECUTION)
    if limits['new_bytes'] + additional > OUTPUT_LIMIT:
        raise RuntimeError('The two-model experiment would exceed 256 MiB')
    return limits


def cohort():
    stream = read_json(DATA)['streams']['main']
    path = Path(stream['path'])
    if sha_file(path) != stream['rows_sha256']:
        raise ValueError('The frozen WildChat stream changed')
    with path.open(encoding='utf-8') as handle:
        rows = list(map(json.loads, handle))
    if (len(rows) != COUNT or sorted(Counter(row['category'] for row in rows).values()) != [200] * 8
            or any(len({r[key] for r in rows}) != COUNT for key in ('id', 'document_group'))
            or order_sha256([r['id'] for r in rows]) != stream['order_sha256']):
        raise ValueError('Expected the frozen eight-category 1,600-request order')
    if any(not 0 < len(r['input_ids']) <= 512 or not r['prompt'].strip() for r in rows):
        raise ValueError('The frozen input length or prompt field is invalid')
    return rows, stream


def directory(family, method):
    return ROOT / family / method


def reference(family, method):
    if method == 'accuracy':
        method = 'ours'
    if family == 'qwen':
        source = (QWEN_ORIGINAL if method in ('fate', 'mixtral') else QWEN_RETEST) / method
        return source / 'config.json', source / 'timing.json'
    if method == 'ours':
        source = deep.ROOT / deep.ARM
    elif method == 'dali':
        return dali.CONFIG, dali.PARENT / 'measurement.json'
    else:
        source = six.ROOT / {'infinity': 'moe_infinity', 'mixtral': 'mixtral_offloading'}.get(method, method)
    return source / 'config.json', source / 'measurement.json'


def configuration(family, method, rows, stream, *, verify_reference=False):
    path, proof_path = reference(family, method)
    base, proof = read_json(path), read_json(proof_path)
    if verify_reference:
        if not proof['passed'] or proof['binding'] != digest(base):
            raise ValueError(f'Invalid frozen runtime receipt for {family}/{method}')
        checked_outputs(path.parent, proof['files'])
    _, model, cap, top_k, last_layer = MODELS[family]
    frozen_cap = base.get('gpu_sample_bytes', base.get('device_bytes'))
    if frozen_cap != cap or base['max_new_tokens'] != 65:
        raise ValueError(f'The previous memory or generation settings differ for {family}/{method}')
    if family == 'deepseek' and method in ('ours', 'accuracy') and any(
            base[key] != value for key, value in deep.groups.configuration().items()):
        raise ValueError('The archived DeepSeek runtime must use the new eight groups')
    if family == 'qwen' and method in ('ours', 'accuracy') and base['groups'] != (
            [[0]] + [list(range(n, n + 3)) for n in range(1, 40, 3)]):
        raise ValueError('The archived Qwen runtime must use layer 0 plus triples')
    cfg = dict(base, family=family, method=method, requests=COUNT, request_ids=[r['id'] for r in rows],
               input_path=stream['path'], input_sha256=stream['rows_sha256'], order_sha256=stream['order_sha256'],
               gpu_sample_bytes=cap, max_new_tokens=65, top_k=top_k, last_layer=last_layer,
               model_directory=str(model), model_index_sha256=sha_file(model / 'model.safetensors.index.json'),
               reference_files={str(p): sha_file(p) for p in (path, proof_path)},
               queue_sources={p.name: sha_file(p) for p in SOURCES})
    if family == 'qwen':
        cfg.update(ids=cfg['request_ids'], evaluation_source=stream['path'], evaluation_sha256=stream['rows_sha256'])
    return cfg


def completed_rows(folder, expected, binding):
    paths = sorted((folder / 'requests').glob('[0-9][0-9][0-9][0-9].json'))
    if len(paths) > len(expected):
        raise ValueError(f'Too many request receipts in {folder}')
    result = []
    for i, (path, target) in enumerate(zip(paths, expected)):
        row = read_json(path)
        if (path.stem != f'{i:04d}' or row['index'] != i or row['binding'] != binding
                or row['id'] != target['id'] or row['source_input_sha256'] != target['input_ids_sha256']):
            raise ValueError(f'Noncontiguous or mismatched request receipt {path}')
        result.append(row)
    return result


def progress(family, method, phase, **details):
    atomic_json(ROOT / 'status.json', dict(family=family, method=method, phase=phase, at=now(), **details))


def launch():
    return deep.rebind(deep.launch, UNIT=UNIT, ENTRY=ENTRY)()


def run_stage(family, method, cfg):
    from . import gamma_async_guard, qwen36_wildchat_author as qwen_author

    folder = directory(family, method)
    tag = f'w1600-{family}-{method}'
    job = dict(stage=tag, arm=tag, policy='accuracy' if method == 'accuracy' else 'timing',
               family=family, method=method, round=0, binding=digest(cfg))
    stage = _derive(stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
        ('from .paper1600_run_control import MODEL_PATH', 'MODEL_PATH = model_path'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(progress, family, method),
        model_path=Path(cfg['model_directory']))
    if family == 'deepseek' and method in ('dali', 'infinity'):
        mounts = six.mounts('moe_infinity' if method == 'infinity' else method)
    elif method == 'accuracy' or (family == 'qwen' and method == 'infinity'):
        mounts = qwen_author.guarded('infinity', gamma_async_guard.build_gpu_command)
    else:
        mounts = nullcontext()
    with mounts:
        stage(tag, folder / 'measurement.json', None, gpu=True, job=job)


def accepted(family, method, rows):
    folder = directory(family, method)
    proof_path = folder / 'measurement.json'
    if not proof_path.exists():
        return None
    owner_path = ROOT / 'owners' / f'w1600-{family}-{method}.json'
    if not owner_path.exists():
        return None
    proof, owner = read_json(proof_path), read_json(owner_path)
    cfg = read_json(folder / 'config.json')
    if (not proof['passed'] or proof['requests'] != COUNT or proof['binding'] != digest(cfg)
            or owner['sha256'] != sha_file(proof_path) or not usable(Path(owner['attempt']), True)
            or proof['peak_sample_bytes'] > cfg['gpu_sample_bytes']):
        raise ValueError(f'The completed stage did not pass its release or budget checks: {folder}')
    checked_outputs(folder, proof['files'])
    result = completed_rows(folder, rows, proof['binding'])
    if len(result) != COUNT:
        raise ValueError(f'The completed stage is missing requests: {folder}')
    return result, proof


def summarize(rows, quality_rows):
    decode = fmean(r['decode_ms'] / r['decode_steps'] for r in rows if r['decode_steps'])
    samples = [r for r in quality_rows if r is not None]
    return dict(requests=len(rows), prefill_ms=fmean(r['prefill_ms'] for r in rows),
                decode_ms_per_token=decode, decode_tokens_per_second=1000 / decode,
                request_seconds=fmean(r['request_ms'] for r in rows) / 1000,
                generated_tokens=sum(r['decode_steps'] + 1 for r in rows),
                measured_segments=len({r['attempt'] for r in rows}),
                accuracy=(dict(valid_requests=len(samples), **{k: fmean(r[k] for r in samples)
                               for k in ('recall', 'exact', 'coverage')}) if samples else None))


def report(rows):
    output = ROOT / 'report'
    output.mkdir(exist_ok=True)
    methods = {}
    lines = ['# WildChat 1,600 题 · DeepSeek-V2-Lite 与 Qwen3.6', '',
             '两个模型使用相同的八类各 200 题，按已冻结的顺序运行。'
             '模型加载和排队另计，请求时间含各引擎对应的尾部排空。'
             '正式计时沿用各引擎的专家布局和数值路径。', '']
    for family, (label, _, cap, width, last) in MODELS.items():
        methods[family] = {}
        lines.extend((f'## {label} · {cap // 1_000_000_000} GB', '',
                      f'| 方法 | 题数 | Recall@{width} | 完整 Top-{width} | Prefill ms | Decode ms/Token | Decode Token/s | 请求秒 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'))
        ref = accepted(family, 'accuracy', rows)
        for method, name in METHODS.items():
            done = accepted(family, method, rows)
            if done is None:
                continue
            timed, proof = done
            quality = ([r['quality'] for r in timed] if method == 'ours' else
                       [r['scores'][method] for r in ref[0]] if ref is not None and method != 'mixtral' else [])
            metrics = summarize(timed, quality)
            metrics['peak_sample_bytes'] = proof['peak_sample_bytes']
            methods[family][method] = metrics
            score = metrics['accuracy']
            if score is None:
                text = '不适用 | 不适用' if method == 'mixtral' else '待评分 | 待评分'
            else:
                text = f"{score['recall']:.2f}% | {score['exact']:.2f}%"
            lines.append(f"| {name} | {metrics['requests']} | {text} | {metrics['prefill_ms']:.3f} | "
                         f"{metrics['decode_ms_per_token']:.3f} | {metrics['decode_tokens_per_second']:.2f} | "
                         f"{metrics['request_seconds']:.3f} |")
        lines.extend(('', f'准确率覆盖物理第 2–{last} 层，排除首个 Decode，按层和请求等权。', ''))
    lines.extend(('基线准确率由独立 BF16 路由运行评估预测核心。实际搬运候选可以更少。'
                  'Mixtral Offloading 只在真实路由确定后按需加载。'
                  'DeepSeek DALI 使用论文调度 INT4 版，Qwen DALI 使用已验证的 BF16 适配。', '',
                  '每段内部沿用各引擎的缓存生命周期。site 触发让出 GPU 后，已落盘请求保留，'
                  '下一题从新进程的初始缓存继续。逐题收据记录了所属运行段。', ''))
    atomic_json(output / 'metrics.json', dict(methods=methods, at=now()))
    temporary = output / 'summary.tmp'
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(output / 'summary.md')


def run():
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, stream = cohort()
        if not (ROOT / 'queue.json').exists():
            budget(START_RESERVE)
        configs = {(f, m): configuration(f, m, rows, stream, verify_reference=True) for f, m in ORDER}
        queue = dict(input=stream, requests_per_method=COUNT,
                     stages=[dict(family=f, method=m, binding=digest(configs[f, m])) for f, m in ORDER])
        path = ROOT / 'queue.json'
        if path.exists() and read_json(path) != queue:
            raise ValueError('The bound queue configuration changed')
        for family, method in ORDER:
            folder = directory(family, method)
            folder.mkdir(parents=True, exist_ok=True)
            path_cfg = folder / 'config.json'
            cfg = configs[family, method]
            if path_cfg.exists() and read_json(path_cfg) != cfg:
                raise ValueError(f'Cannot resume a different experiment in {folder}')
            if not path_cfg.exists():
                atomic_json(path_cfg, cfg)
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            saved = snapshot / source.name
            if not saved.exists():
                shutil.copyfile(source, saved)
            if sha_file(saved) != sha_file(source):
                raise ValueError('The queue source snapshot changed')
        atomic_json(path, queue)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        for family, method in ORDER:
            if accepted(family, method, rows) is not None:
                continue
            try:
                progress(family, method, 'waiting_for_gpu', total=COUNT)
                run_stage(family, method, configs[family, method])
                if accepted(family, method, rows) is None:
                    raise ValueError('The GPU stage returned without an accepted release receipt')
                report(rows)
            except BaseException as error:
                progress(family, method, 'interrupted', error=repr(error))
                raise
        report(rows)
        atomic_json(ROOT / 'complete.json', dict(passed=True, queue_sha256=sha_file(path),
                    report_sha256=sha_file(ROOT / 'report/metrics.json'), storage=budget(), at=now()))
        progress(None, None, 'complete', total_requests=12 * COUNT)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'engine', 'status', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action in ('worker', 'engine'):
        from . import wildchat1600_runtime as runtime

        getattr(runtime, args.action)(args.job)
    elif args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    elif args.action == 'audit':
        rows, stream = cohort()
        print(budget(START_RESERVE))
        for family, method in ORDER:
            cfg = configuration(family, method, rows, stream, verify_reference=True)
            print(family, method, cfg['gpu_sample_bytes'], digest(cfg))
    elif args.action == 'report':
        report(cohort()[0])
    else:
        status = ROOT / 'status.json'
        print(json.dumps(dict(active=read_json(status) if status.exists() else None,
            stages=[dict(family=f, method=m, rows=sum(1 for _ in (directory(f, m) / 'requests').glob('*.json')))
                    for f, m in ORDER]), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
