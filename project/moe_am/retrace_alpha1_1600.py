"""Compare full ReTrace correction with the two sealed WildChat runs."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile, disk_usage
from statistics import fmean
from time import sleep
from unittest.mock import patch
import fcntl
import shlex
import subprocess

from paper80_v2.resident import _derive

from . import dali_release_1600 as dali
from . import deepseek_token_cache_ablation as deep
from . import paper_wildchat_supervisor as storage
from . import wildchat1600_queue as queue, wildchat1600_runtime as live
from .cache_followup_queue import service_state
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_hyperparams import freeze, recover_completed


ENTRY = 'moe_am.retrace_alpha1_1600'
UNIT = 'moe-retrace-alpha1-wildchat1600-20261213-v1'
ROOT = queue.ROOT.with_name('deepseek_qwen36_retrace_alpha1_1600_v1')
EXECUTION = queue.EXECUTION.with_name(ROOT.name)
REFERENCES = {'deepseek': deep.ROOT / 'deepseek/probability', 'qwen': queue.ROOT / 'qwen/ours'}
DISK_RESERVE = 19 << 30
OUTPUT_LIMIT = 128 << 20
NATIVE_FIELDS = ('id', 'decode_steps', 'model_input_sha256', 'native_sha256', 'generated_ids', 'stop_reason')
SRC = Path(__file__).parent
SOURCES = sorted(set((*deep.SOURCES, Path(__file__), *(SRC / name for name in (
    'qwen36_group_accuracy.py', 'qwen36_group_live.py', 'qwen36_wildchat_retest.py',
    'qwen36_wildchat_native.py', 'cache_followup_queue.py',
)))), key=lambda p: p.name)

storage_budget = _derive(storage.budget, (('20 GiB free disk reserve', '19 GiB free disk reserve'),),
                         FREE_RESERVE=DISK_RESERVE)
launch = rebind(queue.launch, ENTRY=ENTRY, UNIT=UNIT)
progress = rebind(queue.progress, ROOT=ROOT)


def budget(additional=0):
    usage = storage_budget(additional, root=ROOT, execution=EXECUTION)
    if usage['new_bytes'] + additional > OUTPUT_LIMIT:
        raise RuntimeError('The alpha=1 run would exceed 128 MiB')
    return dict(usage, disk_reserve_bytes=DISK_RESERVE)


def workspace():
    return patch.multiple(queue, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION,
                          budget=budget, progress=progress)


def accepted_reference(family, rows):
    source = REFERENCES[family]
    with patch.object(queue, 'ROOT', source.parents[1]):
        accepted = queue.accepted(family, source.name, rows)
    if accepted is None:
        raise ValueError(f'Missing the sealed 1,600-request {family} reference')
    return accepted


def case_config(family, rows, stream):
    accepted_reference(family, rows)
    source = REFERENCES[family]
    original = read_json(source / 'config.json')
    if (original['input_sha256'] != stream['rows_sha256']
            or original['gpu_sample_bytes'] != queue.MODELS[family][2]):
        raise ValueError('The archived input or GPU budget changed')
    if family == 'deepseek':
        if (not original['history_enabled'] or not original['probability_eviction']
                or original['token_local_weights'] or original['expert_slots'] != 428):
            raise ValueError('Expected the complete DeepSeek expert-cache arm')
        names = ('config.json', 'measurement.json', 'smoke.json')
    else:
        if original['scale'] != .5:
            raise ValueError('Expected the sealed fixed-0.5 Qwen run')
        names = ('config.json', 'measurement.json')
    bindings = {str(source / name): sha_file(source / name) for name in names}
    return dict(original, scale=1., disk_reserve_bytes=DISK_RESERVE,
                reference_files={**original['reference_files'], **bindings},
                queue_sources={p.name: sha_file(p) for p in SOURCES})


def check_receipt_space(config):
    if config['disk_reserve_bytes'] != DISK_RESERVE:
        raise ValueError('The saved disk reserve differs from this run')
    if disk_usage(ROOT.parent).free < DISK_RESERVE + (1 << 20):
        raise RuntimeError('19 GiB free disk reserve would be violated')


def verify_native(actual, reference):
    if not actual['native_sha256'] or any(actual[k] != reference[k] for k in NATIVE_FIELDS):
        raise ValueError(f"Alpha=1 changed generation or native routing for {reference['id']}")


class DeepRequests(deep.Requests):
    def reference(self, index):
        return read_json(REFERENCES['deepseek'] / 'requests' / f'{index:04d}.json')

    save = _derive(deep.prior.Requests.save, ((
        '    if shutil.disk_usage(ROOT).free < (20 << 30) + (1 << 20):\n'
        "        raise RuntimeError('20 GiB free disk reserve would be violated')",
        '    check_receipt_space(self.cfg)',
    ),), check_receipt_space=check_receipt_space)


class QwenRequests(live.Requests):
    def check(self, values):
        previous = REFERENCES['qwen'] / 'requests' / f'{self.index:04d}.json'
        verify_native(values, read_json(previous))
        check_receipt_space(self.cfg)

    save = _derive(live.Requests.save, ((
        '    if disk_usage(queue.ROOT.parent).free < (20 << 30) + (1 << 20):\n'
        "        raise RuntimeError('20 GiB free disk reserve would be violated')",
        '    self.check(values)',
    ),))


deep_smoke = _derive(deep.runtime.baseline.smoke, (
    ("read_json(run.folder.with_name('demand') / 'smoke.json')", "read_json(REFERENCE / 'smoke.json')"),
    ("    if run.method == 'probability':\n"
     "        reference = read_json(run.folder.with_name('history') / 'smoke.json')\n"
     "        if [r['forecast_sha256'] for r in reference] != [r['forecast_sha256'] for r in observed]:\n"
     "            raise ValueError('Probability eviction changed the history forecast')\n", ''),
), REFERENCE=REFERENCES['deepseek'])


def deep_engine(run, lifetime):
    from . import deepseek_shifted_groups as shifted

    original = shifted.predictor_for

    def predictor_for(reference):
        predictor = original(reference)
        predictor.rules = None
        return predictor

    lifetime.enter_context(patch.object(shifted, 'predictor_for', predictor_for))
    rebind(deep.runtime.run_engine, smoke=deep_smoke)(run, lifetime, budget)


def qwen_engine(run, lifetime):
    from .qwen36_group_live import LivePrediction

    forecast = rebind(LivePrediction.forecast, SCALE=1.)
    lifetime.enter_context(patch.object(LivePrediction, 'forecast', forecast))
    live.qwen_engine(run, lifetime)


def execute(action, path):
    family = read_json(path)['family']
    requests = {'deepseek': DeepRequests, 'qwen': QwenRequests}[family]
    with workspace():
        rebind(getattr(live, action), Requests=requests, deep_engine=deep_engine, qwen_engine=qwen_engine)(path)


def wait_for_dali():
    while service_state(dali.UNIT)['ActiveState'] not in ('inactive', 'failed'):
        sleep(30)
    if (dali.EXECUTION / 'gpu_inflight_or_unknown.json').exists():
        raise RuntimeError('The preceding DALI worker has no confirmed GPU release')


def stage(family, cfg):
    method = cfg['method']
    label = f'w1600-{family}-{method}'
    folder = ROOT / family / method
    runner = _derive(queue.stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
        ('from .paper1600_run_control import MODEL_PATH', 'MODEL_PATH = model_path'),
        ("if done['passed'] is not True or not usable(path,gpu):",
         "if not usable(path,gpu) or (done['passed'] is not True and not recover(path,job,proof)):"),
        ("                raise RuntimeError(f'{label}: scientific result saved but platform revoked before clean exit; inspect {path}')",
         '                return accept(path)'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, model_path=Path(cfg['model_directory']),
        publish=lambda phase, **details: progress(family, method, phase, **details),
        recover=rebind(recover_completed, TIMING_REQUESTS=queue.COUNT))
    job = dict(stage=label, arm=label, policy='timing', round=0, family=family,
               method=method, binding=digest(cfg))
    progress(family, method, 'waiting_for_gpu', total=queue.COUNT)
    runner(label, folder / 'measurement.json', None, gpu=True, job=job)


def quality(family, row):
    return row if family == 'deepseek' else row['quality'] or {}


def metrics(family, rows, proof):
    score = [quality(family, row) for row in rows]
    return dict(requests=len(rows), peak_sample_bytes=proof['peak_sample_bytes'],
                segments=len({row['attempt'] for row in rows}),
                recall=fmean(q['recall'] for q in score if q.get('recall') is not None),
                exact=fmean(q['exact'] for q in score if q.get('exact') is not None),
                decode_ms_per_token=fmean(row['decode_ms'] / row['decode_steps']
                                         for row in rows if row['decode_steps']),
                prefill_ms=fmean(row['prefill_ms'] for row in rows),
                request_ms=fmean(row['request_ms'] for row in rows))


def report(rows):
    from .paper1600_report import paired_system

    results = {}
    lines = ['# ReTrace 固定全量历史修正对照', '',
             '每个模型使用原 WildChat 1600 题及请求顺序。与已封存的原系数运行逐题配对。'
             'DeepSeek 保留 13 GB、428 槽和提前一层的八组预测，Qwen 保留 24 GB 与第 0 层独立及十三个三层组。', '',
             'DeepSeek 的准确率覆盖物理层 1–26，Qwen 覆盖 2–39。主统计排除首个 decode。'
             '只提交已核对输入、生成、停止原因及原生路由的请求。', '',
             '| 模型 | 设置 | 题数 | Recall@K | 完整 Top-K 命中率 | Prefill ms | Decode ms/Token | 完整请求秒 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']

    def comparable(family, records):
        return [dict(row, request_id=row['id'], recall=quality(family, row).get('recall'),
                     exact=quality(family, row).get('exact')) for row in records]

    for family, source in REFERENCES.items():
        with workspace():
            actual = queue.accepted(family, source.name, rows)
        if actual is None:
            continue
        before, after = accepted_reference(family, rows), actual
        for new, old in zip(after[0], before[0], strict=True):
            verify_native(new, old)
        left, right = comparable(family, before[0]), comparable(family, after[0])
        pair = {key: paired_system(left, right, key, block_size=40) for key in (
            'recall', 'exact', 'prefill_ms', 'decode_ms_per_token', 'request_ms')}
        reference, fixed = metrics(family, *before), metrics(family, *after)
        results[family] = dict(reference=reference, alpha1=fixed, paired_delta=pair)
        label, _, _, top_k, _ = queue.MODELS[family]
        original = '按组首相似度缩放' if family == 'deepseek' else '固定 α=0.5'
        for name, m in ((original, reference), ('固定 α=1', fixed)):
            lines.append(f"| {label} | {name} | {m['requests']} | {m['recall']:.2f}% @{top_k} | "
                         f"{m['exact']:.2f}% | {m['prefill_ms']:.3f} | {m['decode_ms_per_token']:.3f} | "
                         f"{m['request_ms']/1000:.3f} |")
    lines += ['', '差值为固定 α=1 减原系数。两版分开计时，按类别内连续 40 题进行 2,000 次配对重采样。', '',
              '| 模型 | Recall 差值，百分点及 95% 区间 | Decode 差值，ms/Token 及 95% 区间 |',
              '|---|---:|---:|']
    for family, values in results.items():
        r, t = (values['paired_delta'][key] for key in ('recall', 'decode_ms_per_token'))
        lines.append(f"| {queue.MODELS[family][0]} | {r['difference']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | "
                     f"{t['difference']:+.3f} [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] |")
    out = ROOT / 'report'
    atomic_json(out / 'metrics.json', dict(models=results, at=now()))
    tmp = out / 'summary.tmp'
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(out / 'summary.md')
    return results


def run():
    queue.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (seal := ROOT / 'complete.json').is_file():
            queue.checked_outputs(ROOT, read_json(seal)['files'])
            return
        budget(32 << 20)
        rows, stream = queue.cohort()
        configs = {family: case_config(family, rows, stream) for family in REFERENCES}
        for family, cfg in configs.items():
            freeze(ROOT / family / cfg['method'] / 'config.json', cfg)
        freeze(ROOT / 'schedule.json', dict(requests_per_model=queue.COUNT, alpha=1.,
            disk_reserve_bytes=DISK_RESERVE, upstream_unit=dali.UNIT,
            stages=[dict(family=f, method=c['method'], binding=digest(c)) for f, c in configs.items()]))
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            target = snapshot / source.name
            if not target.exists():
                copyfile(source, target)
        queue.checked_outputs(snapshot, configs['deepseek']['queue_sources'])
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        progress(None, None, 'waiting_for_dali', upstream_unit=dali.UNIT, total=2*queue.COUNT)
        wait_for_dali()
        for family, cfg in configs.items():
            with workspace():
                if queue.accepted(family, cfg['method'], rows) is None:
                    stage(family, cfg)
                if queue.accepted(family, cfg['method'], rows) is None:
                    raise ValueError(f'Missing the completed {family} measurement')
            results = report(rows)
        if set(results) != set(REFERENCES):
            raise ValueError('Both paired model reports are required')
        files = ['schedule.json', 'REPRODUCE.txt', 'report/metrics.json', 'report/summary.md']
        for family, cfg in configs.items():
            method = cfg['method']
            files.extend((f'{family}/{method}/config.json', f'{family}/{method}/measurement.json',
                          f'owners/w1600-{family}-{method}.json'))
        atomic_json(seal, dict(passed=True, requests=2*queue.COUNT, at=now(), storage=budget(),
                               files={name: sha_file(ROOT / name) for name in files}))
        progress(None, None, 'complete', completed=2*queue.COUNT)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'engine', 'status', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        try:
            run()
        except Exception as error:
            progress(None, None, 'interrupted', error=repr(error))
            raise
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    elif args.action == 'audit':
        rows, stream = queue.cohort()
        for family in REFERENCES:
            cfg = case_config(family, rows, stream)
            queue.checked_outputs(Path('/'), {path.lstrip('/'): sha for path, sha in cfg['reference_files'].items()})
            print(family, cfg['requests'], cfg['scale'], cfg['gpu_sample_bytes'], digest(cfg))
        print(budget(32 << 20))
    elif args.action == 'report':
        report(queue.cohort()[0])
    else:
        print(dict(state=read_json(ROOT / 'status.json') if (ROOT / 'status.json').is_file() else None,
                   completed={family: sum(1 for _ in (ROOT / family / source.name / 'requests').glob('*.json'))
                              for family, source in REFERENCES.items()}))


if __name__ == '__main__':
    main()
