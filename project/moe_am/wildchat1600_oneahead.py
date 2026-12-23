"""Insert the proven one-layer group trigger after DeepSeek Fate in the WildChat queue."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import fcntl
import json
import shlex
import shutil
import subprocess

from . import deepseek_oneahead_groups_80 as short
from . import wildchat1600_queue as queue
from . import wildchat1600_resume as resume
from . import wildchat1600_runtime as runtime
from .common import atomic_json, digest, now, read_json, sha_file


ENTRY = 'moe_am.wildchat1600_oneahead'
UNIT = 'moe-wildchat1600-two-models-v4'
ORIGINAL = queue.ROOT
ROOT = ORIGINAL.with_name('deepseek_wildchat1600_oneahead_groups_428_v1')
EXECUTION = queue.EXECUTION.with_name(ROOT.name)
FATE = ('deepseek', 'fate')
OURS = ('deepseek', 'ours')
NATIVE_FIELDS = ('id', 'decode_steps', 'generated_ids', 'stop_reason')

rebind = queue.deep.rebind
launch = rebind(queue.launch, UNIT=UNIT, ENTRY=ENTRY)
budget = rebind(queue.budget, ROOT=ROOT, EXECUTION=EXECUTION)
original_progress = rebind(queue.progress, ROOT=ORIGINAL)
original_stage = rebind(queue.run_stage, ENTRY=resume.ENTRY)


def configuration(rows, stream):
    old_path = ORIGINAL / 'deepseek/ours/config.json'
    old = read_json(old_path)
    if queue.accepted(*OURS, rows) is None or old != queue.configuration(*OURS, rows, stream):
        raise ValueError('The accepted 1,600-request DeepSeek reference is required')
    settings, cohort = short.configurations()
    short_cfg = settings[short.ARM]
    short.checked_rows(short.ARM, short_cfg, cohort)
    short_arm = short.ROOT / short.ARM
    if short_cfg != read_json(short_arm / 'config.json'):
        raise ValueError('The one-layer setup differs from the verified 80-request run')
    changes = ('groups', 'reference_attempt', 'source_sha256')
    cohort_fields = {'input_path', 'input_sha256', 'request_ids', 'requests'}
    if any(old[key] != value for key, value in short_cfg.items()
           if key not in cohort_fields and key not in changes):
        raise ValueError('The reference and variant must share the same runtime settings')
    references = (old_path, old_path.with_name('measurement.json'), short_arm / 'config.json',
                  short_arm / 'measurement.json', short.ROOT / 'complete.json')
    sources = (*queue.SOURCES, Path(__file__), Path(short.__file__))
    return dict(old, **{key: short_cfg[key] for key in changes},
                reference_files={str(p): sha_file(p) for p in references},
                queue_sources={p.name: sha_file(p) for p in sources})


def fate_checkpoint(rows, stream):
    folder = ORIGINAL / 'deepseek/fate'
    cfg = queue.configuration(*FATE, rows, stream, verify_reference=True)
    bound = next(stage['binding'] for stage in read_json(ORIGINAL / 'queue.json')['stages']
                 if (stage['family'], stage['method']) == FATE)
    if cfg != read_json(folder / 'config.json') or bound != digest(cfg):
        raise ValueError('The archived Fate configuration changed')
    pause = read_json(ORIGINAL / 'pause.json')
    attempt = Path(pause['attempt'])
    release, terminal = (read_json(attempt / name) for name in ('release.json', 'terminal.json'))
    if ((pause['family'], pause['method']) != FATE or not release['released']
            or not release['gpu_release']['verified'] or terminal['Running'] or terminal['Pid'] != 0
            or pause['release_sha256'] != sha_file(attempt / 'release.json')):
        raise ValueError('The paused Fate worker has no confirmed GPU release')
    count = len(queue.completed_rows(folder, rows, bound))
    if count < pause['completed']:
        raise ValueError('A previously committed Fate request is missing')
    return cfg, count


def prepare(cfg, fate_cfg):
    budget(32 << 20)
    folder = ROOT / 'deepseek/ours'
    folder.mkdir(parents=True, exist_ok=True)
    files = {folder / 'config.json': cfg, ROOT / 'schedule.json': dict(
        previous_queue=str(ORIGINAL / 'queue.json'), requests=queue.COUNT,
        first='deepseek/fate', first_binding=digest(fate_cfg),
        next='deepseek/ours_oneahead', next_binding=digest(cfg),
        then='remaining_original_queue', source_layers=[g['source'] for g in cfg['groups']],
        unit=UNIT)}
    for path, expected in files.items():
        if path.exists() and read_json(path) != expected:
            raise ValueError(f'Cannot resume a changed schedule or configuration at {path}')
        if not path.exists():
            atomic_json(path, expected)
    snapshot = EXECUTION / 'source'
    snapshot.mkdir(parents=True, exist_ok=True)
    for name, expected in cfg['queue_sources'].items():
        saved = snapshot / name
        if not saved.exists():
            shutil.copyfile(Path(__file__).with_name(name), saved)
        if sha_file(saved) != expected:
            raise ValueError(f'The source snapshot changed at {saved}')
    (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')


def progress(_family, _method, phase, **details):
    atomic_json(ROOT / 'status.json', dict(family='deepseek', method='ours_oneahead',
                phase=phase, at=now(), **details))
    original_progress('deepseek', 'ours_oneahead', phase, **details)


def workspace():
    return patch.multiple(queue, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY,
                          budget=budget, progress=progress)


class VerifiedRequests(runtime.Requests):
    def save(self, item):
        path = ORIGINAL / 'deepseek/ours/requests' / f'{self.index:04d}.json'
        old = read_json(path)
        native = item.get('native_ids_sha256')
        if (not native or native != old['native_sha256']
                or any(item[key] != old[key] for key in NATIVE_FIELDS)):
            raise ValueError(f'Generation or native routing changed at {path.name}')
        super().save(item)


def execute(action, job):
    with (workspace(), patch.object(runtime, 'Requests', VerifiedRequests),
          patch.multiple(queue.deep, engine=short.engine, restore_binary=short.restore_binary)):
        getattr(runtime, action)(job)


def report(rows, accepted):
    previous = queue.accepted(*OURS, rows)
    results = {}
    for key, (requests, proof) in (('lead_two', previous), ('lead_one', accepted)):
        results[key] = dict(queue.summarize(requests, [r['quality'] for r in requests]),
                            peak_sample_bytes=proof['peak_sample_bytes'])
    output = ROOT / 'report'
    output.mkdir(exist_ok=True)
    metrics = output / 'metrics.json'
    atomic_json(metrics, dict(methods=results, paired_native_agreement=len(accepted[0])))
    lines = ['# DeepSeek-V2-Lite · WildChat 1,600 题 · 八组预测触发距离', '',
             '同一批题、同一请求顺序、13 GB 显存采样目标和 428 个专家槽。组目标、历史库、'
             '预取配额和 Prefill 路径沿用已验证的设置。首组均在第 0 层触发。', '',
             '| 触发方式 | Recall@6 | 完整 Top-6 | Prefill ms | Decode ms/Token | Decode Token/s | 请求秒 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key, label in (('lead_two', '其余组提前两层'), ('lead_one', '各组提前一层')):
        row = results[key]
        quality = row['accuracy']
        lines.append(f"| {label} | {quality['recall']:.2f}% | {quality['exact']:.2f}% | "
                     f"{row['prefill_ms']:.3f} | {row['decode_ms_per_token']:.3f} | "
                     f"{row['decode_tokens_per_second']:.2f} | {row['request_seconds']:.3f} |")
    lines.extend(('', '准确率覆盖物理第 2–26 层，排除首个 Decode。各请求等权。'
                  '完整请求时间含尾部排空。各版运行一轮，逐题生成、停止原因及原生路由一致。', ''))
    summary = output / 'summary.md'
    temporary = summary.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(summary)
    files = (metrics, summary, ROOT / 'schedule.json', ROOT / 'REPRODUCE.txt',
             ROOT / 'deepseek/ours/config.json', ROOT / 'deepseek/ours/measurement.json',
             ROOT / 'owners/w1600-deepseek-ours.json')
    atomic_json(ROOT / 'complete.json', dict(passed=True, requests=len(rows),
                files={str(p.relative_to(ROOT)): sha_file(p) for p in files}, storage=budget(), at=now()))


def run():
    queue.require_controller_limits()
    with (queue.EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, stream = queue.cohort()
        fate_cfg, count = fate_checkpoint(rows, stream)
        cfg = configuration(rows, stream)
        prepare(cfg, fate_cfg)
        if queue.accepted(*FATE, rows) is None:
            queue.progress(*FATE, 'waiting_for_gpu', completed=count, total=queue.COUNT)
            try:
                original_stage(*FATE, fate_cfg)
                if queue.accepted(*FATE, rows) is None:
                    raise ValueError('Fate did not return an accepted release receipt')
                queue.report(rows)
            except BaseException as error:
                queue.progress(*FATE, 'interrupted', error=repr(error))
                raise
        try:
            with workspace():
                complete = queue.accepted(*OURS, rows)
                if complete is None:
                    progress(*OURS, 'waiting_for_gpu', total=queue.COUNT)
                    queue.run_stage(*OURS, cfg)
                    complete = queue.accepted(*OURS, rows)
                    if complete is None:
                        raise ValueError('The one-layer run did not return an accepted release receipt')
            seal = ROOT / 'complete.json'
            if seal.is_file():
                queue.checked_outputs(ROOT, read_json(seal)['files'])
            else:
                report(rows, complete)
            progress(*OURS, 'complete', completed=queue.COUNT, total=queue.COUNT)
        except BaseException as error:
            progress(*OURS, 'interrupted', error=repr(error))
            raise
    rebind(queue.run, run_stage=original_stage, launch=resume.launch)()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'engine', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    elif args.action == 'audit':
        rows, stream = queue.cohort()
        _, count = fate_checkpoint(rows, stream)
        cfg = configuration(rows, stream)
        print(json.dumps(dict(fate_completed=count, oneahead_binding=digest(cfg),
              sources=[g['source'] for g in cfg['groups']], storage=budget(32 << 20))))
    else:
        paths = (ORIGINAL / 'status.json', ROOT / 'status.json', ROOT / 'schedule.json')
        print(json.dumps({str(p): read_json(p) for p in paths if p.is_file()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
