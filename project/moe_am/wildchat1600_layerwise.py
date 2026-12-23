"""Score independent one-layer forecasts on both frozen WildChat streams."""

from argparse import ArgumentParser
from contextlib import contextmanager
import csv
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
from statistics import fmean
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import wildchat1600_queue as original, wildchat1600_runtime as runtime
from . import wildchat_layerwise_replay as replay
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper1600_stream import BLOCK_SIZE
from .paper_wildchat_supervisor import budget as stream_budget
from .wildchat_predictor_accuracy import per_request


ENTRY = 'moe_am.wildchat1600_layerwise'
UNIT = 'moe-wildchat1600-layerwise-20261210-v2'
ROOT = original.ROOT.with_name('deepseek_qwen36_wildchat1600_layerwise_v2')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
BASE = original.ROOT
FAMILIES = tuple(original.MODELS)
METHOD = 'layerwise'
SOURCES = (*original.SOURCES, Path(__file__), Path(replay.__file__),
           *(Path(__file__).with_name(name) for name in (
               'deepseek_shifted_groups.py', 'grouped_fine_history.py', 'shifted_compact_history.py',
               'paper1600_checkpoint.py', 'qwen36_group_live.py', 'qwen36_group_accuracy.py',
               'qwen36_grouped_cpu.py', 'qwen36_wildchat_retest.py')))
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
launch = rebind(original.launch, UNIT=UNIT, ENTRY=ENTRY)
run_stage = _derive(original.run_stage, ((
    "policy='accuracy' if method == 'accuracy' else 'timing'", "policy='accuracy'",
),), ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget)


@contextmanager
def workspace():
    with patch.multiple(original, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget):
        yield


def prepare(rows):
    budget(32 << 20)
    src = EXECUTION / 'source'
    src.mkdir(parents=True, exist_ok=True)
    sources = {path.name: sha_file(path) for path in SOURCES}
    for path in SOURCES:
        copy = src / path.name
        if not copy.exists():
            shutil.copyfile(path, copy)
        if sha_file(copy) != sources[path.name]:
            raise ValueError(f'The layerwise source snapshot differs at {copy}')
    configs = {}
    for family in FAMILIES:
        base = BASE / family / 'ours'
        if original.accepted(family, 'ours', rows) is None:
            raise ValueError(f'The frozen {family} BF16 execution is required')
        cfg = read_json(base / 'config.json')
        first = 0 if family == 'qwen' else 1
        cfg.update(method=METHOD, score_mode='independent_one_layer', fixed_coarse=384, online_lru=64,
                   targets=list(range(first, cfg['last_layer'] + 1)), queue_sources=sources,
                   single_coarse_sha256=digest(cfg.get('predictor', cfg.get('history_ids'))))
        cfg['reference_files'].update({str(p): sha_file(p) for p in (base / 'config.json', base / 'measurement.json')})
        target = ROOT / family / METHOD / 'config.json'
        if target.exists():
            if read_json(target) != cfg:
                raise ValueError(f'The layerwise experiment configuration differs at {target}')
        else:
            atomic_json(target, cfg)
        configs[family] = cfg
    return configs


def recover(folder, expected, received, binding):
    journal = folder / 'checkpoint.json'
    if not journal.is_file():
        if received:
            raise ValueError('Published layerwise receipts are missing their fine-history checkpoint')
        return 0, None
    record = read_json(journal)
    end, tail = record['end'], record['receipts']
    start = end - len(tail)
    path = folder / 'checkpoints' / f'{end:04d}'
    if (record['binding'] != binding or not 0 <= start <= received <= end <= len(expected)
            or (end != len(expected) and end % BLOCK_SIZE) or not 1 <= len(tail) <= BLOCK_SIZE
            or sha_file(path / 'checkpoint.json') != record['state_sha256']):
        raise ValueError('Layerwise checkpoint and request positions differ')
    for index, row in enumerate(tail, start):
        if (row['binding'] != binding or row['index'] != index or row['id'] != expected[index]['id']
                or row['source_input_sha256'] != expected[index]['input_ids_sha256']):
            raise ValueError('Invalid layerwise checkpoint receipt')
        receipt = folder / 'requests' / f'{index:04d}.json'
        if index < received:
            if read_json(receipt) != row:
                raise ValueError('A layerwise receipt changed after its checkpoint')
        else:
            atomic_json(receipt, row)
    return end, path


class Requests(runtime.Requests):
    def __init__(self, job):
        super().__init__(job)
        self.guard()
        self.binding = job['binding']
        self.index, self.resume = recover(self.folder, self.rows, self.index, self.binding)
        self.pending = self.rows[self.index:]
        self.receipts = []

    def bind_replay(self, scorer):
        self.scorer = scorer
        if self.resume is not None:
            scorer.restore(self.resume, self.index)

    def save(self, item):
        self.guard()
        ref = read_json(BASE / self.family / 'ours' / 'requests' / f'{self.index:04d}.json')
        row = self.rows[self.index]
        model_input = item['input_ids_sha256'] if self.family == 'deepseek' else digest(item['input_ids'])
        native = item.get('native_ids_sha256', item.get('native_sha256'))
        fields = ('id', 'decode_steps', 'generated_ids', 'stop_reason')
        if (item['id'] != row['id'] or not native or native != ref['native_sha256']
                or model_input != ref['model_input_sha256'] or any(item[k] != ref[k] for k in fields)):
            raise ValueError(f'Native generation or route differs for {self.family} request {self.index + 1}')
        known = {entry['layer'] for entry in self.score['layers']}
        if known != (set(self.cfg['targets']) if item['decode_steps'] else set()):
            raise ValueError('Independent layer forecast did not cover the expected native targets')
        layers = [[r['layer'], int(r['first']), r['events'], r['hits'], r['exact'], r['missing']]
                  for r in self.score['layers']]
        receipt = dict(index=self.index, binding=self.binding, id=row['id'], category=row['category'],
                       attempt=self.job['attempt_nonce'], source_input_sha256=row['input_ids_sha256'],
                       decode_steps=item['decode_steps'], native_sha256=native, layers=layers,
                       quality=per_request(self.score, self.cfg['last_layer'], self.cfg['top_k']))
        self.receipts.append(receipt)
        self.index += 1
        if self.index % BLOCK_SIZE == 0 or self.index == len(self.rows):
            self.seal_block()
        if self.index == 1 or self.index % 10 == 0:
            original.progress(self.family, METHOD, 'scoring', observed=self.index,
                              completed=self.index - len(self.receipts), total=len(self.rows))
            print(f'{self.family} independent layers {self.index}/{len(self.rows)}', flush=True)

    def seal_block(self):
        path = self.folder / 'checkpoints' / f'{self.index:04d}'
        self.scorer.save(path, self.index, len(self.rows), budget)
        atomic_json(self.folder / 'checkpoint.json', dict(binding=self.binding, end=self.index,
                    state_sha256=sha_file(path / 'checkpoint.json'), receipts=self.receipts))
        for row in self.receipts:
            atomic_json(self.folder / 'requests' / f"{row['index']:04d}.json", row)
        self.receipts.clear()
        previous, self.resume = self.resume, path
        if previous is not None and previous != path:
            shutil.rmtree(previous)


deep_replay = _derive(runtime.deep_residual, (
    ('    from .wildchat1600_quality import ScoreProbe\n', ''),
    ('    probe = None\n\n    def observe(engine, row, maximum):\n'
     '        nonlocal probe\n'
     '        if probe is None:\n'
     '            probe = ScoreProbe(engine.model, \'deepseek\')\n'
     '            lifetime.callback(probe.close)\n'
     '        probe.begin()\n'
     '        item = measure(engine, row, maximum)\n'
     '        run.scores = probe.summarize(item[\'decode_steps\'], engine.native)',
     '    def observe(engine, row, maximum):\n'
     '        item = measure(engine, row, maximum)\n'
     '        run.score = run.scorer.score(engine, row, item["decode_steps"])'),
    ("measure=observe if run.method == 'accuracy' else measure", 'measure=observe'),
))


def deep_engine(run, lifetime):
    run.bind_replay(replay.DeepSeekReplay(run, budget))
    args = SimpleNamespace(config=run.path, output=run.attempt / 'formal',
                           model=Path(run.cfg['model_directory']), smoke=False, lease=run.job['lease_path'])
    deep_replay(run, args, lifetime)


qwen_engine = _derive(runtime.qwen_engine, (
    ("    method = 'ours' if run.method == 'accuracy' else run.method", "    method = 'ours'"),
    ('            scorer, bank, _, _ = scored', '            scorer, bank, single, single_bank = scored'),
    ("    atomic_json(run.attempt / 'setup.json', setup)", "    run.bind_replay(replay.QwenReplay(single, single_bank))\n"
     "    atomic_json(run.attempt / 'setup.json', setup)"),
    ('        run.save(result)', '        run.score = run.scorer.score(backend, row, result["decode_steps"])\n'
     '        run.save(result)'),
), replay=replay)


def execute(action, path):
    with workspace():
        if action == 'worker':
            rebind(runtime.worker, Requests=Requests)(path)
        else:
            rebind(runtime.engine, Requests=Requests, deep_engine=deep_engine, qwen_engine=qwen_engine)(path)


def summarize(rows, family):
    _, _, _, width, last = original.MODELS[family]
    common = [row['quality'] for row in rows if row['quality'] is not None]
    layers = []
    for layer in range(0 if family == 'qwen' else 1, last + 1):
        for cold in (0, 1):
            stats = [(n, h, e, m) for row in rows for l, first, n, h, e, m in row['layers']
                     if l == layer and first == cold]
            if stats:
                layers.append(dict(model=family, layer=layer, scope='first' if cold else 'main',
                                   valid_requests=len(stats), events=sum(s[0] for s in stats),
                                   recall=100 * fmean(h / (n * width) for n, h, _, _ in stats),
                                   exact=100 * fmean(e / n for n, _, e, _ in stats),
                                   coverage=100 * fmean(1 - m / n for n, _, _, m in stats)))
    summary = dict(requests=len(rows), valid_requests=len(common), events=sum(r['events'] for r in common),
                   **{k: fmean(r[k] for r in common) for k in ('recall', 'exact', 'coverage')})
    return summary, layers


def report(rows):
    lines = ['# WildChat 1600 题逐层独立预测准确率', '',
             '每个目标层独立选择历史记录。源输入为前一层真实的 attention 残差，'
             'Qwen 第 0 层以真实 embedding 为源。每个真实 Token 完成后提交 LRU64。', '',
             '| 模型 | 共同物理层 | 有效请求 | Recall@k | 完整 Top-k 命中率 |',
             '|---|---|---:|---:|---:|']
    all_layers, summary = [], {}
    with workspace():
        for family, (name, _, _, width, last) in original.MODELS.items():
            accepted = original.accepted(family, METHOD, rows)
            if accepted is None:
                continue
            scores, layers = summarize(accepted[0], family)
            summary[family] = scores
            all_layers.extend(layers)
            lines.append(f"| {name} | 2–{last} | {scores['valid_requests']}/{scores['requests']} | "
                         f"{scores['recall']:.4f}% @ {width} | {scores['exact']:.4f}% |")
    lines.extend(('', '主表排除首个 Decode，按层和请求等权。逐层表列出全覆盖层及首步统计，'
                      '每题生成和原生路由与原 BF16 运行逐题核对。', ''))
    target = ROOT / 'report'
    atomic_json(target / 'metrics.json', dict(models=summary, at=now()))
    if all_layers:
        with (target / 'by_layer.tmp').open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(all_layers[0]))
            writer.writeheader()
            writer.writerows(all_layers)
        (target / 'by_layer.tmp').replace(target / 'by_layer.csv')
    (target / 'summary.tmp').write_text('\n'.join(lines), encoding='utf-8')
    (target / 'summary.tmp').replace(target / 'summary.md')


def run():
    original.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, _ = original.cohort()
        configs = prepare(rows)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        for family in FAMILIES:
            with workspace():
                if original.accepted(family, METHOD, rows) is None:
                    original.progress(family, METHOD, 'waiting_for_gpu', total=len(rows))
                    try:
                        run_stage(family, METHOD, configs[family])
                    except BaseException as error:
                        original.progress(family, METHOD, 'interrupted', error=repr(error))
                        raise
                    if original.accepted(family, METHOD, rows) is None:
                        raise ValueError(f'Missing accepted {family} single-layer result')
            report(rows)
        report_files = ('metrics.json', 'by_layer.csv', 'summary.md')
        atomic_json(ROOT / 'complete.json', dict(passed=True, requests=2 * len(rows),
                    files={f'report/{name}': sha_file(ROOT / 'report' / name) for name in report_files}, at=now()))
        with workspace():
            original.progress(None, METHOD, 'complete', completed=2 * len(rows))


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
        report(original.cohort()[0])
    else:
        status = ROOT / 'status.json'
        print(dict(state=read_json(status) if status.exists() else None, committed={family: sum(
            1 for _ in (ROOT / family / METHOD / 'requests').glob('*.json')) for family in FAMILIES}))


if __name__ == '__main__':
    main()
