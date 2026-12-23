"""Isolate fine-history key construction in the accepted 13 GB path."""

import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import shlex
import shutil
from statistics import fmean
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g as original
from . import fine_history_keys as keys
from . import fine_history_keys_test as tests
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file


ROOT = original.ROOT.with_name('deepseek_fine_keys_13g_v1')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
BUILD = EXECUTION/'native'
ENTRY = 'moe_am.deepseek_fine_keys_13g'
UNIT = 'moe-deepseek-fine-keys-13g-20261128-v1'
SOURCES = (Path(__file__), Path(keys.__file__), Path(tests.__file__), keys.SOURCE)
METHODS = ('demand', 'ours', 'fine_keys')
PREDICTORS = METHODS[1:]
ORDERS = (METHODS, METHODS[::-1])
LABELS = dict(demand='按需 LRU', ours='原建键', fine_keys='精简建键')
accepted = original.accepted
comparison = original.comparison
budget = _derive(original.accepted.previous.existing.balance.previous.previous.budget, (),
                 ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(original.accepted.previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    from .history_bank_capacity import cohorts

    folder = original.ROOT
    previous = read_json(folder/'config.json')
    seal, measured = (read_json(folder/f'{name}.json') for name in ('complete', 'measurement'))
    owner = read_json(folder/'owners/deepseek13g.json')
    if (previous != original.configuration() or not seal['passed'] or not measured['passed']
            or not usable(Path(owner['attempt']), True) or measured['binding'] != digest(previous)
            or owner['sha256'] != sha_file(folder/'measurement.json')
            or seal['measurement_sha256'] != owner['sha256']):
        raise ValueError('The accepted 13 GB reference changed')
    checked_outputs(folder, seal['files'])
    checked_outputs(folder, measured['files'])
    development = {}
    for row in cohorts()['development']:
        development.setdefault(row['category'], row['id'])
    if len(development) != 8:
        raise ValueError('Expected eight WildChat categories for CPU equivalence')
    plan = accepted.RequestLayout(previous['prefetch_caps'])
    sources = (*SOURCES, Path(__file__).with_name('history_bitwidth_kernel.cpp'))
    return dict(previous, methods=list(METHODS), orders=list(map(list, ORDERS)),
                sources={**previous['sources'], **{p.name: sha_file(p) for p in sources}},
                cpu_ids=list(development.values()), targets_changed=list(keys.non_heads(plan)),
                max_speculative_inflight=1, reference_13g_sha256=owner['sha256'],
                report_notes=['仅合并非组头建键调用。组头键、全行准入和库内字节逐位保留。'])


def trial_loader(plan):
    return keys.loader_for({'fixed': accepted.BankLayout([8]*25)}, plan, keys.load(BUILD))


def cpu_worker():
    import torch

    from .paper1600_run_control import MODEL_PATH

    cfg = read_json(ROOT/'config.json')
    checked_outputs(Path(__file__).parent, cfg['sources'])
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError('Run the CPU contract in the fixed image without CUDA')
    budget(24 << 20)
    if not (BUILD/'build.json').is_file():
        keys.build(BUILD)
    plan = accepted.RequestLayout(cfg['prefetch_caps'])
    tests.run(cfg, ROOT, Path(MODEL_PATH), trial_loader(plan), lambda: None, budget)


def measure(method, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke):
    pool, capture = buffers
    if not hasattr(pool, 'early_history_types'):
        _, base = keys.reuse.capture_types(capture, predictor.plan)

        class NativeKeysCapture(base):
            request_type = keys.FineKeyRequest

        pool.early_history_types = {'reuse': base}
        pool.fine_keys_capture = NativeKeysCapture
    selected = pool.fine_keys_capture if method == 'fine_keys' else pool.early_history_types['reuse']
    with patch.dict(pool.early_history_types, reuse=selected):
        result = accepted.measure(ctx, components, record, metadata, maximum=maximum,
                                  buffers=buffers, predictor=predictor, smoke=smoke, diagnose=False)
    if (type(ctx.last_gpu_actor.request) is keys.FineKeyRequest) != (method == 'fine_keys'):
        raise ValueError('The wrong fine-history implementation was timed')
    return result


def summarize(row, result, method, predictor):
    item = original.summarize(row, result, 'demand' if method == 'demand' else 'ours', predictor)
    if method != 'demand':
        steps = item['decode_steps']
        history = result['_early_history']
        item.update(history_cpu_ms=result['queue']['history_commit_ns']/steps/1e6,
                    projection_delta_ms=history['projection']['delta_ns']/steps/1e6,
                    steps_committed=history['steps_committed'],
                    layer2_cpu_lead_ms=fmean((e['gate_pre_cpu_ns'] - e['id_ready_cpu_ns'])/1e6
                                             for e in history['layer2']))
    return item


worker = _derive(original.worker, (
    ("loader = mixed.make_loader({'fixed': accepted.BankLayout([8]*len(TARGETS))})",
     "loader = trial_loader(accepted.RequestLayout(cfg['prefetch_caps']))"),
    ("            ctx.fate_gate = ScoredFateGate({l: ctx.modules[l][2].gate.weight.detach().to('cpu', torch.float32)\n"
     "                                           for l in range(1, 27)})\n", ""),
    ("\n                if method == 'ours':", "\n                if method in PREDICTORS:"),
    ("                elif method != 'demand':\n"
     "                    prepared = paper_baselines_live.prepare(ctx, method)\n"
     "                    if prepared.targets != TARGETS:\n"
     "                        raise ValueError('The baseline target layers differ from the common grid')\n", ""),
    ("                    elif method == 'ours':\n"
     "                        result = accepted.measure(ctx, components, records[rid], metadata[rid], maximum=maximum,\n"
     "                                                  buffers=(pool, capture), predictor=predictor, smoke=smoke, diagnose=False)\n"
     "                    else:\n"
     "                        result = measure_baseline(ctx, components, records[rid], metadata[rid], method, prepared,\n"
     "                                                  maximum=maximum)",
     "                    else:\n"
     "                        result = measure(method, ctx, components, records[rid], metadata[rid], maximum=maximum,\n"
     "                                         buffers=(pool, capture), predictor=predictor, smoke=smoke)"),
    ("\n                    if method == 'ours':", "\n                    if method in PREDICTORS:"),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, PREDICTORS=PREDICTORS,
   trial_loader=trial_loader, measure=measure, summarize=summarize)


FIELDS = (*comparison.FIELDS, 'history_cpu_ms', 'projection_delta_ms', 'layer2_release_to_id_ms',
          'layer2_cpu_lead_ms')


def report(cfg):
    cpu = read_json(ROOT/'cpu_contract.json')
    proof = read_json(ROOT/'measurement.json')
    for receipt in (cpu, proof):
        if not receipt['passed'] or receipt['binding'] != digest(cfg):
            raise ValueError('The fine-key test is incomplete')
        checked_outputs(ROOT, receipt['files'])
    if proof['requests'] != len(ORDERS)*len(METHODS)*len(cfg['ids']) or cpu['cuda_initialized']:
        raise ValueError('Unexpected test scope')

    samples, rows, layers = defaultdict(list), [], []
    groups = {}
    checked_forecasts = 0
    cohorts = [('smoke', cfg['smoke_ids'])] + [(f'timing/{i}', cfg['ids']) for i in range(len(ORDERS))]
    for phase, ids in cohorts:
        for i, rid in enumerate(ids):
            data = {arm: read_json(ROOT/phase/arm/f'{i:03d}.json') for arm in METHODS}
            old, new = (data[m] for m in PREDICTORS)
            strictly_equal = ('forecast_sha256', 'history_sha256', 'match_sha256', 'layers',
                              'steps_committed', 'recall', 'exact')
            if old['id'] != rid or any(old[name] != new[name] for name in strictly_equal):
                raise ValueError(f'Prediction or fine history differs in {phase} for {rid}')
            for obs in data.values():
                comparison.verify_native(obs, data['demand'])
            if phase == 'smoke':
                continue
            checked_forecasts += 25*old['decode_steps']
            groups[rid] = old['category']
            for method, result in data.items():
                row = dict(id=rid, round=int(phase[-1])+1, method=method, category=groups[rid],
                           decode_steps=result['decode_steps'], **{k: result.get(k) for k in FIELDS})
                rows.append(row)
                samples[method, rid].append(row)
                layers.extend(dict(id=rid, round=row['round'], method=method, **layer)
                              for layer in result.get('layers', ()))

    def average(values):
        real = [v for v in values if v is not None]
        return fmean(real) if real else None

    averaged = {k: {field: average(n[field] for n in observations) for field in FIELDS}
                for k, observations in samples.items()}
    totals = {m: {f: average(averaged[m, rid][f] for rid in cfg['ids']) for f in FIELDS} for m in METHODS}
    effects = {base: {f: comparison.interval([(groups[rid], averaged['fine_keys', rid][f]-averaged[base, rid][f])
                for rid in cfg['ids'] if averaged[base, rid][f] is not None
                and averaged['fine_keys', rid][f] is not None]) for f in FIELDS} for base in METHODS[:2]}
    out = ROOT/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'by_request.csv', rows)
    write_csv(out/'by_layer.csv', layers)
    write_csv(out/'summary.csv', [dict(method=m, **totals[m]) for m in METHODS])
    atomic_json(out/'summary.json', dict(means=totals, fine_keys_minus=effects,
        forecasts_checked=checked_forecasts, gpu_peak_sample_bytes=proof['peak_sample_bytes'], cpu=cpu['totals']))

    def value(method, field):
        x = totals[method][field]
        return '—' if x is None else f'{x:.3f}'

    def change(base, field):
        mid, lo, hi = effects[base][field]
        return f'{mid:+.3f}（95% 区间 {lo:+.3f} 到 {hi:+.3f}）'

    fields = ('recall', 'exact', 'history_cpu_ms', 'decode_ms_per_token', 'request_ms',
              'decode_demand_copies', 'decode_prefetch_copies')
    lines = [
        '# DeepSeek 13 GB 细库建键对照', '',
        '18 个非组头的键按 Token 由一次 C++ 调用计算，直接写入原有数组。'
        '保留原投影、中心化、归一化、有效性检查、细库准入及组头键。', '',
        f'CPU 回放逐位核对 {sum(r["tokens"] for r in cpu["requests"]):,} 个真实 Token，'
        f'两组共用 {len(cfg["ids"])} 题、各测 {len(ORDERS)} 轮。'
        f'正式计时逐事件对齐 {checked_forecasts:,} 对预测，原生路由、生成及停止原因一致。', '',
        '| 方法 | Recall@6 % | 完整命中 % | 细库 CPU ms/Token | Decode ms/Token | 请求 ms | 按需复制/题 | 预取复制/题 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    lines.extend('| ' + ' | '.join([LABELS[m], *(value(m, f) for f in fields)]) + ' |' for m in METHODS)
    lines.extend(['',
        f'- 单独计时的建键均值由 {cpu["totals"]["ours"]["mean_ms"]:.3f} 降至 '
        f'{cpu["totals"]["fine_keys"]["mean_ms"]:.3f} ms/Token。该边界不含新增轨迹的其他处理。',
        f'- 精简建键相对原建键的细库 CPU 差值为 {change("ours", "history_cpu_ms")} ms/Token，'
        f'decode 差值为 {change("ours", "decode_ms_per_token")} ms/Token，'
        f'完整请求差值为 {change("ours", "request_ms")} ms。',
        f'- 精简建键相对按需 LRU 的 decode 差值为 {change("demand", "decode_ms_per_token")} ms/Token。',
        f'- 三组显存合计采样峰值 {proof["peak_sample_bytes"]:,} 字节。区间由按类别保留配对、整题重采样 2,000 次得到。',
        '',
    ])
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in out.iterdir()}


def launch():
    return [f'--unit={UNIT}' if v.startswith('--unit=') else ENTRY if v == original.ENTRY else v
            for v in original.launch()]


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = ROOT/'complete.json'
        if done.is_file():
            checked_outputs(ROOT, read_json(done)['files'])
            return
        cfg = configuration()
        budget(24 << 20)
        path = ROOT/'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('Fine-key configuration changed')
        atomic_json(path, cfg)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            shutil.copyfile(source, snapshot/source.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf8')
        try:
            publish('cpu_equivalence')
            cpu = run_stage('fine-keys-cpu', ROOT/'cpu_contract.json',
                            ['python3', '-B', '-m', ENTRY, 'cpu-worker'])
            if cpu['binding'] != digest(cfg) or cpu['cuda_initialized'] or len(cpu['requests']) != len(cfg['cpu_ids']):
                raise ValueError('Invalid CPU equivalence receipt')
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='fine_keys_13g', policy='lru', round=0, binding=digest(cfg))
            run_stage('fine-keys-13g', ROOT/'measurement.json', None, gpu=True, job=job)
            files = report(cfg)
            checked_outputs(ROOT, files)
            checked_outputs(snapshot, {p.name: cfg['sources'][p.name] for p in SOURCES})
            atomic_json(done, dict(passed=True, files=files, config_sha256=sha_file(path),
                                   cpu_contract_sha256=sha_file(ROOT/'cpu_contract.json'),
                                   measurement_sha256=sha_file(ROOT/'measurement.json')))
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'cpu-worker', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        run()
    elif args.action == 'cpu-worker':
        cpu_worker()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
