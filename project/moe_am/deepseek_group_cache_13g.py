"""Compare fixed and group-shared expert quotas with one 13 GB predictor."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import shlex
import shutil
from statistics import fmean

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g_optimizations as previous
from . import grouped_expert_lru as cache, grouped_expert_lru_replay as replay
from . import residual_tail_rank6_probe as weight_wait
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, now, read_json, sha_file


ROOT = previous.ROOT.with_name('deepseek_group_cache_13g_v2')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_group_cache_13g'
UNIT = 'moe-deepseek-group-cache-13g-v2'
LABEL = 'group-cache-13g'
BASE = previous.baseline
METHODS = ('ours', 'static', 'shared')
ORDERS = (METHODS, METHODS[1:] + METHODS[:1], METHODS[2:] + METHODS[:2])
LABELS = dict(ours='现有分层 LRU', static='重分配固定层配额', shared='保底＋组内共享 LRU')
SOURCES = (Path(__file__), Path(cache.__file__), Path(replay.__file__), Path(weight_wait.__file__))
TESTS = Path(__file__).resolve().parent.parent/'tests/test_grouped_expert_lru.py'
budget = _derive(BASE.accepted.previous.existing.balance.previous.previous.budget, (),
                 ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(BASE.accepted.previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    cfg = read_json(previous.ROOT/'config.json')
    seal = read_json(previous.ROOT/'complete.json')
    measured = read_json(previous.ROOT/'measurement.json')
    owner = read_json(previous.ROOT/'owners/grouped-optimizations-13g.json')
    if (cfg != previous.configuration() or not seal['passed'] or not measured['passed']
            or seal['measurement_sha256'] != owner['sha256']
            or owner['sha256'] != sha_file(previous.ROOT/'measurement.json')
            or measured['binding'] != digest(cfg) or not usable(Path(owner['attempt']), True)):
        raise ValueError('Invalid sealed group-head predictor reference')
    checked_outputs(previous.ROOT, measured['files'])
    checked_outputs(previous.ROOT, seal['files'])
    cfg.pop('window')
    nominal = list(cache.layer_cache.LAYER_SLOT_COUNTS.values())
    return dict(cfg, methods=list(METHODS), orders=list(map(list, ORDERS)), readiness_methods=list(METHODS),
                cache_groups=[[1], *cfg['groups']], nominal_counts=nominal,
                cache_reference_sha256=owner['sha256'], tests_sha256=sha_file(TESTS),
                archive_files={name: sha_file(replay.ARCHIVE/name) for name in
                               ('extract_complete.json', 'split.json', 'native_routes.jsonl.gz')},
                gpu_inputs_sha256=sha_file(replay.INPUTS),
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}},
                report_notes=['三组均采用八组预测、仅组头建键、384 条粗库、LRU64 细库及单笔预取在途。',
                              '每组总配额相同。固定方案每层从原配额最多调整 1 槽。',
                              '共享方案每个多层组从各成员划出 1 槽借用，单层组使用固定配额。'])


def layouts_for(config):
    groups = tuple(map(tuple, config['cache_groups']))
    nominal = tuple(config['nominal_counts'])
    adjusted = tuple(config['static_counts'])
    if (len(nominal) != len(adjusted) or sum(nominal) != BASE.SLOT_COUNT
            or any(abs(a - b) > 1 for a, b in zip(nominal, adjusted, strict=True))
            or any(sum(nominal[l - 1] for l in group) != sum(adjusted[l - 1] for l in group) for group in groups)):
        raise ValueError('The selected layout exceeds the layer or group budgets')
    return dict(ours=cache.SlotLayout(nominal, groups), static=cache.SlotLayout(adjusted, groups),
                shared=cache.SlotLayout(nominal, groups, shared=True))


def restore_warm(cache_instance, snapshot):
    cache_instance.restore_warm(cache_instance, snapshot)


def verify_layout(cache_instance, depth):
    eligible = cache_instance.allowed_indices
    if (depth != 0 or len(cache_instance._slots) != BASE.SLOT_COUNT
            or any(len(cache_instance._layer_slots[l]) != len(indices)
                   or any(slot is not cache_instance._slots[i]
                          for slot, i in zip(cache_instance._layer_slots[l], indices, strict=True))
                   for l, indices in eligible.items())):
        raise ValueError('The request cache did not receive the selected slot layout')


layout_scope = _derive(BASE.layout_scope.__wrapped__, (
    ('    counts = dict(layer.LAYER_SLOT_COUNTS)\n'
     '    partitions = {k: range(sum(counts[j] for j in range(1, k)), sum(counts[j] for j in range(1, k+1)))\n'
     '                  for k in counts}\n'
     '    restore = rebind(original.restore, LAYER_INDICES=partitions)\n', ''),
    ('begin_request, restore=restore)', 'begin_request, restore=restore_warm)'),
    ('    def verify_layout(cache, depth):\n'
     '        if depth != 0 or {k: len(group) for k, group in cache._layer_slots.items()} != counts:\n'
     "            raise ValueError('Expected 256 ordinary DeepSeek layer slots')\n\n", ''),
), restore_warm=restore_warm, verify_layout=verify_layout)


def cpu_worker():
    import unittest
    import torch

    config = read_json(ROOT/'study.json')
    checked_outputs(Path(__file__).parent, config['sources'])
    if sha_file(TESTS) != config['tests_sha256'] or torch.cuda.device_count() or torch.cuda.is_initialized():
        raise ValueError('Expected frozen CPU tests in the guarded CPU image')
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_grouped_expert_lru')
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    if not tests.wasSuccessful() or tests.skipped or not tests.testsRun:
        raise RuntimeError('The expert-cache CPU contracts failed')
    results = replay.fit(config)
    atomic_json(ROOT/'calibration.json', dict(passed=True, binding=digest(config),
                cpu_tests=tests.testsRun, cuda_initialized=torch.cuda.is_initialized(), **results))


def measure(ctx, components, row, metadata, *, maximum, buffers, predictor, smoke, layout, diagnose):
    with cache.installed(layout):
        def run():
            return previous.measure('group_heads', ctx, components, row, metadata, maximum=maximum,
                                    buffers=buffers, predictor=predictor, smoke=smoke, diagnose=diagnose)

        if diagnose:
            with weight_wait.capture(components[5], ()) as probe:
                result = run()
                result['weight_wait'] = probe.resolve(result)['layers']
        else:
            result = run()
    snapshot = ctx.expert_slot_engine.snapshot_metadata()
    eligible = layout.eligible_slots()
    counts = Counter()
    for index, (key, _, _) in enumerate(snapshot['slots']):
        if key is not None:
            if index not in eligible[key[0]]:
                raise RuntimeError('A warm expert escaped its private or shared slots')
            counts[key[0]] += 1
    result['resident_by_layer'] = [counts[l] for l in eligible]
    return result


def summarize(row, result, method, predictor):
    item = previous.summarize(row, result, 'group_heads', predictor)
    copies = Counter((r['phase'], r['kind'], r['layer']) for r in result['transfers'])
    item.update(resident_by_layer=result['resident_by_layer'],
                prefill_copies=sum(n for (phase, _, _), n in copies.items() if phase == 'prefill'),
                decode_total_copies=item['decode_demand_copies'] + item['decode_prefetch_copies'],
                copies_by_layer=[dict(layer=l, demand=copies['decode', 'demand', l],
                                      prefetch=copies['decode', 'prefetch', l]) for l in range(1, 27)])
    if 'weight_wait' in result:
        item['weight_wait'] = result['weight_wait']
    return item


def verify_prediction(item, index, smoke):
    phase = 'smoke' if smoke else 'timing/0'
    expected = read_json(previous.ROOT/phase/'group_heads'/f'{index:03d}.json')
    BASE.comparison.verify_native(item, expected)
    fields = ('forecast_sha256', 'history_sha256', 'match_sha256') if smoke else ('forecast_sha256', 'history_sha256')
    if any(item[field] != expected[field] for field in fields):
        raise ValueError(f"Prediction or history changed under the selected slot layout for {item['id']}")


_OLD_PREDICTOR = '''                predictor = prepared = None
                if method == 'ours':
                    predictor = original.fresh(banks['fixed'])
                    predictor.plan = accepted.RequestLayout(cfg['prefetch_caps'])
                elif method != 'demand':
                    prepared = paper_baselines_live.prepare(ctx, method)
                    if prepared.targets != TARGETS:
                        raise ValueError('The baseline target layers differ from the common grid')'''
_OLD_MEASURE = '''                    if method == 'demand':
                        result = measure_demand(ctx, components, records[rid], metadata[rid], maximum=maximum)
                    elif method == 'ours':
                        result = accepted.measure(ctx, components, records[rid], metadata[rid], maximum=maximum,
                                                  buffers=(pool, capture), predictor=predictor, smoke=smoke, diagnose=False)
                    else:
                        result = measure_baseline(ctx, components, records[rid], metadata[rid], method, prepared,
                                                  maximum=maximum)'''
_OLD_VERIFY = '''                    if method == 'ours':
                        parent = accepted.ROOT/('smoke' if smoke else 'timing80')/'tail5'/f'{i:03d}.json'
                        old = read_json(parent)
                        comparison.verify_native(item, old)
                        if (item['forecast_sha256'] != old['forecast_sha256']
                                or item['history_sha256'] != old['history']['fine_sha256']
                                or smoke and item['match_sha256'] != old['match_sha256']):
                            raise ValueError(f'Accepted forecasts changed under 13 GB for {rid}')'''


worker = _derive(BASE.worker, (
    ("'grouped13g_'+job['attempt_nonce'][:12]", "'group_cache_'+job['attempt_nonce'][:12]"),
    ("    checked_outputs(Path(__file__).parent, cfg['sources'])",
     "    checked_outputs(Path(__file__).parent, cfg['sources'])\n    layouts = layouts_for(cfg)"),
    ("loader = mixed.make_loader({'fixed': accepted.BankLayout([8]*len(TARGETS))})",
     "loader = trial_loader(accepted.RequestLayout(cfg['prefetch_caps']))"),
    ("            ctx.fate_gate = ScoredFateGate({l: ctx.modules[l][2].gate.weight.detach().to('cpu', torch.float32)\n"
     "                                           for l in range(1, 27)})\n", ''),
    (_OLD_PREDICTOR, "                predictor = stream_predictor(banks, 'group_heads', cfg['prefetch_caps'])"),
    (_OLD_MEASURE, '''                    result = measure(ctx, components, records[rid], metadata[rid], maximum=maximum,
                                     buffers=(pool, capture), predictor=predictor, smoke=smoke,
                                     layout=layouts[method], diagnose=phase.startswith('readiness'))'''),
    (_OLD_VERIFY, '                    verify_prediction(item, i, smoke)'),
    ("streams['demand']", "streams['ours']"),
    ("            compare('smoke', METHODS, cfg['smoke_ids'], True)\n",
     "            compare('smoke', METHODS, cfg['smoke_ids'], True)\n"
     "            compare('readiness_smoke', METHODS, cfg['smoke_ids'][:1], True)\n"),
    ("                compare(f'timing/{i}', order, cfg['ids'])\n",
     "                compare(f'timing/{i}', order, cfg['ids'])\n"
     "            compare('readiness', METHODS, cfg['ids'])\n"),
    ("requests=sum(counts.values())-counts['smoke']",
     "requests=sum(n for phase, n in counts.items() if phase.startswith('timing/'))"),
), ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, budget=budget, layout_scope=layout_scope, layouts_for=layouts_for,
   trial_loader=previous.reference.trial_loader, stream_predictor=previous.stream_predictor,
   measure=measure, summarize=summarize, verify_prediction=verify_prediction)


timing_report = _derive(BASE.comparison.report, (
    ('Fate、DALI 同用本机缓存和执行引擎，采用 BF16 预测核心适配。', ''),
    ('本方法相对', '现有分层 LRU 相对'),
), LABELS=LABELS, FIELDS=(*BASE.comparison.FIELDS, 'decode_total_copies', 'prefill_copies'))


def report(config, calibration):
    timing_report(ROOT, config)
    previous.readiness.report(ROOT, config, LABELS)
    dest = ROOT/'report'
    plans = layouts_for(config)
    write_csv(dest/'slot_allocations.csv', [dict(layer=l, group=g, nominal=plans['ours'].counts[l - 1],
        fixed=plans['static'].counts[l - 1], private=plans['shared'].counts[l - 1] - (len(group) > 1),
        shared_in_group=len(group) if len(group) > 1 else 0)
        for g, group in enumerate(plans['ours'].groups) for l in group])
    write_csv(dest/'calibration_curves.csv', calibration['curves'])
    write_csv(dest/'replay_confirmation.csv', [dict(method=method, **row)
              for method, rows in calibration['confirmation'].items() for row in rows])
    waits, copies, totals = [], [], {}
    categories = []
    for method in METHODS:
        rows = [read_json(ROOT/'readiness'/method/f'{i:03d}.json') for i in range(len(config['ids']))]
        if method == 'ours':
            categories = [row['category'] for row in rows]
        totals[method] = []
        for row in rows:
            totals[method].append(tuple(sum(item[k] for item in row['weight_wait'])/row['decode_steps']/1e6
                                   for k in ('demand_wait_ns', 'prefetch_wait_ns')))
            waits.extend(dict(id=row['id'], category=row['category'], method=method, steps=row['decode_steps'],
                              **wait) for wait in row['weight_wait'])
        for round_no in range(len(ORDERS)):
            for i in range(len(config['ids'])):
                row = read_json(ROOT/f'timing/{round_no}'/method/f'{i:03d}.json')
                copies.extend(dict(id=row['id'], category=row['category'], method=method, round=round_no + 1,
                                   steps=row['decode_steps'], end_resident=row['resident_by_layer'][layer['layer'] - 1],
                                   **layer) for layer in row['copies_by_layer'])
    write_csv(dest/'weight_wait_by_layer.csv', waits)
    write_csv(dest/'copies_by_layer.csv', copies)
    diagnostic = []
    for method in METHODS:
        demand, prefetch = map(fmean, zip(*totals[method], strict=True))
        comparison = BASE.comparison.interval([(category, sum(candidate) - sum(base))
            for category, candidate, base in zip(categories, totals[method], totals['ours'], strict=True)])
        diagnostic.append(dict(method=method, demand_ms_per_token=demand, prefetch_ms_per_token=prefetch,
                               total_ms_per_token=demand + prefetch, difference_vs_ours=comparison[0],
                               ci_low=comparison[1], ci_high=comparison[2]))
    write_csv(dest/'weight_wait.csv', diagnostic)
    lines = ['\n## 显式权重等待与配额回放', '',
             '每种布局单独跑一轮诊断。用 CUDA 事件估计共享计算之后、专家计算使用权重时的可见依赖等待，'
             '按专家权重原先来自按需复制或预取复制区分。正式时延未装这些探针。', '',
             '| 布局 | 按需权重等待 ms/Token | 预取权重等待 ms/Token | 总等待 ms/Token |',
             '|---|---:|---:|---:|']
    for item in diagnostic:
        lines.append(f"| {LABELS[item['method']]} | {item['demand_ms_per_token']:.3f} | "
                     f"{item['prefetch_ms_per_token']:.3f} | {item['total_ms_per_token']:.3f} |")
    confirmation_count = len(calibration['confirmation']['ours'])
    lines.extend(['', f"固定配额使用 {calibration['fit_requests']} 条归档请求选择。"
                  f'以下是另 {confirmation_count} 条归档请求的需求缺失次数。'
                  '离线回放从空缓存开始，仅包含 decode 的原生专家访问。', ''])
    for method in METHODS:
        misses = sum(row['misses'] for row in calibration['confirmation'][method])
        lines.append(f'- {LABELS[method]}，{misses:,} 次。')
    lines.append('')
    with (dest/'summary.md').open('a', encoding='utf-8') as file:
        file.write('\n'.join(lines))
    return {str(path.relative_to(ROOT)): sha_file(path) for path in sorted(dest.iterdir())}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == previous.ENTRY else arg
            for arg in previous.launch()]


def control():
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
        config = configuration()
        budget(8 << 20)
        plan_path = ROOT/'study.json'
        if plan_path.exists() and read_json(plan_path) != config:
            raise ValueError('The experiment design changed')
        atomic_json(plan_path, config)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for source in (*SOURCES, TESTS):
            shutil.copyfile(source, snapshot/source.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        try:
            publish('cpu_calibration')
            artifact = ROOT/'calibration.json'
            selection = run_stage(LABEL+'-cpu', artifact, ['python3', '-B', '-m', ENTRY, 'cpu-worker'])
            if selection['binding'] != digest(config) or selection['cuda_initialized']:
                raise ValueError('The quota selection is not bound to the frozen CPU replay')
            config.update(static_counts=selection['counts'], calibration_sha256=sha_file(artifact))
            layouts_for(config)
            path = ROOT/'config.json'
            if path.exists() and read_json(path) != config:
                raise ValueError('The selected slot layout changed')
            atomic_json(path, config)
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='grouped_cache_13g', policy='lru', round=0, binding=digest(config))
            receipt = run_stage(LABEL, ROOT/'measurement.json', None, gpu=True, job=job)
            expected = dict(smoke=len(METHODS)*len(config['smoke_ids']), readiness_smoke=len(METHODS),
                            readiness=len(METHODS)*len(config['ids']))
            expected.update({f'timing/{i}': len(METHODS)*len(config['ids']) for i in range(len(ORDERS))})
            if receipt['counts'] != expected or not 0 < receipt['peak_sample_bytes'] <= config['gpu_sample_bytes']:
                raise ValueError('The GPU request coverage or sample budget differs')
            files = report(config, selection)
            files.update({name: sha_file(ROOT/name) for name in ('config.json', 'calibration.json', 'measurement.json')})
            checked_outputs(ROOT, files)
            checked_outputs(snapshot, {**{p.name: config['sources'][p.name] for p in SOURCES},
                                      TESTS.name: config['tests_sha256']})
            atomic_json(done, dict(passed=True, files=files, resources=budget()))
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'cpu-worker', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        control()
    elif args.action == 'cpu-worker':
        cpu_worker()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
