"""Separate the readiness and CUDA wait probes in the frozen 13 GB cache trial."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
from random import Random
import shlex
import shutil
from statistics import fmean

from paper80_v2.resident import _derive

from . import deepseek_group_cache_13g as trial
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file


ROOT = trial.ROOT.with_name('deepseek_group_cache_probe_ablation_v1')
EXECUTION = trial.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.group_cache_probe_ablation'
UNIT = 'moe-deepseek-group-cache-probe-ablation-v1'
LABEL = 'group-cache-probe-ablation'
LAYOUTS = trial.METHODS
PROBES = ('off', 'ready', 'wait', 'both')
METHODS = tuple(f'{layout}_{probe}' for layout in LAYOUTS for probe in PROBES)
ORDERS = (tuple(Random(17).sample(METHODS, len(METHODS))),)
ORDERS = (*ORDERS, ORDERS[0][::-1])
LABELS = dict(off='无探针', ready='仅就绪检查', wait='仅 CUDA 等待事件', both='两种探针')
SOURCE = Path(__file__)
budget = _derive(trial.BASE.accepted.previous.existing.balance.previous.previous.budget, (),
                 ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(trial.BASE.accepted.previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    parent = read_json(trial.ROOT/'config.json')
    report = read_json(trial.ROOT/'complete.json')
    proof = read_json(trial.ROOT/'measurement.json')
    owner = read_json(trial.ROOT/'owners/group-cache-13g.json')
    if (not report['passed'] or not proof['passed'] or proof['binding'] != digest(parent)
            or owner['sha256'] != report['files']['measurement.json']
            or not usable(Path(owner['attempt']), True)):
        raise ValueError('The sealed cache layout trial is missing or changed')
    checked_outputs(trial.ROOT, report['files'])
    checked_outputs(trial.ROOT, proof['files'])
    checked_outputs(SOURCE.parent, parent['sources'])
    ids = parent['ids'][:8]
    categories = [read_json(trial.ROOT/f'timing/0/ours/{i:03d}.json')['category'] for i in range(8)]
    if len(set(categories)) != len(ids) or len(ids) != 8:
        raise ValueError('The fixed request prefix must cover all eight categories once')
    return dict(parent, ids=ids, smoke_ids=parent['smoke_ids'][:1], methods=list(METHODS),
                orders=list(map(list, ORDERS)), probes=list(PROBES),
                parent_config_sha256=sha_file(trial.ROOT/'config.json'),
                parent_trial_sha256=owner['sha256'],
                sources={**parent['sources'], SOURCE.name: sha_file(SOURCE)},
                report_notes=['每次运行从相同的请求前缀开始，流内使用暖缓存。',
                              '三种布局分别开启两个原有探针和它们的组合。调度计数在请求结束后由已有日志汇总。'])


def layouts_for(config):
    layouts = trial.layouts_for(config)
    return {f'{layout}_{probe}': (layouts[layout], probe) for layout in LAYOUTS for probe in PROBES}


def checkpoint_times(checkpoints):
    return {name: sum(row[name] for row in checkpoints) for name in ('lock_wait_ns', 'snapshot_duration_ns')}


readiness_wrapper = _derive(trial.previous.readiness.wrap, (
    ("            result['readiness'] = summarize(recorder.finalize(result), result['transfers'])",
     "            observed = recorder.finalize(result)\n"
     "            result['checkpoint_times'] = checkpoint_times(observed['checkpoints'])\n"
     "            result['readiness'] = summarize(observed, result['transfers'])"),
), checkpoint_times=checkpoint_times)


def measure(ctx, components, row, metadata, *, maximum, buffers, predictor, smoke, case):
    layout, mode = case
    ready, wait = mode in ('ready', 'both'), mode in ('wait', 'both')
    if ready:
        components = (*components[:-1], readiness_wrapper(components[-1], row['id']))
    waiting = trial.weight_wait.capture(components[5], ()) if wait else nullcontext()
    with trial.cache.installed(layout), waiting as probe:
        result = trial.previous.measure('group_heads', ctx, components, row, metadata, maximum=maximum,
                                        buffers=buffers, predictor=predictor, smoke=smoke, diagnose=False)
        if wait:
            result['weight_wait'] = probe.resolve(result)['layers']
    if ('readiness' in result) != ready or ('weight_wait' in result) != wait:
        raise ValueError('The selected probe combination was not observed')
    snapshot = ctx.expert_slot_engine.snapshot_metadata()
    counts = Counter()
    eligible = layout.eligible_slots()
    for index, (key, _, _) in enumerate(snapshot['slots']):
        if key is not None:
            if index not in eligible[key[0]]:
                raise ValueError('Expert slot escaped the frozen layout')
            counts[key[0]] += 1
    result['resident_by_layer'] = [counts[l] for l in eligible]
    return result


def scheduling_metrics(result):
    """Reduce timestamps already recorded by the scheduler, after end-of-request."""
    events = result['gate_events']
    releases = {(e['step'], e['target']): e['native_gate_cpu_ns'] for e in events}
    if not events or any(type(ns) is not int for ns in releases.values()):
        raise ValueError('The existing CPU Gate publications are incomplete')
    per_layer = {l: Counter() for l in range(2, 27)}
    gaps = defaultdict(list)
    started = set()
    for e in events:
        step, layer = e['step'], e['target']
        row = per_layer[layer]
        row['events'] += 1
        allowed = tuple(e['prefetch_ids'])
        row['offered'] += len(allowed)
        row['lead_ns'] += e['native_gate_cpu_ns'] - e['cpu_ready_ns']
        if layer > 2:
            gaps[layer].append(e['native_gate_cpu_ns'] - releases[step, layer - 1])
        row.update(e['actions'].get(expert, 'unresolved') for expert in allowed)
        started.update((step, layer, expert) for expert in e.get('started_generations', ()))
    for part in result['transfers']:
        if part['kind'] == 'prefetch' and part['phase'] == 'decode':
            layer = part['layer']
            if (part['step'], layer, part['expert']) not in started:
                per_layer[layer]['unmatched_submissions'] += 1
                continue
            lead = releases[part['step'], layer] - part['submit_ns']
            per_layer[layer]['matched_submissions'] += 1
            per_layer[layer]['submit_lead_ns'] += lead
            per_layer[layer]['after_gate_pre_submissions'] += int(lead < 0)
    fields = Counter()
    for layer, row in per_layer.items():
        row['adjacent_gate_gap_ns'] = sum(gaps[layer])
        fields.update(row)
    return dict(total=dict(fields), layers=[dict(layer=layer, **row) for layer, row in per_layer.items()])


def summarize(row, result, method, predictor):
    item = trial.summarize(row, result, method, predictor)
    item['scheduler'] = scheduling_metrics(result)
    if 'checkpoint_times' in result:
        item['checkpoint_times'] = result['checkpoint_times']
    started = item['scheduler']['total'].get('started', 0)
    if started != item['decode_prefetch_copies']:
        raise ValueError('The prefetch decisions did not reconcile with physical copies')
    return item


worker = _derive(trial.BASE.worker, (
    ("'grouped13g_'+job['attempt_nonce'][:12]", "'group_cache_probe_'+job['attempt_nonce'][:12]"),
    ("    checked_outputs(Path(__file__).parent, cfg['sources'])",
     "    checked_outputs(Path(__file__).parent, cfg['sources'])\n    layouts = layouts_for(cfg)"),
    ("loader = mixed.make_loader({'fixed': accepted.BankLayout([8]*len(TARGETS))})",
     "loader = trial_loader(accepted.RequestLayout(cfg['prefetch_caps']))"),
    ("            ctx.fate_gate = ScoredFateGate({l: ctx.modules[l][2].gate.weight.detach().to('cpu', torch.float32)\n"
     "                                           for l in range(1, 27)})\n", ''),
    (trial._OLD_PREDICTOR, "                predictor = stream_predictor(banks, 'group_heads', cfg['prefetch_caps'])"),
    (trial._OLD_MEASURE, '''                    result = measure(ctx, components, records[rid], metadata[rid], maximum=maximum,
                                     buffers=(pool, capture), predictor=predictor, smoke=smoke, case=layouts[method])'''),
    (trial._OLD_VERIFY, '                    verify_prediction(item, i, smoke)'),
    ("streams['demand']", "streams['ours_off']"),
), ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, budget=budget, layout_scope=trial.layout_scope,
   layouts_for=layouts_for, trial_loader=trial.previous.reference.trial_loader,
   stream_predictor=trial.previous.stream_predictor, measure=measure, summarize=summarize,
   verify_prediction=trial.verify_prediction)


FIELDS = ('decode_ms_per_token', 'decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies',
          'expired_candidates', 'late_candidates', 'gate_lead_ms', 'adjacent_gate_gap_ms',
          'submit_lead_ms', 'checkpoint_cpu_ms_per_token', 'probe_lock_ms_per_token', 'weight_wait_ms_per_token')


def metrics(row):
    stats = row['scheduler']['total']
    steps = row['decode_steps']
    observed = row.get('checkpoint_times')
    waits = row.get('weight_wait')
    return {**{k: row[k] for k in FIELDS[:4]},
            'expired_candidates': stats.get('deadline_before_start', 0),
            'late_candidates': stats.get('late_prediction', 0),
            'gate_lead_ms': stats['lead_ns']/stats['events']/1e6,
            'adjacent_gate_gap_ms': stats['adjacent_gate_gap_ns']/(24*steps)/1e6,
            'submit_lead_ms': (stats['submit_lead_ns']/stats['matched_submissions']/1e6
                               if stats.get('matched_submissions') else None),
            'checkpoint_cpu_ms_per_token': observed['snapshot_duration_ns']/steps/1e6 if observed else None,
            'probe_lock_ms_per_token': observed['lock_wait_ns']/steps/1e6 if observed else None,
            'weight_wait_ms_per_token': (sum(w['demand_wait_ns'] + w['prefetch_wait_ns'] for w in waits)/steps/1e6
                                         if waits else None)}


def mean_metric(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return fmean(values) if values else None


def report(config):
    ids = config['ids']
    rows, selected, layers = [], defaultdict(list), []
    for r, order in enumerate(ORDERS):
        for method in order:
            layout, probe = method.split('_')
            for index, rid in enumerate(ids):
                row = read_json(ROOT/f'timing/{r}'/method/f'{index:03d}.json')
                if row['id'] != rid:
                    raise ValueError('The measured request sequence differs')
                item = metrics(row)
                selected[method, rid].append(item)
                rows.append(dict(id=rid, category=row['category'], round=r+1, layout=layout, probe=probe,
                                 **item))
                layers.extend(dict(id=rid, round=r+1, layout=layout, probe=probe, layer=v['layer'],
                                   events=v['events'], offered=v['offered'], started=v.get('started', 0),
                                   expired=v.get('deadline_before_start', 0), late=v.get('late_prediction', 0),
                                   lead_ns=v['lead_ns'], adjacent_gate_gap_ns=v['adjacent_gate_gap_ns'])
                              for v in row['scheduler']['layers'])
    avg = {key: {f: mean_metric(repetitions, f) for f in FIELDS} for key, repetitions in selected.items()}
    means, effects, interactions = [], [], []
    for method in METHODS:
        layout, probe = method.split('_')
        means.append(dict(layout=layout, probe=probe,
                          **{f: mean_metric([avg[method, rid] for rid in ids], f) for f in FIELDS}))
        for control in (f'{layout}_off', f'ours_{probe}'):
            if method == control:
                continue
            for field in FIELDS:
                diffs = [('requests', avg[method, rid][field] - avg[control, rid][field]) for rid in ids
                         if avg[method, rid][field] is not None and avg[control, rid][field] is not None]
                if diffs:
                    mean, lo, hi = trial.BASE.comparison.interval(diffs)
                    effects.append(dict(method=method, control=control, field=field, mean=mean, lo=lo, hi=hi))
        if layout == 'ours' or probe == 'off':
            continue
        for field in FIELDS[:10]:
            diffs = [('requests', (avg[method, rid][field] - avg[f'ours_{probe}', rid][field])
                     - (avg[f'{layout}_off', rid][field] - avg['ours_off', rid][field])) for rid in ids
                     if all(avg[m, rid][field] is not None for m in
                            (method, f'ours_{probe}', f'{layout}_off', 'ours_off'))]
            if diffs:
                mean, lo, hi = trial.BASE.comparison.interval(diffs)
                interactions.append(dict(layout=layout, probe=probe, field=field, mean=mean, lo=lo, hi=hi))
    dest = ROOT/'report'
    dest.mkdir(exist_ok=True)
    write_csv(dest/'by_request.csv', rows)
    write_csv(dest/'by_layer.csv', layers)
    write_csv(dest/'summary.csv', means)
    write_csv(dest/'paired.csv', effects)
    write_csv(dest/'layout_probe_interactions.csv', interactions)
    lines = ['# 13 GB 缓存对照中的探针效应', '',
             f'同一组 {len(ids)} 题，每种布局与探针组合测 {len(ORDERS)} 轮。第二轮反转组合顺序。'
             '先在请求内平均重复，再对请求等权。配对区间使用 2,000 次整请求重采样。', '',
             '| 布局 | 探针 | Decode ms/Token | 按需复制/题 | 预取复制/题 | 到期未提交/题 | 权重等待 ms/Token |',
             '|---|---|---:|---:|---:|---:|---:|']
    columns = ('decode_ms_per_token', 'decode_demand_copies', 'decode_prefetch_copies', 'expired_candidates',
               'weight_wait_ms_per_token')
    for row in means:
        cells = [trial.LABELS[row['layout']], LABELS[row['probe']],
                 *('—' if row[k] is None else f'{row[k]:.3f}' for k in columns)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '到期未提交使用已有的调度决策字段。预取提交距离 Gate 的时间使用 CPU 时间戳。'
                  '权重等待覆盖记录到的 GPU 模型流依赖。就绪检查的 CPU 区间包括缓存状态读出，锁等待单列。', '',
                  *config['report_notes'], ''])
    (dest/'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in dest.iterdir()}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == trial.ENTRY else arg
            for arg in trial.launch()]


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
        path = ROOT/'config.json'
        if path.exists() and read_json(path) != config:
            raise ValueError('The frozen ablation design changed')
        budget(8 << 20)
        atomic_json(path, config)
        source = EXECUTION/'source'
        source.mkdir(exist_ok=True)
        shutil.copyfile(SOURCE, source/SOURCE.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf8')
        try:
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='group_cache_probe', policy='lru', round=0, binding=digest(config))
            proof = run_stage(LABEL, ROOT/'measurement.json', None, gpu=True, job=job)
            counts = dict(smoke=len(METHODS)*len(config['smoke_ids']))
            counts.update({f'timing/{i}': len(METHODS)*len(config['ids']) for i in range(len(ORDERS))})
            if proof['counts'] != counts or proof['peak_sample_bytes'] > config['gpu_sample_bytes']:
                raise ValueError('The measured ablation coverage or ceiling differs')
            files = report(config)
            files.update({name: sha_file(ROOT/name) for name in ('config.json', 'measurement.json')})
            checked_outputs(ROOT, files)
            checked_outputs(source, {SOURCE.name: config['sources'][SOURCE.name]})
            atomic_json(done, dict(passed=True, files=files, resources=budget()))
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
