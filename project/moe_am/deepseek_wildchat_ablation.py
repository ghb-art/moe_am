"""Run the four cumulative DeepSeek ablations on the frozen WildChat stream."""

from argparse import ArgumentParser
from collections import Counter
import csv
import fcntl
from functools import partial
from math import isfinite
from pathlib import Path
import shlex
import shutil
from statistics import fmean
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_oneahead_groups_80 as one, wildchat1600_oneahead as previous
from . import deepseek_wildchat_ablation_runtime as ablation
from . import wildchat1600_queue as queue, wildchat1600_runtime as live
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper_wildchat_supervisor import budget as stream_budget


ENTRY = 'moe_am.deepseek_wildchat_ablation'
UNIT = 'moe-deepseek-wildchat1600-ablation-20261210-v1'
ROOT = queue.ROOT.with_name('deepseek_wildchat1600_ablation_v1')
EXECUTION = queue.EXECUTION.with_name(ROOT.name)
REFERENCE = previous.ROOT / 'deepseek' / 'ours'
ARMS = dict(demand=(False, False, False), anchor=(True, False, False),
            history=(True, True, False), probability=(True, True, True))
LABELS = dict(demand='按需 LRU', anchor='＋八组残差预测预取', history='＋离线 384 与在线 LRU64',
              probability='＋概率换出')
SOURCES = (*queue.SOURCES, Path(__file__), Path(ablation.__file__), Path(one.__file__),
           *(Path(__file__).with_name(name) for name in (
               'finemoe_residual_80.py', 'finemoe_residual_runtime.py', 'finemoe_prefill_overlap.py',
               'finemoe_timing_nodes_runtime.py', 'finemoe_probability_runtime.py', 'finemoe_rank6_runtime.py',
               'deepseek_shifted_groups.py', 'shifted_phase_runtime.py', 'token_endpoint_timing.py')))
TIME_FIELDS = ('prefill_ms', 'ttft_ms', 'decode_ms', 'tpot_ms', 'request_ms', 'drain_ms')
COPY_FIELDS = ('prefill_demand_copies', 'decode_demand_copies', 'decode_prefetch_copies', 'decode_copy_bytes')


def budget(additional=0):
    usage = stream_budget(additional, root=ROOT, execution=EXECUTION)
    if usage['new_bytes'] + additional > 96 << 20:
        raise RuntimeError('The ablation would exceed its 96 MiB output allowance')
    return usage


launch = rebind(queue.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = rebind(queue.run_stage, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget)


def workspace():
    return patch.multiple(queue, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget)


def prepare(rows, stream):
    from .finemoe_probability_428_80 import validate_policy

    usage = budget(32 << 20)
    path, proof_path = REFERENCE / 'config.json', REFERENCE / 'measurement.json'
    cfg, proof = read_json(path), read_json(proof_path)
    with patch.multiple(queue, ROOT=previous.ROOT, EXECUTION=previous.EXECUTION):
        if queue.accepted('deepseek', 'ours', rows) is None:
            raise ValueError('The frozen 1,600-request DeepSeek result is required')
    validate_policy(cfg)
    if (cfg['groups'] != [dict(source=s, targets=list(t)) for s, t in one.PLAN.groups]
            or cfg['caps'] != list(one.PLAN.caps) or cfg['predictor']['coarse'] != 384
            or cfg['predictor']['fine'] != 64 or cfg['timing_nodes'] != 5 or cfg['timing_probes']
            or not cfg['batch_gather'] or not cfg['overlap_shared'] or cfg['max_new_tokens'] != 65
            or cfg['input_sha256'] != stream['rows_sha256']):
        raise ValueError('The ablation layout differs from the latest validated DeepSeek run')

    native = Path(read_json(one.REFERENCE / 'measurement.json')['attempt']) / 'native'
    manifest = native / 'build.json'
    files = read_json(manifest)['files']
    queue.checked_outputs(native, files)
    binary, = native.glob('_cache*.so')
    bindings = {str(p): sha_file(p) for p in (path, proof_path, manifest, binary)}
    sources = {p.name: sha_file(p) for p in SOURCES}
    snapshot = EXECUTION / 'source'
    snapshot.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        dest = snapshot / source.name
        if not dest.exists():
            shutil.copyfile(source, dest)
        if sha_file(dest) != sources[source.name]:
            raise ValueError(f'Source snapshot differs at {dest}')

    configs = {}
    for method, (predict, history, probability) in ARMS.items():
        case = dict(cfg, method=method, predict_enabled=predict, history_enabled=history,
                    probability_eviction=probability, cache_extension=str(binary),
                    reference_files={**cfg['reference_files'], **bindings}, queue_sources=sources)
        dest = ROOT / 'deepseek' / method / 'config.json'
        if dest.exists() and read_json(dest) != case:
            raise ValueError(f'The resumed ablation differs at {dest}')
        if not dest.exists():
            atomic_json(dest, case)
        configs[method] = case
    schedule = dict(subjects=len(rows), runs=len(rows)*len(ARMS), arm_order=list(ARMS),
                    order_sha256=stream['order_sha256'], source_sha256=sources,
                    configuration_sha256={method: digest(cfg) for method, cfg in configs.items()},
                    preflight=usage)
    atomic_json(ROOT / 'schedule.json', schedule)
    (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
    return configs


class Requests(live.Requests):
    def reference(self, index):
        return read_json(REFERENCE / 'requests' / f'{index:04d}.json')

    def progress(self, phase):
        queue.progress('deepseek', self.method, phase, completed=self.index, total=len(self.rows))

    def copy_statistics(self, stats, steps):
        values = {field: stats[field] for field in COPY_FIELDS}
        evictions = stats.get('probability_evictions', 0)
        delivery = stats.get('delivery') or {}
        predict, history, probability = ARMS[self.method]
        d2h = steps * (62 if history else 8 if predict else 0) * 4096
        queries = steps * 8 if predict else 0
        prefetch = values['decode_prefetch_copies']
        payload = self.cfg['expert_slot_bytes'] // self.cfg['expert_slots']
        if (any(not isinstance(v, int) or v < 0 for v in values.values())
                or (not predict and prefetch) or not 0 <= evictions <= prefetch
                or (evictions and not probability) or delivery.get('input_d2h_bytes', 0) != d2h
                or delivery.get('anchor_queries', 0) != queries
                or values['decode_copy_bytes'] != (values['decode_demand_copies'] + prefetch) * payload):
            raise ValueError(f'Invalid copy or history accounting in {self.method}')
        return dict(values, probability_evictions=evictions, input_d2h_bytes=d2h,
                    forecast_events=stats.get('forecast_events', 0), on_time_forecasts=stats.get('on_time_forecasts', 0))

    def save(self, item, stats):
        self.guard()
        expect, row = self.reference(self.index), self.rows[self.index]
        steps = item['decode_steps']
        native = digest(stats['native_ids'])
        if (item['id'] != row['id'] or item['category'] != row['category']
                or item['input_ids_sha256'] != expect['model_input_sha256'] or native != expect['native_sha256']
                or any(item[key] != expect[key] for key in ('id', 'decode_steps', 'generated_ids', 'stop_reason'))):
            raise ValueError(f'Native output differs in {self.method} at request {self.index + 1}')
        times = {field: item[field] for field in TIME_FIELDS}
        if any(v is None or not isfinite(v) or v < 0 for k, v in times.items()
               if steps or k not in ('decode_ms', 'tpot_ms')):
            raise ValueError('Invalid request timing')
        copies = self.copy_statistics(stats, steps)
        if shutil.disk_usage(ROOT).free < (20 << 30) + (1 << 20):
            raise RuntimeError('20 GiB free disk reserve would be violated')
        path = self.folder / 'requests' / f'{self.index:04d}.json'
        if path.exists():
            raise ValueError(f'Refusing to replace a completed request at {path}')
        atomic_json(path, dict(index=self.index, binding=self.job['binding'], id=row['id'],
                    request_id=row['id'], category=row['category'], source_input_sha256=row['input_ids_sha256'],
                    model_input_sha256=item['input_ids_sha256'], attempt=self.job['attempt_nonce'],
                    native_sha256=native, decode_steps=steps, generated_ids=item['generated_ids'],
                    stop_reason=item['stop_reason'], text_ready_ms=times['request_ms'],
                    **dict(times, request_ms=times['request_ms'] + times['drain_ms']), **copies))
        self.index += 1
        if self.index == 1 or self.index % 10 == 0:
            self.progress('measuring')
            print(f'{self.method} {self.index}/{len(self.rows)}', flush=True)


engine = rebind(live.engine, Requests=Requests, deep_engine=partial(ablation.run_engine, budget=budget))
worker = rebind(live.worker, Requests=Requests)


def report(rows):
    from .paper1600_report import paired_system

    stats, details, comparisons = {}, [], []
    with workspace():
        accepted = {method: result for method in ARMS
                    if (result := queue.accepted('deepseek', method, rows)) is not None}
    for method, (records, proof) in accepted.items():
        numbers = [dict(r, decode_ms_per_token=r['decode_ms']/r['decode_steps'] if r['decode_steps'] else None,
                        decode_total_copies=r['decode_demand_copies'] + r['decode_prefetch_copies']) for r in records]
        fields = ('prefill_ms', 'ttft_ms', 'decode_ms_per_token', 'tpot_ms', 'request_ms', 'drain_ms',
                  'decode_total_copies', 'probability_evictions', 'input_d2h_bytes', *COPY_FIELDS)
        stats[method] = dict(requests=len(records), peak_sample_bytes=proof['peak_sample_bytes'],
                             segments=dict(Counter(r['attempt'] for r in records)),
                             **{field: fmean(r[field] for r in numbers if r[field] is not None) for field in fields})
        details.extend(dict(method=method, index=r['index'], request_id=r['id'], category=r['category'],
                            attempt=r['attempt'], decode_steps=r['decode_steps'],
                            **{field: r[field] for field in fields}) for r in numbers)
        if method == 'probability' and not stats[method]['probability_evictions']:
            raise ValueError('The complete probability arm did not exercise probability eviction')
    for before, after in [*zip(ARMS, list(ARMS)[1:]), ('demand', 'probability')]:
        if before in accepted and after in accepted:
            comparisons.append(dict(before=before, after=after, **{
                k: paired_system(accepted[before][0], accepted[after][0], k, block_size=40)
                for k in ('decode_ms_per_token', 'request_ms', 'ttft_ms')}))

    target = ROOT / 'report'
    budget(8 << 20)
    atomic_json(target / 'metrics.json', dict(methods=stats, paired=comparisons, bootstrap_block=40,
                bootstrap_draws=2000, seed=17, at=now()))
    if details:
        with (target / 'by_request.tmp').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(details)
        (target / 'by_request.tmp').replace(target / 'by_request.csv')
    lines = ['# DeepSeek-V2-Lite · WildChat 1,600 题累加消融', '',
             '四组均使用真实 BF16 Gate、13 GB 显存采样目标、428 个分层专家槽和同一 Prefill 实现。'
             '无库组以组首前一层的真实残差直接计算各目标层 Gate 分数。最后一组只在预取腾槽时启用概率排序。', '',
             '| 方法 | 题数 | Prefill ms | TTFT ms | Decode ms/Token | TPOT ms | 请求秒 | 按需复制/题 | 预取复制/题 | 总复制/题 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method, s in stats.items():
        lines.append(f"| {LABELS[method]} | {s['requests']} | {s['prefill_ms']:.3f} | {s['ttft_ms']:.3f} | "
                     f"{s['decode_ms_per_token']:.3f} | {s['tpot_ms']:.3f} | {s['request_ms']/1000:.3f} | "
                     f"{s['decode_demand_copies']:.1f} | {s['decode_prefetch_copies']:.1f} | {s['decode_total_copies']:.1f} |")
    if comparisons:
        lines.extend(('', '| 变更 | Decode 差值 ms/Token | 95% 区间 | 请求差值 ms | 95% 区间 |',
                      '|---|---:|---:|---:|---:|'))
        for c in comparisons:
            decode, request = c['decode_ms_per_token'], c['request_ms']
            lines.append(f"| {LABELS[c['before']]} → {LABELS[c['after']]} | {decode['difference']:+.3f} | "
                         f"[{decode['ci_low']:+.3f}, {decode['ci_high']:+.3f}] | {request['difference']:+.3f} | "
                         f"[{request['ci_low']:+.3f}, {request['ci_high']:+.3f}] |")
    lines.extend(('', '模型加载和短测单列。完整请求耗时包含预测和传输的尾部排空。'
                  '各组按同序运行一次，请求间保持暖缓存。平台让出后的下一段重新预热并从已提交题数续跑。'
                  '配对区间按类别内连续 40 题重采样，运行段和采样峰值可在明细中核对。', ''))
    tmp = target / 'summary.tmp'
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    tmp.replace(target / 'summary.md')
    return stats


def run():
    queue.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, stream = queue.cohort()
        if (seal := ROOT / 'complete.json').exists():
            queue.checked_outputs(ROOT, read_json(seal)['files'])
            return
        configs = prepare(rows, stream)
        for method, cfg in configs.items():
            with workspace():
                if queue.accepted('deepseek', method, rows) is None:
                    folder = queue.directory('deepseek', method)
                    first = len(queue.completed_rows(folder, rows, digest(cfg)))
                    queue.progress('deepseek', method, 'waiting_for_gpu', completed=first, total=len(rows))
                    try:
                        run_stage('deepseek', method, cfg)
                        if queue.accepted('deepseek', method, rows) is None:
                            raise ValueError(f'Missing the verified receipt for {method}')
                    except BaseException as error:
                        queue.progress('deepseek', method, 'interrupted', error=repr(error))
                        raise
            report(rows)
        files = ('report/summary.md', 'report/metrics.json', 'report/by_request.csv',
                 'schedule.json', 'REPRODUCE.txt')
        atomic_json(ROOT / 'complete.json', dict(passed=True, requests=len(rows)*len(ARMS),
                    files={name: sha_file(ROOT / name) for name in files}, at=now()))
        with workspace():
            queue.progress('deepseek', None, 'complete', completed=len(rows)*len(ARMS))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'launch', 'run', 'report', 'status', 'worker', 'engine'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(*queue.cohort())
    elif args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        report(queue.cohort()[0])
    elif args.action in ('worker', 'engine'):
        with workspace():
            (worker if args.action == 'worker' else engine)(args.job)
    else:
        path = ROOT / 'status.json'
        print(dict(state=read_json(path) if path.is_file() else None, completed={method: sum(
            1 for _ in (ROOT / 'deepseek' / method / 'requests').glob('*.json')) for method in ARMS}))


if __name__ == '__main__':
    main()
