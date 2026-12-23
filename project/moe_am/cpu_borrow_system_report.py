"""Read-only system report for borrowed CPU inputs and fused accounting.

The underlying receipt and metric audits are reused in a reporting-only scoped
namespace. No source files are modified, and reporting assumes its exclusive
CPU worker as in the existing campaign. All60 trials and12 release seals are
required. Actual outer live.run wall time remains distinct from request_ms.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics

from .common import atomic_json, now, sha_file
from . import cpu_cache_report as base

ROOT = Path('/opt/moe/data/results/deepseek_cpu_borrow_v4/system')
ARMS = ('demand', 'reference', 'borrowed', 'specialized')
MODES = {'demand': 'demand', 'reference': 'background',
         'borrowed': 'background', 'specialized': 'background'}
LABELS = {'demand': '优化LRU按需', 'reference': '优化后台参考',
          'borrowed': '后台＋借用CPU输入', 'specialized': '借用输入＋融合记账'}
COMPARISONS = (('specialized', 'demand'), ('borrowed', 'reference'), ('specialized', 'borrowed'))
BORROW_KEYS = ('borrowed_reveal_vectors', 'borrowed_residual_vectors',
               'noncontiguous_reveal_copies', 'noncontiguous_residual_copies',
               'logical_view_reveal_copies', 'logical_view_residual_copies')
BORROW_MEANS = (*BORROW_KEYS, 'borrowed_reveal_vectors_per_decode', 'borrowed_residual_vectors_per_decode')


@contextmanager
def _namespace():
    names = ('ARMS', 'MODES', 'COMPARISONS')
    previous = {key: getattr(base, key) for key in names}
    base.ARMS, base.MODES, base.COMPARISONS = ARMS, MODES, COMPARISONS
    try:
        yield
    finally:
        for key, value in previous.items():
            setattr(base, key, value)


def collect(root=ROOT):
    with _namespace():
        data = base.collect(root)
    if not data['complete']:
        return data
    for row in data['trials']:
        stats = row.get('borrowed_input_stats')
        if row['arm'] in ('borrowed', 'specialized'):
            if (not isinstance(stats, dict) or set(stats) != set(BORROW_KEYS)
                    or any(type(stats[key]) is not int or stats[key] < 0 for key in BORROW_KEYS)):
                raise ValueError('Six actual borrowed_input_stats integer counters required')
            if (stats['borrowed_reveal_vectors'] != 52 * row['decode_steps']
                    or stats['borrowed_residual_vectors'] != 25 * row['decode_steps']
                    or any(stats[key] != 0 for key in BORROW_KEYS[2:])):
                raise ValueError('Borrowed input coverage differs or an input materialized')
            row.update(stats)
            row['borrowed_reveal_vectors_per_decode'] = stats['borrowed_reveal_vectors'] / row['decode_steps']
            row['borrowed_residual_vectors_per_decode'] = stats['borrowed_residual_vectors'] / row['decode_steps']
        else:
            if stats is not None:
                raise ValueError('Demand/reference arms must not claim borrowed-input execution')
            row.update({key: None for key in BORROW_MEANS})
    return data


def aggregate(data):
    with _namespace():
        by_request, groups, paired = base.aggregate(data)
    for row in by_request:
        trials = [trial for trial in data['trials']
                  if trial['arm'] == row['arm'] and trial['request_id'] == row['request_id']]
        for key in BORROW_MEANS:
            row[key] = base.helpers._optional_mean(trials, key)
    for row in groups:
        requests = [request for request in by_request if request['arm'] == row['arm']]
        for key in BORROW_MEANS:
            row[key] = base.helpers._optional_mean(requests, key)
    return by_request, groups, paired


def report(root=ROOT):
    root = Path(root)
    data = collect(root)
    out = root / 'report'
    out.mkdir(parents=True, exist_ok=True)
    result = {'passed': False, 'complete': False, 'at': now(), 'source_sha256': sha_file(__file__),
              'cache_report_helper_sha256': sha_file(base.__file__),
              'metric_helper_sha256': sha_file(base.metrics.__file__),
              'overlap_helper_sha256': sha_file(base.helpers.__file__)}
    if not data['complete']:
        result.update(status='incomplete', missing=data['missing'], sealed_trial_count=data.get('sealed_trial_count', 0))
        text = '# CPU输入借用与记账系统对照\n\n60次正式请求和12组释放尚未齐全，未发布部分均值。\n'
    else:
        requests, groups, paired = aggregate(data)
        primary = paired['specialized_minus_demand']['actual_trial_wall_ms']
        result.update(passed=True, complete=True, status='measured', trials=60, release_groups=12,
            requests=5, rounds=3, identity=data['identity'], config_sha256=data['config_sha256'],
            mode_by_arm=data['mode_by_arm'], groups=groups, paired=paired, verified=data['verified'],
            setup_evidence=data['setups'], release_receipts=data['release_receipts'],
            cpu_metadata_definition=data['cpu_metadata_definition'],
            cpu_metadata_definition_scope='Configured logical definition, not an allocation/RSS measurement',
            native_generation_and_routing_equal=True, cpu_prediction_candidate_fallback_and_ids_equal=True,
            borrowed_input_coverage_verified=True, materialized_input_count=0,
            primary_comparison='specialized_minus_demand', primary_latency='actual_trial_wall_ms',
            faster_than_fair_lru_with_ci=primary['95ci'][1] < 0,
            timing_scope='actual_trial_wall_ms covers live.run through return/local finally cleanup; request_ms retains its original inner boundary',
            memory_limit_scope='13,000,000,000-byte sampled target; not instantaneous hard isolation',
            accuracy_scope='System trials validate native/prediction equality; complete replay provenance is bound by the run_config evidence, not newly inferred from these5 timing requests')
        base.helpers._csv(out / 'summary.csv', groups)
        base.helpers._csv(out / 'by_request.csv', requests)
        lines = ['# CPU输入借用与记账系统对照', '',
            '四组同轮60次正式请求、12组资源释放；固定5题各3轮。完整实际墙钟先请求内平均，再请求等权。真实路由、生成Token及停止原因一致，三种后台组的候选／回退／Top-6逐事件一致。', '',
            '| 方法 | 外层实际墙钟ms | 原request_ms | decode ms/Token | D2H完整准备ms | 借用分支／残差每Token | CPU RSS/PSS GiB | GPU allocated/reserved GiB | GPU采样峰值GB |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in groups:
            d2h = '未测' if row['d2h_outer_prepare_ms'] is None else f"{row['d2h_outer_prepare_ms']:.3f}"
            borrowed = '不使用' if row['borrowed_reveal_vectors_per_decode'] is None else (
                f"{row['borrowed_reveal_vectors_per_decode']:.0f}/{row['borrowed_residual_vectors_per_decode']:.0f}")
            lines.append(f"| {LABELS[row['arm']]} | {row['actual_trial_wall_ms']:.2f} | {row['request_ms']:.2f} | {row['decode_ms_token']:.3f} | {d2h} | {borrowed} | {row['cpu_rss_bytes']/(1<<30):.3f}/{row['cpu_pss_bytes']/(1<<30):.3f} | {row['gpu_allocated_bytes']/(1<<30):.3f}/{row['gpu_reserved_bytes']/(1<<30):.3f} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
        for left, right in COMPARISONS:
            value = paired[left + '_minus_' + right]['actual_trial_wall_ms']
            lines.extend(['', f"{LABELS[left]}−{LABELS[right]}：{value['mean']:+.2f} ms，2000次请求级配对bootstrap95%区间[{value['95ci'][0]:+.2f}, {value['95ci'][1]:+.2f}] ms。"])
        lines.extend(['', '主比较区间上界低于0，支持本轮快于优化LRU。' if result['faster_than_fair_lru_with_ci'] else '本轮尚未证明后台预测快于优化LRU。', '',
            '借用组的实际计数必须为每decode Token 52个分支、25个残差，四项非连续／逻辑视图materialization计数均为0；参考和LRU不运行借用路径，相关项留空。',
            '外层actual_trial_wall_ms包含真实函数返回和局部收尾，旧request_ms独立保留；CPU-ready交付、在线维护及尾部排空没有移出成本。',
            'CPU/GPU/pinned内存沿用实际测量，setup来源及SHA保留；CPU metadata逻辑定义不是实测分配。各组GPU专家payload仅按实际setup核对固定256槽、4,429,185,024字节，不能据此宣称所有内存成本为零。',
            'D2H内部区间与完整prepare墙钟分开，CPU缓存获取墙钟不是GPU实际等待；重叠分项不相加当作端到端因果开销。准确率完整回放证据从本轮配置收据引用，不能把5题系统计时当作50题准确率新评估。'])
        text = '\n'.join(lines) + '\n'
    (out / 'summary.md').write_text(text)
    atomic_json(out / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    arguments = parser.parse_args()
    value = report(arguments.root)
    print(json.dumps({key: item for key, item in value.items() if key != 'verified'}, ensure_ascii=False))
