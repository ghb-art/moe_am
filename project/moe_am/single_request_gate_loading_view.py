"""Read-only, single-request loading counts from sealed real executions.

No Torch, GPU initialization, model generation or old result mutation.
"""
from pathlib import Path
from collections import Counter
import csv
import gzip
import hashlib
import json
import shutil


SOURCE = Path('/opt/moe/data/results/deepseek_speculating_experts_v1/optimized_controls/timing')
OUTPUT = Path('/opt/moe/data/results/deepseek_single_request_gate_loading_v1')
REQUEST = 'gsm8k:test:642'
METHODS = ('optimized_lru', 'optimized_local')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if (tree_bytes(Path('/opt/moe/data/results')) + tree_bytes(Path('/opt/moe/data/execution'))
            + (512 << 10) > (36 << 30)):
        raise RuntimeError('Global result budget reached')
    if shutil.disk_usage(SOURCE).free - (512 << 10) < (20 << 30):
        raise RuntimeError('Disk reserve reached')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs, layer_rows, totals, generated = {}, [], {}, []
    for method in METHODS:
        path = SOURCE / f'0_642_{method}.json.gz'
        inputs[str(path)] = sha(path)
        with gzip.open(path, 'rt') as stream:
            result = json.load(stream)
        assert result['id'] == REQUEST and result['round'] == 0
        assert result['decode_steps'] == 64
        assert result['native_generation_verified'] and result['native_routes_verified']
        generated.append(result['generated_token_ids'])
        events = [r for r in result['demand_events'] if r['phase'] == 'decode']
        copies = [r for r in result['transfers'] if r['phase'] == 'decode']
        demand = Counter((r['step'], r['layer'], r['expert'])
                         for r in copies if r['kind'] == 'demand')
        missing = Counter((r['step'], r['layer'], r['expert'])
                          for r in events if r['state_before_acquire'] == 'missing')
        assert demand == missing and all(n == 1 for n in demand.values())
        assert len(events) == 64 * 26 * 6
        assert len(copies) == result['decode_physical_copies']
        for step in range(64):
            for layer in range(1, 27):
                ee = [r for r in events if (r['step'], r['layer']) == (step, layer)]
                cc = [r for r in copies if (r['step'], r['layer']) == (step, layer)]
                states = Counter(r['state_before_acquire'] for r in ee)
                assert len(ee) == len({r['expert'] for r in ee}) == 6
                assert set(states) <= {'ready', 'inflight', 'missing'}
                row = dict(request_id=REQUEST, round=0, method=method,
                           decode_step=step, physical_layer=layer, actual_expert_demands=6,
                           ready_at_individual_acquire=states['ready'],
                           inflight_at_individual_acquire=states['inflight'],
                           demand_copies_after_native_gate=sum(r['kind'] == 'demand' for r in cc),
                           prefetch_copies_started_for_this_target=sum(r['kind'] == 'prefetch' for r in cc))
                assert (row['ready_at_individual_acquire'] + row['inflight_at_individual_acquire']
                        + row['demand_copies_after_native_gate']) == 6
                layer_rows.append(row)
        totals[method] = dict(ready=sum(r['state_before_acquire'] == 'ready' for r in events),
                              inflight=sum(r['state_before_acquire'] == 'inflight' for r in events),
                              demand=sum(r['kind'] == 'demand' for r in copies),
                              prefetch=sum(r['kind'] == 'prefetch' for r in copies),
                              total_copies=len(copies), request_ms=result['request_ms'],
                              decode_ms=result['decode_ms'])
    assert generated[0] == generated[1]
    steps = []
    for step in range(64):
        row = dict(request_id=REQUEST, round=0, decode_step=step, actual_expert_demands=156)
        for method in METHODS:
            pp = [r for r in layer_rows if r['method'] == method and r['decode_step'] == step]
            for key in ('ready_at_individual_acquire', 'inflight_at_individual_acquire',
                        'demand_copies_after_native_gate', 'prefetch_copies_started_for_this_target'):
                row[method + '_' + key] = sum(r[key] for r in pp)
        steps.append(row)
    write_csv(OUTPUT / 'by_decode_step.csv', steps)
    write_csv(OUTPUT / 'by_decode_step_layer.csv', layer_rows)
    report = ['# 单请求：真实Gate之后的专家加载', '',
              '请求gsm8k:test:642，第0轮，两方法各一次原有真实运行；相同输入及生成Token，不是多请求或多轮均值。',
              '排除prefill，64次真实decode，物理MoE层1–26，每层Top-6，每步156次专家需求；dense0不计入。', '',
              '口径：demand为真实Gate专家ID已交付CPU之后，为执行本层而新发起的实际物理复制。',
              'ready/inflight是每个专家各自acquire时的状态，并非所有专家在同一个Gate时点的快照。',
              '实现逐专家acquire→提交计算，再处理下一个专家；不是先搬完六个，再开始整个m。',
              '所以这些记录能回答“本层执行需要多少新按需搬运”，不能给出Gate完成至首个MoE kernel开始这一区间的精确复制完成数。',
              'prefetch是本Token/目标层实际发起的全部预取复制，可能未被真实Top-6选中，或取用时尚未完成；不得直接当作及时就绪数。', '',
              '| decode步 | LRU新按需搬运 | 我们新按需搬运 | 我们取用时仍在途 | 我们取用时已就绪 | 本步预取复制 |',
              '|---:|---:|---:|---:|---:|---:|']
    for r in steps:
        report.append('| ' + ' | '.join(str(r[k]) for k in (
            'decode_step', 'optimized_lru_demand_copies_after_native_gate',
            'optimized_local_demand_copies_after_native_gate',
            'optimized_local_inflight_at_individual_acquire',
            'optimized_local_ready_at_individual_acquire',
            'optimized_local_prefetch_copies_started_for_this_target')) + ' |')
    report += ['', '逐层全部1664个Token×层状态/方法见by_decode_step_layer.csv。',
               '新搬运、在途、已就绪三项相加为156；预取复制单列，不能再加进真实需求156中。']
    (OUTPUT / 'summary.md').write_text('\n'.join(report) + '\n')
    result = dict(passed=True, source_request=REQUEST, round=0, unique_requests=1,
                  actual_executions_reused=2, new_model_runs=0, decode_steps=64, layers=26,
                  source_sha256=inputs, totals=totals, same_generated_token_ids=True,
                  outputs={str(p): sha(p) for p in OUTPUT.iterdir() if p.suffix in ('.csv', '.md')},
                  source_script=str(Path(__file__)), source_script_sha256=sha(Path(__file__)),
                  limitations=['State sampled at individual expert acquire, not common Gate checkpoint',
                               'No exact native Gate-completion to first-MoE-kernel timing in these files'])
    (OUTPUT / 'complete.json').write_text(json.dumps(result, indent=2) + '\n')
    assert tree_bytes(OUTPUT) < (512 << 10)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
