"""Readable per-layer tables for every decode iteration of one sealed request."""
import csv
import hashlib
import json
from pathlib import Path

from .single_request_gate_loading_view import OUTPUT, sha, write_csv


def main():
    source = OUTPUT / 'by_decode_step_layer.csv'
    prior = json.loads((OUTPUT / 'complete.json').read_text())
    assert sha(source) == prior['outputs'][str(source)]
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(r['method'], int(r['decode_step']), int(r['physical_layer'])): r for r in rows}
    assert len(indexed) == 2 * 64 * 26
    names = {'new': 'demand_copies_after_native_gate',
             'inflight': 'inflight_at_individual_acquire',
             'ready': 'ready_at_individual_acquire',
             'prefetch': 'prefetch_copies_started_for_this_target'}
    text = ['# 单请求：每次decode迭代、每个物理层', '',
            '固定请求gsm8k:test:642，第0轮；以下每个数字对应一个实际Token×物理层，不是跨层平均或求和。',
            '共64次decode、每次26个MoE层，每方法1664行。物理层0是dense FFN，不在本表。', '',
            '新按需搬运：真实Gate确定专家之后，为执行本层新发起的物理复制。',
            '在途/就绪：逐个真实专家在acquire时的状态，不是统一Gate时点快照。',
            '当前逐专家获取后计算，不存在所有复制都发生在整个m开始前的保证。',
            '每层“我们新搬＋我们在途＋我们就绪＝6”。预取复制单列，不能与这六次需求相加。', '']
    outputs = []
    for step in range(64):
        text += [f'## decode步 {step}', '',
                 '| 物理层 | LRU新搬 | 我们新搬 | 我们在途 | 我们就绪 | 我们预取复制 |',
                 '|---:|---:|---:|---:|---:|---:|']
        for layer in range(1, 27):
            a = indexed['optimized_lru', step, layer]
            b = indexed['optimized_local', step, layer]
            assert sum(int(b[names[k]]) for k in ('new', 'inflight', 'ready')) == 6
            text.append('| ' + ' | '.join(str(x) for x in (
                layer, a[names['new']], b[names['new']], b[names['inflight']],
                b[names['ready']], b[names['prefetch']])) + ' |')
        text.append('')
    path = OUTPUT / 'all_iterations_by_layer.md'
    path.write_text('\n'.join(text) + '\n');outputs.append(path)
    for method, metric, filename in (
        ('optimized_lru', 'new', 'lru_new_copies_layer_by_step.csv'),
        ('optimized_local', 'new', 'our_new_copies_layer_by_step.csv'),
        ('optimized_local', 'inflight', 'our_inflight_layer_by_step.csv'),
        ('optimized_local', 'ready', 'our_ready_layer_by_step.csv')):
        matrix = []
        for layer in range(1, 27):
            row = dict(physical_layer=layer)
            row.update({f'decode_{step}': int(indexed[method, step, layer][names[metric]])
                        for step in range(64)})
            matrix.append(row)
        path = OUTPUT / filename
        write_csv(path, matrix);outputs.append(path)
    result = dict(passed=True, unique_requests=1, decode_iterations=64, physical_moe_layers=26,
                  per_method_token_layer_cells=1664,
                  source_csv_sha256=sha(source), source_script_sha256=sha(Path(__file__)),
                  outputs={str(p): sha(p) for p in outputs})
    (OUTPUT / 'layer_tables_complete.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
