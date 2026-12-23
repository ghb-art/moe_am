"""Read-only-source audit of red heatmap rows; no model or GPU execution."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import math
from pathlib import Path
import struct

from .common import atomic_json, now, read_json, sha_file, BusinessBusy

STUDY = Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
SOURCE = STUDY/'report_token_complete150_k61_v1'
ROOT = STUDY/'red_request_audit_v1'
EXECUTION = Path('/opt/moe/data/execution/deepseek_temporal_red_request_audit_v1')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 4 << 20:
        raise RuntimeError('Red-row audit exceeds4MiB')
    used = tree_bytes(Path('/opt/moe/data/results'))+tree_bytes(Path('/opt/moe/data/execution'))
    if used+additional > 32 << 30 or shutil.disk_usage(STUDY).free < (20 << 30)+additional:
        raise RuntimeError('Existing result/disk reserve reached')


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def periodic_tail(seq):
    for period in range(1, 9):
        start = len(seq)-period
        while start > 0 and seq[start-1] == seq[start-1+period]:
            start -= 1
        length = len(seq)-start
        if length >= max(16, 4*period):
            return start, period, length
    return None


def decoder():
    tokenizer = read_json(MODEL/'tokenizer.json')
    reverse = {v: k for k, v in tokenizer['model']['vocab'].items()}
    reverse.update({x['id']: x['content'] for x in tokenizer.get('added_tokens', [])})
    bs = list(range(33, 127))+list(range(161, 173))+list(range(174, 256))
    cs = bs.copy()
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256+len(cs)-188)
    # ByteLevel's original printable set has188members.
    mapping = {chr(c): b for b, c in zip(bs, cs)}
    def decode(ids):
        text = ''.join(reverse[i] for i in ids)
        return bytes(mapping[c] for c in text).decode('utf-8', errors='replace')
    return decode


class RawTrace:
    def __init__(self, path):
        self.stream = Path(path).open('rb')
        size = struct.unpack('<Q', self.stream.read(8))[0]
        import json
        self.header = json.loads(self.stream.read(size))
        self.base = 8+size
        self.cache = {}

    def ints(self, key):
        h = self.header[key]
        if h['dtype'] != 'I64':
            raise ValueError('Expected original I64 coordinates')
        begin, end = h['data_offsets']
        self.stream.seek(self.base+begin)
        return list(struct.unpack('<'+str((end-begin)//8)+'q', self.stream.read(end-begin)))

    def vector(self, field, t, layer):
        key = field, t, layer
        if key not in self.cache:
            h = self.header[field]
            if h['dtype'] != 'BF16' or h['shape'] != [64, 27, 2048]:
                raise ValueError('Expected original nativeBF16 branch shape')
            offset = self.base+h['data_offsets'][0]+((t*27+layer)*2048)*2
            self.stream.seek(offset)
            words = struct.unpack('<2048H', self.stream.read(4096))
            vector = struct.unpack('<2048f', struct.pack('<2048I', *(w << 16 for w in words)))
            norm = math.sqrt(math.fsum(x*x for x in vector))
            if not all(math.isfinite(x) for x in vector) or not math.isfinite(norm) or norm == 0:
                raise ValueError('Numerically invalid audited vector')
            self.cache[key] = vector, norm
        return self.cache[key]

    def close(self):
        self.stream.close()
        self.cache.clear()


def worker():
    ROOT.mkdir(parents=True, exist_ok=True)
    budget(2 << 20)
    pub = read_json(SOURCE/'publication.json')
    for name, expected in pub['outputs'].items():
        if sha_file(SOURCE/name) != expected:
            raise ValueError('Sealed source output changed')
    with (SOURCE/'token_index.csv').open() as stream:
        index = list(csv.DictReader(stream))
    with (SOURCE/'token_lags.csv').open() as stream:
        cells = list(csv.DictReader(stream))
    lookup = {(x['request_id'], int(x['decode_step']), x['branch'], int(x['lag'])):
              float(x['mean_cosine']) for x in cells}
    decode = decoder()
    summaries, flagged, examples, alignment = [], [], [], []
    metas = {}
    for item in pub['sources']:
        if sha_file(item['metadata_path']) != item['metadata_sha256']:
            raise ValueError('Original request metadata changed')
        meta = read_json(item['metadata_path'])
        metas[item['id']] = meta
        seq = meta['generated_token_ids'][:64]
        trace = RawTrace(item['trace_path'])
        try:
            good = (trace.ints('input_token_ids') == seq
                and trace.ints('next_token_ids') == meta['generated_token_ids'][1:65]
                and trace.ints('decode_steps') == list(range(64))
                and trace.ints('absolute_positions') == list(range(meta['prompt_length'], meta['prompt_length']+64)))
        finally:
            trace.close()
        cache = [x['sequence_length'] for x in meta['cache_checks']]
        cache_ok = cache == list(range(meta['prompt_length'], meta['prompt_length']+65))
        if not good or not cache_ok:
            raise ValueError('Token/position/cache sequence alignment failed: '+item['id'])
        alignment.append({'request_id': item['id'], 'token_position_equal': good, 'cache_length_increments': cache_ok})
        tail = periodic_tail(seq)
        item_rows = [x for x in index if x['request_id'] == item['id']]
        row = {'request_id': item['id'], 'plot_rows': ','.join(x['trajectory_id'] for x in item_rows),
               'unique_consumed_ids': len(set(seq)), 'stop_reason': meta['stop_reason'],
               'period': tail[1] if tail else '', 'repeat_start_decode': tail[0] if tail else '',
               'repeat_length': tail[2] if tail else '',
               'pattern': decode(seq[tail[0]:tail[0]+tail[1]]) if tail else ''}
        for branch in ('attention', 'moe'):
            values = [float(x['mean_cosine']) for x in cells if x['request_id'] == item['id'] and x['branch'] == branch]
            row[branch+'_mean'] = math.fsum(values)/len(values)
        summaries.append(row)
        if tail:
            flagged.append(row)
            examples.append({'request_id': item['id'], 'prompt': decode(meta['input_ids']),
                'generation': decode(meta['generated_token_ids']), 'generated_token_ids': meta['generated_token_ids'],
                'period': tail[1], 'repeat_start_decode': tail[0], 'consumed_repeat_length': tail[2]})
    write_csv(ROOT/'request_summary.csv', summaries)
    write_csv(ROOT/'flagged_requests.csv', flagged)
    atomic_json(ROOT/'generation_examples.json', examples)
    flagged_ids = {x['request_id'] for x in flagged}
    profiles = []
    for branch in ('attention', 'moe'):
        for group in ('all75', 'exclude_flagged_posthoc'):
            for lag in (1, 2, 11, 21, 31, 41, 51, 61):
                values = [float(x['mean_cosine']) for x in cells if x['branch'] == branch
                          and int(x['lag']) == lag and (group == 'all75' or x['request_id'] not in flagged_ids)]
                profiles.append({'population': group, 'branch': branch, 'lag': lag,
                    'token_rows': len(values), 'requests': len(values)//2,
                    'mean_cosine': math.fsum(values)/len(values)})
    write_csv(ROOT/'profile_with_without_repetition.csv', profiles)
    cases = {'gsm8k:test:203': [(63, k) for k in (1, 2, 16, 32, 61)]+[(62, 2)],
             'gsm8k:test:350': [(63, k) for k in (1, 2, 16, 32, 61)]+[(62, 2)],
             'gsm8k:test:464': [(63, k) for k in (1, 6, 12, 61)],
             'gsm8k:test:239': [(63, k) for k in (1, 61)]}
    checks = []
    for rid, pairs in cases.items():
        item = next(x for x in pub['sources'] if x['id'] == rid)
        if sha_file(item['trace_path']) != item['trace_sha256']:
            raise ValueError('Original audited trace SHA changed')
        trace = RawTrace(item['trace_path'])
        try:
            for t, lag in pairs:
                for branch, field in (('attention', 'a'), ('moe', 'ffn')):
                    cosines, identical = [], 0
                    for layer in range(1, 27):
                        a, an = trace.vector(field, t, layer)
                        b, bn = trace.vector(field, t-lag, layer)
                        cosines.append(math.fsum(x*y for x, y in zip(a, b))/(an*bn))
                        identical += a == b
                    mean = math.fsum(cosines)/26
                    saved = lookup[rid, t, branch, lag]
                    checks.append({'request_id': rid, 'decode_step': t, 'branch': branch,
                        'lag': lag, 'scalar_mean_cosine': mean, 'stored_cosine': saved,
                        'absolute_error': abs(mean-saved), 'min_layer_cosine': min(cosines),
                        'max_layer_cosine': max(cosines), 'layers_over_099': sum(x > .99 for x in cosines),
                        'bitwise_identical_layers': identical})
        finally:
            trace.close()
    max_error = max(x['absolute_error'] for x in checks)
    if max_error > 1e-12:
        raise ValueError('Independent rawBF16/math.fsum audit failed')
    write_csv(ROOT/'independent_raw_vector_checks.csv', checks)
    audit = {'passed': True, 'at': now(), 'requests_checked': len(alignment), 'alignment': alignment,
        'periodic_tail_rule': 'minimalperiod1..8; tail>=16tokens and>=4cycles; diagnosticposthoc',
        'flagged_request_count': len(flagged), 'flagged_ids': sorted(flagged_ids),
        'independent_cells': len(checks), 'independent_raw_layer_pairs': len(checks)*26,
        'max_abs_error': max_error,
        'two_top_generations_identical': metas['gsm8k:test:203']['generated_token_ids'] == metas['gsm8k:test:350']['generated_token_ids'],
        'hooks_off_reexecution_performed': False, 'model_execution': False,
        'source_publication_sha256': sha_file(SOURCE/'publication.json'),
        'source_sha256': sha_file(__file__)}
    atomic_json(ROOT/'audit.json', audit)
    lines = ['# 红色请求核查', '',
        '最突出的红行T0045/46、T0067/68来自gsm8k:test:203、350。两题从decode4到63共60步交替使用“1”和“.”，并在达到长度上限后停止。',
        '同一循环相位（偶数间隔）的输出余弦非常高，异相位较低；远到循环开始前仍会下降，符合重复生成造成周期条纹的特征。',
        '另外检测到gsm8k:test:464的6Token周期重复。规则只用于事后诊断，未删原始样本或修改主图。',
        f'75个请求的消费Token、下一个Token、实际decode与绝对位置均对齐，缓存长度逐步增加。独立抽4请求{len(checks)}格、{len(checks)*26}层配对，最大误差{max_error:.3g}。',
        '未发现上述索引、padding、自配对或26层聚合错误。YlOrRd中段本来偏暖，视觉偏红不等于每格接近1。',
        '生成重复是本批数据的质量问题，不能把循环形成的高相似度直接当作正常文本的普遍长程规律。',
        '去重复组仅作事后敏感性分析，不能替代原始主结果；其结果见profile_with_without_repetition.csv。',
        '本次没有运行模型、逐请求关闭hook重现或干预循环，因此不声称已确定循环的全部底层原因，也不宣称排除了所有forward实现问题。', '',
        '| 请求 | 图中行 | 周期 | 开始decode | 重复长度 | 循环文本 |',
        '|---|---|---:|---:|---:|---|']
    for row in flagged:
        pattern = repr(row['pattern']).replace('|', '\\|')
        lines.append(f"| {row['request_id']} | {row['plot_rows']} | {row['period']} | {row['repeat_start_decode']} | {row['repeat_length']} | {pattern} |")
    (ROOT/'summary.md').write_text('\n'.join(lines)+'\n')
    outputs = [p for p in ROOT.iterdir() if p.is_file() and p.name != 'publication.json']
    atomic_json(ROOT/'publication.json', {'passed': True, 'at': now(), 'source_sha256': sha_file(__file__),
        'source_publication_sha256': audit['source_publication_sha256'], 'model_execution': False,
        'outputs': {p.name: sha_file(p) for p in outputs}})
    budget()


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    previous = base.ROOT, base.EXECUTION, base.space
    base.ROOT, base.EXECUTION, base.space = ROOT, EXECUTION, budget
    try:
        with base.guarded() as guard:
            yield guard
    finally:
        base.ROOT, base.EXECUTION, base.space = previous


def run():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    budget(2 << 20)
    source_hash = sha_file(__file__)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EXECUTION, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'OPENBLAS_NUM_THREADS=1', 'python3', '-m', 'moe_am.temporal_red_audit', '--worker']
            while True:
                try:
                    attempt = run_cpu_container(monitor, argv, label='temporal-red-audit')
                    break
                except BusinessBusy:
                    monitor.rearm()
    if sha_file(__file__) != source_hash:
        raise ValueError('Audit source changed during execution')
    atomic_json(ROOT/'release.json', {'passed': True, 'at': now(), 'attempt': str(attempt),
        'publication_sha256': sha_file(ROOT/'publication.json'), 'source_sha256': source_hash})
    print(ROOT/'summary.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    worker() if args.worker else run()
