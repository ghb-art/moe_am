"""Replay the requested Qwen groups against native prefill-following decode routes."""

from argparse import ArgumentParser
from itertools import groupby, pairwise
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import fmean

from . import qwen36_grouped_cpu as base, qwen36_residual_adapt as reference, qwen36_spec as spec
from .common import atomic_json, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .grouped_budget_compare import forecast_quality, interval
from .paper_wildchat_supervisor import budget


ROOT = spec.ROOT.with_name('qwen36_group_accuracy_v1')
TARGETS = tuple(range(spec.LAYERS))
BOUNDARIES = (0, 3, 6, 9, 12, 15, 18, 21, 25, 29, 33, 37, 40)
GROUPS = tuple(tuple(range(start, end)) for start, end in pairwise(BOUNDARIES))
# The embedding is carried in its own slot following the 40 native Gate inputs.
EMBEDDING = spec.LAYERS
SOURCES = {EMBEDDING if group[0] == 0 else group[0] - 1: i for i, group in enumerate(GROUPS)}
SOURCE_FOR = {layer: source for source, group in zip(SOURCES, GROUPS, strict=True) for layer in group}
SCALE = 0.5
SEED = 17


class Scorer(base.Scorer):
    def table(self, residual, attention, ffn, *, key_cache=None, scores_cache=None):
        torch = self.torch
        if key_cache is None:
            keys = [self.key(self.project(group[0], residual[..., source, :]))[0]
                    for source, group in zip(SOURCES, GROUPS, strict=True)]
            key_cache = torch.stack(keys, dim=-2)
        # From the token embedding: a0, a0+m0+a1, a0+m0+a1+m1+a2.
        end = len(GROUPS[0])
        pieces = torch.cat((attention[..., :1, :].float(),
                            ffn[..., :end - 1, :].float() + attention[..., 1:end, :].float()), dim=-2)
        prefix = pieces.cumsum(dim=-2)
        deltas = []
        for layer in TARGETS:
            if layer < end:
                delta = self.project(layer, prefix[..., layer, :], round_gain=False)
            else:
                anchor = (self.project(layer, residual[..., SOURCE_FOR[layer], :]) if scores_cache is None
                          else scores_cache[layer])
                delta = self.project(layer, residual[..., layer, :]) - anchor
            deltas.append(delta)
        delta = torch.stack(deltas, dim=-2)
        valid = key_cache.square().sum(-1).gt(0).all(-1) & delta.isfinite().all(dim=(-1, -2))
        return key_cache, delta, valid


class FineHistory(base.FineHistory):
    __init__ = rebind(base.FineHistory.__init__, GROUPS=GROUPS, TARGETS=TARGETS)


class Prediction(base.Prediction):
    __init__ = rebind(base.Prediction.__init__, GROUPS=GROUPS, TARGETS=TARGETS)

    def forecast(self, step, source, value):
        group = SOURCES[source]
        layers = GROUPS[group]
        where = slice(layers[0], layers[-1] + 1)
        scores = self.scorer.scores_from_anchor(layers, value)
        key, valid = self.scorer.key(scores[0])
        self.keys[group].copy_(key)
        self.scores[where].copy_(scores)
        coordinate = None
        if bool(valid):
            coordinate, delta = self.bank.match(group, key, self.rid, self.group, step)
            scores = scores + SCALE * delta[where]
        ranked = self.scorer.ranked(scores).tolist()
        return list(zip(layers, ranked, [coordinate] * len(layers), strict=True))


def weights():
    from safetensors import safe_open

    torch, matrices, gains, epsilon = reference.weights()
    index = read_json(spec.MODEL_PATH / 'model.safetensors.index.json')['weight_map']
    for layer in (0, 1):
        prefix = f'model.language_model.layers.{layer}.'
        key = prefix + 'mlp.gate.weight'
        with safe_open(spec.MODEL_PATH / index[key], framework='pt', device='cpu') as shard:
            value = shard.get_tensor(key)
            if value.dtype != torch.bfloat16 or value.shape != matrices[layer].shape:
                raise ValueError(f'Qwen layer {layer} has unexpected native Gate weights')
            matrices[layer].copy_(value)
    return torch, matrices, gains, epsilon


def fold_ids(traces, pilot):
    remaining = sorted(set(traces) - set(pilot))
    Random(SEED).shuffle(remaining)
    folds = [list(pilot), *(remaining[i:i + 5] for i in range(0, len(remaining), 5))]
    if len(folds) != 10 or any(len(fold) != 5 for fold in folds):
        raise ValueError('Expected ten disjoint five-request Qwen folds')
    return folds


def load_records(items, torch):
    from safetensors import safe_open

    from .qwen36_evaluate import load_record

    records = {}
    for item in items:
        row = load_record(item)
        with safe_open(item['trace_path'], framework='pt', device='cpu') as stream:
            embedding = stream.get_tensor('embedding')
        z, a, m = (row[key] for key in ('router_residual', 'a', 'ffn'))
        if (embedding.dtype != torch.bfloat16 or embedding.shape != (row['n_decode'], spec.HIDDEN)
                or not torch.equal((embedding + a[:, 0]).view(torch.uint16), z[:, 0].view(torch.uint16))
                or not torch.equal(((z[:, :-1] + m[:, :-1]) + a[:, 1:]).view(torch.uint16),
                                   z[:, 1:].view(torch.uint16))):
            raise ValueError(f'Qwen embedding or BF16 residual chain differs for {row["id"]}')
        row['state'] = torch.cat((z, embedding[:, None, :]), dim=1)
        del row['router_residual'], row['router_logits']
        records[row['id']] = row
    return records


def build_bank(scorer, coords, records):
    keys, deltas = [], []
    for rid, same_request in groupby(coords, key=itemgetter(0)):
        row = records[rid]
        steps = [step for _, step in same_request]
        key, delta, valid = scorer.table(*(row[field][steps] for field in ('state', 'a', 'ffn')))
        if not bool(valid.all()):
            raise ValueError(f'Invalid Qwen historical projection for {rid}')
        keys.append(key)
        deltas.append(delta)
    return (scorer.torch.cat(keys).transpose(0, 1).contiguous(), scorer.torch.cat(deltas)), coords


def replay(row, prediction, sources, targets):
    events = {}
    selected = {}
    for step, (state, a, m) in enumerate(zip(row['state'], row['a'], row['ffn'], strict=True)):
        for source in sources:
            for target, ids, match, *_ in prediction.forecast(step, source, state[source]):
                if (step, target) in events or len(ids) != spec.TOP_K:
                    raise ValueError('Expected one complete Qwen Top-8 prediction per target')
                events[step, target] = ids
                selected[step, target] = match
        prediction.commit(step, state, a, m)
    truth = row['expert_ids'].tolist()
    quality = forecast_quality(events, truth, targets, spec.TOP_K)
    hits = {(step, layer): len(set(ids).intersection(truth[step][layer]))
            for (step, layer), ids in events.items()}
    return quality, hits, selected


def groups_for_request(quality, hits, selected, count):
    result = []
    for source, layers in zip(SOURCES, GROUPS, strict=True):
        width = len(layers) * spec.TOP_K
        summed = [sum(hits[step, layer] for layer in layers) for step in range(count)]
        # Every target in a group must use the same selected history coordinate.
        if any(len({selected[step, layer] for layer in layers}) != 1 for step in range(count)):
            raise ValueError('Qwen group changed history coordinate within a token')
        result.append(dict(layers=layers, source='embedding' if source == EMBEDDING else source,
                           recall=100 * fmean(hit / width for hit in summed[1:]),
                           token_at_least_75=100 * fmean(4 * hit >= 3 * width for hit in summed[1:]),
                           token_all_correct=100 * fmean(hit == width for hit in summed[1:]),
                           cold_recall=100 * summed[0] / width,
                           fallback=100 * fmean(selected[step, layers[0]] is None for step in range(1, count))))
    paired = 100 * fmean(hits[step, layer] / spec.TOP_K
                         for step in range(1, count) for layer in spec.TARGETS)
    return dict(quality, groups=result, shared_recall=paired)


def report(root, result):
    s = result['summary']
    lines = ['# Qwen3.6 十二组预测准确率', '',
             '使用既有 50 条 GSM8K 原生轨迹，按请求分十折。每折从另外 45 条真实轨迹抽取 384 条粗库记录，'
             '细库为 LRU64，只提交已完成的真实 Token。首组使用 embedding，其余组使用组前一层真实残差。'
             '沿用 Qwen 当前的 0.5 残差缩放。主统计排除每题首个 decode。', '',
             f"物理层 0–39 的分组 Recall@8 为 **{s['grouped_all_recall']:.2f}%**。"
             f"共同物理层 2–39 的单层和分组 Recall@8 分别是 **{s['single_shared_recall']:.2f}%** 和 "
             f"**{s['grouped_shared_recall']:.2f}%**。", '',
             '| 目标物理层 | 触发输入 | Recall@8 | Token 达到 75% | Token 整组全中 | 首个 decode Recall@8 |',
             '|---|---|---:|---:|---:|---:|']
    for g in s['groups']:
        first, last = g['layers'][0], g['layers'][-1]
        source = 'Embedding' if g['source'] == 'embedding' else f"第 {g['source']} 层残差"
        lines.append(f"| {first}–{last} | {source} | {g['recall']:.2f}% | {g['token_at_least_75']:.2f}% | "
                     f"{g['token_all_correct']:.2f}% | {g['cold_recall']:.2f}% |")
    lines.extend(['', '整组召回是该组实际路由专家中被预测覆盖的比例。各请求等权，区间描述本批轨迹。'
                  '真实预取就绪及 decode 时延需要独立的实机测量。', ''])
    (root / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')


def run():
    import torch

    from .qwen36_evaluate import manifest_items

    execution = spec.EXECUTION.with_name(ROOT.name)
    budget(4 << 20, root=ROOT, execution=execution)
    torch.set_num_threads(1)
    manifest = spec.ROOT / 'trace_manifest.json'
    pilot_path = reference.ROOT / 'pilot.json'
    pilot = read_json(pilot_path)
    if (pilot['chosen']['design'], pilot['chosen']['scale'], pilot['history_manifest_sha256']) != (
            'one_layer', SCALE, sha_file(manifest)):
        raise ValueError('Qwen reference and established residual scale differ')
    _, items = manifest_items(manifest)
    records = load_records(items, torch)
    folds = fold_ids(records, pilot['requests'])
    setup = weights()
    ref = reference.implementation('one_layer', SCALE)
    single = reference.from_weights(ref.Scorer, setup)
    grouped = reference.from_weights(Scorer, setup)
    config = dict(model=spec.REPO, revision=spec.REVISION, dataset='GSM8K', trace_manifest_sha256=sha_file(manifest),
                  pilot_sha256=sha_file(pilot_path), folds=folds, scale=SCALE, coarse=base.COARSE, fine=base.FINE,
                  top_k=spec.TOP_K, seed=SEED, groups=GROUPS,
                  sources=['embedding' if source == EMBEDDING else source for source in SOURCES],
                  source_sha256=sha_file(Path(__file__)))
    ROOT.mkdir(parents=True, exist_ok=True)
    atomic_json(ROOT / 'config.json', config)
    results = []
    with torch.inference_mode():
        for n, fold in enumerate(folds):
            heldout_groups = {records[rid]['document_group'] for rid in fold}
            history = [r for r in items if r['document_group'] not in heldout_groups and r['id'] not in fold]
            if len(history) != 45 or len(heldout_groups) != 5:
                raise ValueError('Qwen coarse and test documents overlap')
            coords = base.choose_history(history)
            first = ref.History(single, build_bank(single, coords, records))
            second = FineHistory(grouped, build_bank(grouped, coords, records))
            for rid in fold:
                row = records[rid]
                args = (None, rid, row['document_group'])
                old, _, _ = replay(row, ref.Prediction('ours', single, first, *args), ref.sources, spec.TARGETS)
                new, hits, selected = replay(row, Prediction('ours', grouped, second, *args), SOURCES, TARGETS)
                results.append(dict(id=rid, fold=n, decode_steps=row['n_decode'], single=old,
                                    grouped=groups_for_request(new, hits, selected, row['n_decode'])))
            if n == 0 and abs(fmean(r['single']['recall'] for r in results) - pilot['chosen']['recall']) > 1e-9:
                raise ValueError('Current Qwen single-layer reference failed to reproduce the sealed pilot')
            print(f'Fold {n + 1}/10 complete ({len(results)}/50 requests)', flush=True)
    if torch.cuda.is_initialized() or len({row['id'] for row in results}) != len(records):
        raise RuntimeError('Incomplete CPU replay or unexpected CUDA initialization')
    groups = []
    for i in range(len(GROUPS)):
        rows = [row['grouped']['groups'][i] for row in results]
        groups.append(dict(rows[0], **{key: fmean(row[key] for row in rows) for key in
                                      ('recall', 'token_at_least_75', 'token_all_correct', 'cold_recall', 'fallback')}))
    summary = dict(grouped_all_recall=fmean(r['grouped']['recall'] for r in results),
                   grouped_shared_recall=fmean(r['grouped']['shared_recall'] for r in results),
                   single_shared_recall=fmean(r['single']['recall'] for r in results),
                   shared_difference=interval([('gsm8k', r['grouped']['shared_recall'] - r['single']['recall'])
                                               for r in results]),
                   main_steps=sum(r['decode_steps'] - 1 for r in results), groups=groups)
    result = dict(config_sha256=sha_file(ROOT / 'config.json'), summary=summary, requests=results)
    budget(4 << 20, root=ROOT, execution=execution)
    atomic_json(ROOT / 'results.json', result)
    report(ROOT, result)
    print((ROOT / 'summary.md').read_text(), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'report'))
    if parser.parse_args().action == 'run':
        run()
    else:
        print((ROOT / 'summary.md').read_text(), end='')


if __name__ == '__main__':
    main()
