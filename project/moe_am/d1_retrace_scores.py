"""Recompute top-k expert coverage from the signed-off D1 count records."""
import csv
import math
from statistics import fmean
from .wc_report import _artifact

MODEL = {"deepseek": (26, 6), "qwen": (38, 8)}
COPY_COUNTS = ("prefill_demand_copies", "prefill_prefetch_copies",
               "decode_demand_copies", "decode_prefetch_copies")


def pct(x, y):
    return 100 * x / y if y else None


def extract(family, accepted):
    layers, k = MODEL[family]
    output, _, proof = accepted
    rows = _artifact(output, proof, "metrics.json")
    result = []
    for idx, row in enumerate(rows):
        if row["index"] != idx or row["attempt"] != proof["attempt"] or row["binding"] != proof["binding"]:
            raise ValueError("Misaligned prediction row")
        steps, raw = row["decode_steps"], row["retrace"]
        copies = raw.get("copies", raw)
        item = dict(family=family, index=idx, id=row["id"], category=row["category"], top_k=k,
                    layers=layers, decode_steps=steps, **{name: copies[name] for name in COPY_COUNTS})
        for key, n in [("main", max(0, steps-1)), ("step0", int(steps>0))]:
            col = raw[key]
            pos, hits, denom, exact, missing = (col[x] for x in ("positions","hits","denominator","exact","missing"))
            if not (0 <= exact <= pos-missing <= pos == n*layers and denom == pos*k
                    and exact*k <= hits <= exact*k + (pos-missing-exact)*(k-1)):
                raise ValueError(f"Invalid {family} {key} counts at request {idx}")
            recall, match = pct(hits, denom), pct(exact, pos)
            for a, b in [(recall, col[f"recall_at{k}_pct"]), (match, col["exact_pct"])]:
                if a != b and (a is None or b is None or not math.isclose(a,b)):
                    raise ValueError("Prediction rate mismatch")
            scores = dict(positions=pos, hits=hits, denominator=denom, exact=exact, missing=missing,
                          recall_pct=recall, exact_pct=match)
            item.update({key+"_"+name: value for name,value in scores.items()})
        result.append(item)
    return result


def aggregate(data):
    for family, (layers,k) in MODEL.items():
        rows = [r for r in data if r['family']==family]
        if len(rows)!=80 or len({r['id'] for r in rows})!=80:
            raise ValueError("Incomplete ReTrace results")
        for part in ("main","step0"):
            prefix = part+"_"
            valid = [r for r in rows if r[prefix+"positions"]]
            totals = {key: sum(r[prefix+key] for r in rows)
                      for key in ("positions","hits","denominator","exact","missing")}
            yield dict(family=family, subset=part, top_k=k, layers=layers, valid_requests=len(valid), **totals,
                       mean_recall_pct=fmean(r[prefix+"recall_pct"] for r in valid),
                       mean_exact_pct=fmean(r[prefix+"exact_pct"] for r in valid),
                       weighted_recall_pct=pct(totals['hits'],totals['denominator']),
                       weighted_exact_pct=pct(totals['exact'],totals['positions']))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(stats):
    out = ["", "## ReTrace 专家预测", "",
           "每层把预测的 K 个专家与模型实际选中的 K 个专家比对。召回率是命中专家占比，整组命中率要求该层的全部 K 个专家都预测正确。两项均按有效请求等权平均，漏预测按零命中计。",
           "", "主指标从第二次解码开始。首次解码单列。DeepSeek 统计 26 个 MoE 层，Qwen 沿用原实验第 2 至 39 层（从 0 编号），层数和 K 值不同，适合在各模型内部比较。",
           "", "| 模型 | 解码范围 | K | 有效请求 | 位置数 | 缺预测位置 | 召回率 | 整组命中率 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in stats:
        name = '第二步起' if r['subset']=='main' else '第一步'
        out.append(f"| {r['family']} | {name} | {r['top_k']} | {r['valid_requests']} | {r['positions']} | "
                   f"{r['missing']} | {r['mean_recall_pct']:.2f}% | {r['mean_exact_pct']:.2f}% |")
    out.extend(["", "按位置加权的结果见[预测汇总](predictions.csv)，各题计数和专家复制量见[逐题记录](prediction_requests.csv)。",""])
    return out
