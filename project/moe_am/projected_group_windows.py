"""Reconstruct host-side anchor windows from sealed per-Token layer traces."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


def per_request(trace):
    samples = defaultdict(list)
    for (_, _, layers), dispatch in zip(trace["tokens"], trace["dispatch"], strict=True):
        for anchor in range(2, 27, 4):
            source = anchor - 1
            start = max(1, anchor - 4)
            source_cpu = layers[source][1]
            prior_attn = layers[source - 1]
            for target in range(anchor, min(anchor + 4, 27)):
                gate_lead = dispatch[target][5]
                if gate_lead is None:
                    raise ValueError(f"Missing submitted forecast for target {target}")
                target_cpu = layers[target][1]
                # The scheduler's prepend Gate pre-hook records its cutoff after
                # attention output and before the trace's later Gate pre-hook.
                # Difference from CPU-ready was stored exactly, cutoff itself was not.
                earliest_ready = target_cpu[1] - gate_lead
                latest_ready = target_cpu[2] - gate_lead
                source_ffn = source_cpu[8]
                before = latest_ready <= source_ffn
                after = earliest_ready > source_ffn
                samples[anchor, target].append({
                    "target_gate_minus_cpu_ready_ms": gate_lead / 1e6,
                    "previous_group_start_to_source_attention_host_ms": (source_cpu[1] - layers[start][1][0]) / 1e6,
                    "source_attention_to_source_ffn_host_ms": (source_ffn - source_cpu[1]) / 1e6,
                    "previous_attention_to_source_attention_host_ms": (source_cpu[1] - prior_attn[1][1]) / 1e6,
                    "previous_attention_to_source_attention_model_stream_ms": (layers[source][0][1] - prior_attn[0][1]) / 1e6,
                    "id_definitely_before_source_ffn_host": int(before),
                    "id_definitely_after_source_ffn_host": int(after),
                    "id_unclassified_vs_source_ffn_host": int(not before and not after),
                    "id_before_own_gate": int(gate_lead > 0),
                })
    return samples


def analyse(root, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    stream_counts = Counter()
    metrics = defaultdict(list)
    for method in ("new6544", "new6788"):
        cell = root / "full" / "r0" / method
        sealed = json.loads((cell / "complete.json").read_text())
        with (cell / "requests.csv").open() as source:
            requests = list(csv.DictReader(source))
        if not sealed["passed"] or len(requests) != 80:
            raise ValueError(f"Expected 80 completed requests for {method}")
        for row in requests:
            index = int(row["index"])
            name = f"timeline/{index:03d}.json.gz"
            raw = (cell / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != sealed["files"][name]:
                raise ValueError(name)
            trace = json.loads(gzip.decompress(raw))
            if (trace["index"], trace["id"], trace["steps"]) != (index, row["id"], int(row["decode_steps"])):
                raise ValueError(f"Request identity mismatch in {name}")
            for (anchor, target), values in per_request(trace).items():
                if len(values) != trace["steps"]:
                    raise ValueError("Incomplete per-step coverage")
                key = method, anchor, target
                stream_counts[key] += len(values)
                metrics[key].append({field: fmean(v[field] for v in values) for field in values[0]})
        for key, observations in sorted(metrics.items()):
            if key[0] != method:
                continue
            _, anchor, target = key
            rows.append(dict(method=method, anchor=anchor, source=anchor-1, target=target,
                             requests=len(observations), layer_steps=stream_counts[key],
                             **{field: fmean(o[field] for o in observations) for field in observations[0]}))
    with (out / "group_windows.csv").open("w") as sink:
        writer = csv.DictWriter(sink, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    analyse(options.root, options.out)
