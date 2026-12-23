"""Verify public files and recompute the WildChat timing tables using Python 3.11+."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
METHODS = {"mixtral", "fate", "finemoe", "promoe", "dali"}
FAMILIES = {"deepseek", "qwen"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_hashes(path, key="files"):
    entries = read(path)[key]
    for relative, expected in entries.items():
        target = (path.parent / relative).resolve()
        check(target.is_relative_to(path.parent), f"Invalid path in {path}")
        with target.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        check(actual == expected, f"Checksum mismatch for {target}")
    return len(entries)


def compare(row, key, expected):
    observed = row[key]
    if expected is None:
        valid = observed == ""
    elif isinstance(expected, float):
        valid = math.isclose(float(observed), expected, rel_tol=1e-11, abs_tol=1e-10)
    else:
        valid = observed == str(expected)
    check(valid, f"Mismatch in {key} for {row['family']} {row['method']}")


def summarize(rows, summary):
    steps = sum(r["decode_steps"] for r in rows)
    seconds = sum(r["e2e_ns"] for r in rows) / 1e9
    span = sum(r["token_span_ns"] for r in rows)
    compare(summary, "requests", len(rows))
    compare(summary, "decode_steps", steps)
    compare(summary, "generated_tokens", steps + len(rows))
    compare(summary, "valid_tpot", sum(r["decode_steps"] > 0 for r in rows))
    compare(summary, "eos_requests", sum(r["stop_reason"] == "eos" for r in rows))
    compare(summary, "weighted_tpot_ms", span / steps / 1e6 if steps else None)
    if "e2e_total_s" in summary:
        compare(summary, "mean_generated_tokens", 1 + steps / len(rows))
        compare(summary, "e2e_total_s", seconds)
        compare(summary, "output_tokens_per_e2e_second", (steps + len(rows)) / seconds)
    for metric in ("ttft", "tpot", "e2e"):
        times = sorted(r[metric + "_ms"] for r in rows if r[metric + "_ms"] is not None)
        compare(summary, metric + "_mean_ms", fmean(times) if times else None)
        for percentile in (50, 95):
            value = None
            if times:
                index, offset = divmod((len(times) - 1) * percentile, 100)
                value = times[index]
                if offset:
                    value += (times[index + 1] - value) * offset / 100
            compare(summary, f"{metric}_p{percentile}_ms", value)


def verify_tier(path, tier, count):
    reports = path / "reports" / tier
    summary = table(reports / "summary.csv")
    category = table(reports / "category.csv")
    requests = table(reports / "per_request.csv")
    groups = {(f, m) for f in FAMILIES for m in METHODS}
    check(len(summary) == 10 and {(r["family"], r["method"]) for r in summary} == groups, tier)
    check(len(category) == 80 and len(requests) == count * len(groups), tier)
    for group in summary:
        family, method = group["family"], group["method"]
        directory = path / tier / family / method
        receipt = read(directory / "measurement.json")
        check(receipt["passed"] and receipt["attempt"] == group["attempt"], directory)
        attempt = directory / "attempts" / receipt["attempt"]
        check(attempt.resolve().is_relative_to(directory), directory)
        metrics = read(attempt / "metrics.json")
        check(len(metrics) == count, directory)
        samples = [r for r in requests if r["attempt"] == group["attempt"]]
        check(len(samples) == count, directory)
        for index, (row, raw) in enumerate(zip(samples, metrics, strict=True)):
            check(index == raw["index"], directory)
            for field in ("family", "model", "method", "binding", "attempt"):
                compare(row, field, group[field])
            for field in row.keys() & raw.keys():
                compare(row, field, raw[field])
            steps = raw["decode_steps"]
            compare(row, "generated_tokens", steps + 1)
            check(raw["ttft_ns"] + raw["token_span_ns"] == raw["e2e_ns"], directory)
            compare(row, "ttft_ms", raw["ttft_ns"] / 1e6)
            compare(row, "e2e_ms", raw["e2e_ns"] / 1e6)
            compare(row, "tpot_ms", raw["token_span_ns"] / steps / 1e6 if steps else None)
        summarize(metrics, group)
        if tier == "d1":
            memory = read(attempt / "memory.json")
            compare(group, "peak_sample_bytes", memory["max_sampled_device_used_bytes"])
            compare(group, "memory_samples", memory["samples"])
            compare(group, "budget_bytes", read(directory / "config.json")["budget_bytes"])
        by_category = [r for r in category if r["attempt"] == group["attempt"]]
        check(len({r["category"] for r in by_category}) == 8, directory)
        for bucket in by_category:
            rows = [r for r in metrics if r["category"] == bucket["category"]]
            check(len(rows) == count // 8, directory)
            summarize(rows, bucket)
    print(f"{tier.upper()} verified {len(requests):,} requests, 10 groups, 80 category rows")


def main():
    measurements = sorted(ROOT.rglob("measurement.json"))
    check(len(measurements) == 29, "Expected 28 timing and asset receipts plus one historical check")
    total = sum(verify_hashes(p) for p in measurements)
    check(total == 1852, "Unexpected number of measured files")
    verify_hashes(ROOT / "wc_only_v2/reports/d1/receipts.json", "hashes")
    print(f"Verified {len(measurements)} receipts and {total:,} file hashes")
    verify_tier(ROOT / "wc_only_v2", "d1", 80)
    verify_tier(ROOT / "wc_only_v1", "d2", 400)


if __name__ == "__main__":
    main()
