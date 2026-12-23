"""Paired DeepSeek retrieval-key statistics, using only requests.csv.

Run `python3 moe_am/retrace_key_stats.py FOLDER`. Each input row identifies a
method, zero-based request index and category. The steps column includes the
first decode. The hits and exact columns count matched experts and complete
Top-6 sets over 26 * max(steps - 1, 0) main events, respectively.

summary_accuracy.csv and the list returned by summarize() have one row per
method. requests counts every input, valid_requests counts those with main
events, and main_events sums those events. recall_pct and exact_pct are
percentages. paired.csv has one row per unordered pair, with recall_pp and
exact_pp in percentage points (method minus reference). The low and high
columns are paired bootstrap percentile limits at 2.5% and 97.5%.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


METHODS = ("residual", "scores", "probabilities", "relative")
LAYERS = 26
TOP_K = 6
DRAWS = 2000
SEED = 17


def _read(path):
    required = {"method", "index", "category", "steps", "hits", "exact"}
    identity, values = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"{path} needs unique headers including {sorted(required)}")
        for row in reader:
            where = f"{path} line {reader.line_num}"
            if None in row or any(row[k] is None for k in required):
                raise ValueError(f"{where} has malformed fields")
            method, category = row["method"], row["category"].strip()
            if method not in METHODS or not category:
                raise ValueError(f"{where} has unknown method or empty category")
            try:
                index, steps, hits, exact = (int(row[k]) for k in ("index", "steps", "hits", "exact"))
            except ValueError as error:
                raise ValueError(f"{where} expects integer indices, lengths and counts") from error
            if index < 0 or not 0 <= steps <= 64:
                raise ValueError(f"{where} has invalid request index or decode length")
            if identity.setdefault(index, (category, steps)) != (category, steps):
                raise ValueError(f"{where} disagrees on category or steps for request {index}")
            if (method, index) in values:
                raise ValueError(f"{where} duplicates {method} request {index}")
            events = LAYERS * max(0, steps - 1)
            # Each non-exact event can match at most five experts.
            if not (0 <= exact <= events and
                    TOP_K * exact <= hits <= TOP_K * exact + (TOP_K - 1) * (events - exact)):
                raise ValueError(f"{where} has infeasible Top-6 counts for {events} main events")
            values[method, index] = hits, exact

    if set(identity) != set(range(len(identity))) or len(values) != len(METHODS) * len(identity):
        raise ValueError("Expected all four methods exactly once per contiguous request index from zero")
    categories = sorted({category for category, _ in identity.values()})
    if len(categories) != 8:
        raise ValueError("Expected eight request categories")
    strata = {category: [] for category in categories}
    total_events = 0
    for index in range(len(identity)):
        category, steps = identity[index]
        if steps > 1:
            events = LAYERS * (steps - 1)
            total_events += events
            counts = np.asarray([values[m, index] for m in METHODS], dtype=np.float64)
            strata[category].append(counts * 100 / (TOP_K * events, events))
    if not all(strata.values()):
        raise ValueError("Cannot give a category equal weight without any valid main events")
    return len(identity), total_events, [np.asarray(rows) for rows in strata.values()]


def _metrics(mean, samples, unit):
    limits = np.percentile(samples, [2.5, 97.5], axis=0)
    fields = {}
    for i, name in enumerate(("recall", "exact")):
        fields[f"{name}_{unit}"] = float(mean[i])
        fields[f"{name}_low_{unit}"] = float(limits[0, i])
        fields[f"{name}_high_{unit}"] = float(limits[1, i])
    return fields


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    """Average requests within each category, then give all eight categories equal weight."""
    folder = Path(folder)
    count, events, strata = _read(folder / "requests.csv")
    valid = sum(map(len, strata))
    mean = np.mean([rows.mean(axis=0) for rows in strata], axis=0)
    rng = np.random.default_rng(SEED)
    samples = np.zeros((DRAWS, len(METHODS), 2), dtype=np.float64)
    for rows in strata:
        # The request axis is sampled jointly for all methods and both metrics.
        indices = rng.integers(len(rows), size=(DRAWS, len(rows)))
        samples += rows[indices].mean(axis=1) / len(strata)

    summary, paired = [], []
    for i, method in enumerate(METHODS):
        summary.append(dict(method=method, requests=count, valid_requests=valid,
                            main_events=events, **_metrics(mean[i], samples[:, i], "pct")))
        for j, reference in enumerate(METHODS[:i]):
            differences = _metrics(mean[i] - mean[j], samples[:, i] - samples[:, j], "pp")
            paired.append(dict(method=method, reference=reference, **differences))
    _write(folder / "summary_accuracy.csv", summary)
    _write(folder / "paired.csv", paired)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
