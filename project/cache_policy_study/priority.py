"""Offline prefetch ranking on archived score-sorted WildChat development traces."""

import argparse
import base64
import csv
import gzip
import hashlib
import json
import lzma
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import mean


RANKINGS = ("gate_rank", "past16_count", "equal_rank_mix")
SCOPES = ("first_decode", "main")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def partitions(records):
    """Five requests per class per half, drawn before using outcomes."""
    by_category = defaultdict(list)
    for row in records:
        by_category[row["category"]].append(row["id"])
    if len(by_category) != 8 or any(len(set(ids)) != 10 for ids in by_category.values()):
        raise ValueError("Expected ten distinct request IDs for each of eight categories")
    def key(rid):
        return hashlib.sha256(("17:" + rid).encode()).digest()
    return {rid: split for ids in by_category.values()
            for rid, split in zip(sorted(ids, key=key), ["development"]*5 + ["check"]*5)}


def ranks(predicted, count):
    frequency = [count[x] for x in predicted]
    # Doubled midrank of the frequency variable preserves ties, including all-zero history.
    frequency_rank = [2*sum(y > x for y in frequency) + sum(y == x for y in frequency) - 1
                      for x in frequency]
    priority = list(range(6))
    recent = sorted(priority, key=lambda i: (-frequency[i], i))
    mixed = sorted(priority, key=lambda i: (2*i + frequency_rank[i], i))
    return (predicted, [predicted[i] for i in recent], [predicted[i] for i in mixed])


def observed_cache_states(root, output):
    """Supplemental different workload with real per-expert scheduler observations."""
    folder = root / "deepseek_direct_top6_readiness_v1/diagnose/diagnose"
    counts, paths, seen = defaultdict(Counter), {}, set()
    for file in sorted(folder.glob("*_native.json.gz")):
        with gzip.open(file,"rt") as stream:
            archive = json.load(stream)
        raw = lzma.decompress(base64.b64decode(archive["payload_b64"]))
        if hashlib.sha256(raw).hexdigest() != archive["payload_sha256"]:
            raise ValueError("Diagnostic payload checksum changed")
        record = json.loads(raw)
        paths[str(file)] = archive["payload_sha256"]
        rid = record["request_id"]
        if (record["resident_layers"] != [1,2,3] or record["expert_slots"] != 418
            or record["prediction_distance"] != 3 or rid in seen):
            raise ValueError("Unexpected supplemental request or placement")
        seen.add(rid)
        label = record["native_expert_ids"]
        events = {(p["step"],p["layer"]):p for p in record["prediction_events"]}
        tracked = set()
        for g in record["gate_events"]:
            t, l = g["step"], g["target"]
            if t == 0 or l < 4:
                continue
            ranked = g["ranked_prediction_ids"]
            if (g["prefetch_order"] != "score" or g["prefetch_top_k"] != 6
                or ranked != events[t,l]["ids"] or len(set(ranked)) != 6 or (t,l) in tracked):
                raise ValueError("Scheduler changed prediction order or event identity")
            tracked.add((t,l))
            native = label[t][l-1]
            if len(set(native)) != 6:
                raise ValueError("Missing true Top-6")
            for i, expert in enumerate(ranked,1):
                status = g["states_at_owner_ingest"].get(str(expert), "unobserved")
                valid = int(expert in native)
                for group in ("all",status):
                    counts[i,group]["visits"] += 1
                    counts[i,group]["selected"] += valid
        if len(tracked) != (record["decode_steps"]-1)*23:
            raise ValueError("Incomplete nonresident layer coverage")
    if len(seen) != 10:
        raise ValueError("Expected 10 archived GSM8K requests")
    rows = []
    for (rank,group), c in sorted(counts.items()):
        rows.append(dict(rank=rank, scheduler_observation=group, visits=c["visits"],
            native_selected=c["selected"], micro_selection_rate=c["selected"]/c["visits"]))
    write_rows(output/"gsm8k_observed_by_rank.csv",rows)
    (output/"gsm8k_observation_scope.json").write_text(json.dumps(dict(
        requests=sorted(seen), payload_hashes=paths, method="GSM8K lead 3, 418 slots, Top6, 10 requests, T>=1, L4..26",
        scope="states_at_owner_ingest records per-expert scheduler observations. Some lower-ranked candidates were not inspected before their cutoff. Missing, ready and unobserved are distinct. Not a common simultaneous snapshot, or a counterfactual measure of bandwidth or latency.",
    ),indent=2)+"\n")


def analyze(root, output):
    score_source = root / "deepseek_wildchat_sparse_history_probe_v1"
    original = root / "deepseek_wildchat_oneahead_v1"
    checked = root / "deepseek_wildchat_oneahead_sparsity_v1/expert_ranked"
    rankfile = score_source / "fifo_gate_ranked.csv.gz"
    labelsfile = original / "evaluation/accuracy/coarse_fifo64/events.csv.gz"
    source_list = original / "inputs/evaluation.jsonl"
    audit = json.loads((score_source / "audit.json").read_text())
    check = json.loads((checked / "method.json").read_text())
    if (not audit["passed"] or any(audit[k] for k in
            ("bad_state_hash", "bad_predicted_expert_sets", "bad_truth_labels"))):
        raise ValueError("Historical predicted states/labels did not match")
    hashes = {str(p): digest(p) for p in
              (source_list, rankfile, labelsfile, score_source/"run.py", checked/"method.json", Path(__file__))}
    if (hashes[str(rankfile)], hashes[str(labelsfile)]) != (check["ranked_sha256"], check["original_sha256"]):
        raise ValueError("Ranked observations or native labels have changed since the per-event audit")
    inputs = [json.loads(line) for line in source_list.read_text().splitlines() if line.strip()]
    assigned = partitions(inputs)
    category = {row["id"]: row["category"] for row in inputs}
    hits = defaultdict(Counter)
    totals = Counter()
    per_group = {}
    last_group = None
    total_events = 0
    with gzip.open(rankfile, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            rid, layer, t = row["request_id"], int(row["target_layer"]), int(row["decode_step"])
            if category[rid] != row["category"] or not 2 <= layer <= 26:
                raise ValueError("Unexpected request/category/layer")
            group = (rid, layer)
            if group != last_group:
                if group in per_group:
                    raise ValueError("Historical stream changed layer ordering")
                last_group = group
                history, count = deque(), Counter()
                per_group[group] = 0
            if t != per_group[group]:
                raise ValueError("Discontinuous same-request same-layer steps")
            per_group[group] += 1
            predicted = json.loads(row["ranked_experts"])
            actual = set(json.loads(row["native_selected_experts"]))
            if len(predicted) != 6 or len(set(predicted)) != 6 or len(actual) != 6:
                raise ValueError("Top-6 observations have invalid cardinality")
            key = ("first_decode" if t == 0 else "main", rid)
            for name, ordered in zip(RANKINGS, ranks(predicted, count)):
                for i, expert in enumerate(ordered, start=1):
                    hits[key][name, i] += expert in actual
            totals[key] += 1
            total_events += 1
            # Publish this layer's native hits for use by subsequent tokens only.
            if len(history) == 16:
                count.subtract(history.popleft())
            history.append(actual)
            count.update(actual)
    if total_events != audit["events"]:
        raise ValueError("Rank stream incomplete")
    for rid in category:
        if len({per_group.get((rid,layer), 0) for layer in range(2,27)}) != 1:
            raise ValueError("Partial layer coverage")
    ranked, budgets, request_rows = [], [], []
    for scope in SCOPES:
        for split in ("all", "development", "check"):
            ids = [rid for rid in category if totals[scope,rid] and (split == "all" or assigned[rid] == split)]
            classes = sorted(set(category.values()))
            counts = Counter(category[rid] for rid in ids)
            weights = {rid: 1/(len(classes)*counts[category[rid]]) for rid in ids}
            if set(counts) != set(classes):
                raise ValueError("Missing category")
            for method in RANKINGS:
                rates = []
                for rank in range(1,7):
                    value = sum(weights[rid] * hits[scope,rid][method,rank]/totals[scope,rid] for rid in ids)
                    rates.append(value)
                    ranked.append(dict(scope=scope, split=split, method=method, rank=rank, requests=len(ids),
                        events=sum(totals[scope,rid] for rid in ids), correct=sum(hits[scope,rid][method,rank] for rid in ids),
                        category_equal_request_equal_selection_rate=value))
                for k in (1,2,3,6):
                    budgets.append(dict(scope=scope, split=split, method=method, k=k, requests=len(ids),
                        mean_experts_selected_by_native_gate=sum(rates[:k]), candidate_precision=mean(rates[:k])))
            if split == "all":
                for rid in ids:
                    for method in RANKINGS:
                        request_rows.append(dict(scope=scope, split=assigned[rid], request_id=rid, category=category[rid],
                            method=method, events=totals[scope,rid],
                            **{f"hits_at_rank_{i}":hits[scope,rid][method,i] for i in range(1,7)}))
    # Verify original 6-score coverage, including its published weighting and scope.
    with (checked/"summary.csv").open() as stream:
        reference = {(r["scope"], int(r["k"])):float(r["selected_precision"]) for r in csv.DictReader(stream)}
    for row in budgets:
        if row["method"] == "gate_rank" and row["split"] == "all":
            if abs(row["candidate_precision"] - reference[row["scope"],row["k"]]) > 1e-10:
                raise ValueError("Marginal ranking does not reproduce original cumulative coverage")
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output/"by_rank.csv", ranked)
    write_rows(output/"by_budget.csv", budgets)
    write_rows(output/"by_request.csv", request_rows)
    (output/"scope.json").write_text(json.dumps(dict(
        model="DeepSeek-V2-Lite Base", experiment="WildChat 80, coarse1024 plus FIFO64", hashes=hashes,
        input_requests=len(inputs), scope="physical layers 2..26, main excludes decode step 0",
        total_source_events=total_events, weight="category equal, then requests equal, then complete layer×step events equal",
        partition="sha256 of 17:<id>, sort within category then first 5 development and next 5 check; retrospective split",
        ranking="descending predicted gamma-only gate logit, expert ID ascending for exact ties; original source stores only sorted IDs",
        alternatives="Same six candidates; recent demand count over up to 16 prior complete steps at this layer in this request; equal mix averages ordinal score rank and demand-count midrank. Ties default to original score rank.",
        limitations="Initial cache residency and copy deadlines were not recorded in this ranking archive. Results describe native selection among forecast candidates, not copies saved, timeliness or latency. This archive uses FIFO64, not the 1600-question LRU64 system.",
    ), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("/opt/moe/data/results"))
    parser.add_argument("--output", type=Path, required=True)
    config = parser.parse_args()
    analyze(config.results, config.output)
    observed_cache_states(config.results, config.output)
