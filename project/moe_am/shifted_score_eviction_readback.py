"""Verify the completed run and correct the percent units in its summary."""

from pathlib import Path
from statistics import fmean

from . import shifted_score_eviction_80 as trial
from .common import atomic_json, read_json, sha_file


def history_context(metrics):
    archived = trial.original.sealed
    old_80 = archived.scored_config(archived.short.ROOT)
    old_1600 = archived.scored_config(archived.long.ROOT)
    old_rows, _ = trial.read_reference(old_80)
    ids = set(old_80["cases"][trial.FORMAT]["ids"])
    folder = archived.long.ROOT / "scored_rank6" / trial.FORMAT / trial.ARM / "requests"
    same_ids = [r for p in sorted(folder.glob("block-*/*.json")) if p.stem.isdecimal()
                if (r := read_json(p))["id"] in ids]
    if len(same_ids) != 80 or {r["id"] for r in same_ids} != ids:
        raise ValueError("The historical request subset does not match")
    cfg = read_json(trial.ROOT / "config.json")
    fields = ("predictor", "rank6_score", "shifted_groups", "shifted_caps", "model_revision")
    if (old_80["cases"][trial.FORMAT]["ids"] != cfg["cases"][trial.FORMAT]["ids"]
            or any(old_80[k] != cfg[k] or old_1600[k] != cfg[k] for k in fields)):
        raise ValueError("The historical configuration differs from this comparison")
    all_1600 = read_json(archived.long.ROOT / "summary.json")["means"]["scored_rank6"]
    old_ms = fmean(r["decode_ms_per_token"] for r in old_rows)
    drift = metrics["means"]["lru"]["decode_ms_per_token"] - old_ms
    return [
        "## 历史参照与本轮基线", "",
        "各组都先将每题的 decode 耗时除以该题的 decode Token 数，再按题平均。", "",
        "| 历史记录 | Decode ms/Token |",
        "|---|---:|",
        f"| 1600 题完整请求流 | {all_1600['decode_ms_per_token']:.3f} |",
        f"| 从 1600 题请求流提取本轮对应的 80 题 | {fmean(r['decode_ms_per_token'] for r in same_ids):.3f} |",
        f"| 以前单独运行的同序 80 题 | {old_ms:.3f} |", "",
        f"本轮分层 LRU 比以前同序 80 题慢 {drift:.3f} ms/Token。"
        "现有记录只能确认跨轮差异。上表的配对区间描述本轮两组在 80 道题上的差值。",
        "1600 题流中的这 80 题有各自的前序请求和历史状态。", "",
    ]


def run():
    root = trial.ROOT
    seal_path = root / "complete.json"
    seal = read_json(seal_path)
    if not seal["passed"] or seal["requests_per_policy"] != 80:
        raise ValueError("Expected both accepted 80-request streams")
    trial.original.checked_outputs(root, seal["files"])
    metrics = read_json(root / "report/metrics.json")
    source = root / "report/summary.md"
    lines = source.read_text(encoding="utf-8").splitlines()
    for mode in trial.METHODS:
        folder = trial.directory(mode)
        proof = read_json(folder / "measurement.json")
        trial.original.checked_outputs(folder, proof["files"])
        rows = [read_json(folder / "timing" / f"{i:03d}.json") for i in range(80)]
        recall = fmean(row["recall"] for row in rows)
        if not 0 <= recall <= 100 or recall != metrics["means"][mode]["recall"]:
            raise ValueError("Unexpected Recall@6 value or unit")
        wrong = f" | {recall:.2%} |"
        i, = (i for i, line in enumerate(lines)
              if line.startswith(f"| {trial.LABELS[mode]} |") and line.endswith(wrong))
        lines[i] = lines[i][:-len(wrong)] + f" | {recall:.2f}% |"
    lines[-1] = lines[-1].replace("metrics.json", "[metrics.json](../report/metrics.json)")
    section = lines.index("## 八题独立等待诊断")
    lines[section:section] = history_context(metrics)

    trial.budget(1 << 20)
    target = root / "report_verified"
    target.mkdir(exist_ok=True)
    corrected = target / "summary.md"
    draft = corrected.with_suffix(".tmp")
    draft.write_text("\n".join(lines) + "\n", encoding="utf-8")
    draft.replace(corrected)
    atomic_json(target / "receipt.json", dict(passed=True, requests_per_policy=80,
        source_sha256=sha_file(Path(__file__)), run_seal_sha256=sha_file(seal_path),
        original_summary_sha256=sha_file(source), verified_summary_sha256=sha_file(corrected),
        changed_field="Recall@6 display, using percentage points from the sealed rows"))
    return corrected


if __name__ == "__main__":
    print(run())
