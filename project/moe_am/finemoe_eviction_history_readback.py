"""Summarize completed measurements after a platform guard notice at exit."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import finemoe_eviction_history_80 as bench
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, now, read_json, sha_file


def reviewed_run(cfg, rows):
    parent = bench.ROOT / "recent_use"
    label = bench.base.tables.label("recent_use")
    proof = parent / "measurement.json"
    measured = read_json(proof)
    job_fields = dict(stage=label, policy="recent_use", arm="recent_use", round=0, binding=digest(cfg))
    if any(measured[k] != v for k, v in job_fields.items()) or measured["passed"] is not True:
        raise ValueError("Wrong completed measurement identity")
    if not 0 < measured["peak_sample_bytes"] <= cfg["gpu_sample_bytes"]:
        raise ValueError("The completed measurement did not meet its sampled GPU budget")
    attempt = Path(measured["attempt"])
    nonce = attempt.name
    if attempt.parent != parent / "attempts":
        raise ValueError("The measurement has an unexpected attempt path")
    checked_outputs(parent, measured["files"])
    job_path = bench.EXECUTION / "jobs" / f"{label}_{nonce}.json"
    job = read_json(job_path)
    hint_path = bench.EXECUTION / "jobs" / f"done_{nonce}.json"
    if (any(job[k] != v for k, v in job_fields.items()) or job["attempt_nonce"] != nonce
            or job["identity"] != digest(job_fields) or job["completion_hint"] != str(hint_path)):
        raise ValueError("The exit witness belongs to a different job")
    hint = read_json(hint_path)
    if (hint["nonce"] != nonce or hint["identity"] != job["identity"] or hint["stage"] != label
            or hint["resources_closed"] is not True or hint["completed"] != len(rows)):
        raise ValueError("The completed worker did not close its resources")
    releases = bench.EXECUTION / "guard/attempts"
    matches = [p for p in releases.glob(f"ecf-{label}_*")
               if str(job_path) in read_json(p / "launch.json")["argv"]]
    if len(matches) != 1:
        raise ValueError("The measurement does not bind one exact owned container")
    guard = matches[0]
    terminal, release, notice = [read_json(guard / name) for name in
                                  ("terminal.json", "release.json", "complete.json")]
    gpu = release["gpu_release"]
    if (terminal["Status"] != "exited" or terminal["ExitCode"] != 0 or terminal["Pid"] != 0
            or terminal["Running"] or terminal["OOMKilled"] or notice["exit_code"] != 0
            or notice["failure"] is not None or notice["business_revoked"] is not True
            or release["container_id"] != notice["container_id"] or not release["released"]
            or not gpu["verified"] or gpu["remaining_owned_gpu"]):
        raise ValueError("The owned container did not exit cleanly and release GPU memory")

    final = attempt / "formal/complete.json"
    end = read_json(final)
    if (end["passed"] is not True or end["requests"] != len(rows)
            or not datetime.fromtimestamp(final.stat().st_mtime, timezone.utc)
            <= datetime.fromtimestamp(proof.stat().st_mtime, timezone.utc)
            <= datetime.fromisoformat(hint["at"]) <= datetime.fromisoformat(terminal["FinishedAt"])
            <= datetime.fromisoformat(gpu["checked_at"])):
        raise ValueError("The formal rows were not finalized before normal exit and release")
    build = attempt / "native/build.json"
    checked_outputs(build.parent, read_json(build)["files"])
    output = []
    for i, expected in enumerate(rows):
        row = read_json(attempt / "formal" / f"{i:04d}.json")
        if (any(row[k] != expected[k] for k in ("id", "category", "input_ids_sha256"))
                or row["decode_steps"] != len(row["generated_ids"]) - 1 or not row["fine_reference_verified"]):
            raise ValueError("The 80-request cohort or generated sequence changed")
        output.append(row)
    files = (proof, final, job_path, hint_path, guard / "launch.json", guard / "terminal.json",
             guard / "release.json", guard / "complete.json")
    result = dict(worker_exit_code=terminal["ExitCode"], gpu_release_verified=gpu["verified"],
                  guard_notice_at_exit=True, files={str(p): sha_file(p) for p in files})
    return (output, measured, end), result


def main():
    bench.base.require_controller_limits()
    bench.budget(4 << 20)
    cfg = bench.configuration()
    for arm in bench.ARMS:
        current = read_json(bench.ROOT / arm / "config.json")
        if current != dict(cfg, engine=arm, use_eviction_history=arm == "recent_use"):
            raise ValueError("The frozen comparison changed")
    expected = bench.base.baseline.load_cohort(cfg)
    recent, receipt = reviewed_run(read_json(bench.ROOT / "recent_use/config.json"), expected)
    ordinary = bench.rebind(bench.base.tables.accepted, BASE=SimpleNamespace(ROOT=bench.ROOT))
    results = {"probability": ordinary("probability", expected), "recent_use": recent}
    for arm, (rows, _, _) in results.items():
        run_cfg = read_json(bench.ROOT / arm / "config.json")
        for i, row in enumerate(rows):
            bench.direct.verify_request(row, "formal", i, run_cfg)
    for a, b in zip(results["probability"][0], recent[0], strict=True):
        if a["decode_steps"] != b["decode_steps"]:
            raise ValueError("The paired decode counts differ")

    def read_reviewed(arm, _expected):
        return results[arm]

    report = _derive(bench.report, (
        ("    accepted = rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=ROOT))\n", ""),
        ('    (path / "summary.md").write_text',
         '    lines += ["新增组在退出时收到平台保护通知。80 题记录和资源关闭提示均已写完，"'
         '"容器实际退出码为 0，GPU 释放已确认。结果经单独读回核对，保留原控制器告警。", ""]\n'
         '    (path / "summary.md").write_text'),
    ), accepted=read_reviewed)
    files = report(cfg)
    checked_outputs(bench.ROOT, files)
    atomic_json(bench.ROOT / "reviewed_complete.json", dict(passed=True, requests_per_policy=80,
                verification=receipt, report_files=files, source_sha256=sha_file(Path(__file__)), at=now()))
    print((bench.ROOT / "report/summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
