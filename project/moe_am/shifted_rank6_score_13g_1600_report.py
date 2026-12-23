"""Finalize accepted 1,600-request runs with zero-decode requests in the stream."""

from pathlib import Path
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import shifted_rank6_score_13g_1600 as run
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, digest, read_json, sha_file


def finish():
    root = run.ROOT
    config_path = root / 'config.json'
    config = read_json(config_path)
    if config != run.configuration():
        raise ValueError('The measured configuration or its sources changed')
    files = {}
    peaks = {arm: 0 for arm in config['arms']}
    for arm, arm_config in config['arms'].items():
        path = root / arm / 'config.json'
        if read_json(path) != arm_config:
            raise ValueError('An arm configuration changed')
        files[str(path.relative_to(root))] = sha_file(path)
    for boundary, arm in run.PROTOCOL:
        label = run.stage_label(arm, boundary)
        owner_path = root / 'owners' / f'{label}.json'
        proof_path = root / arm / run.FORMAT / run.METHOD / run.proof_name(boundary)
        owner, measurement = read_json(owner_path), read_json(proof_path)
        attempt = Path(owner['attempt'])
        if (owner['gpu'] is not True or Path(owner['proof']) != proof_path
                or owner['sha256'] != sha_file(proof_path) or not usable(attempt, True)
                or owner['terminal_sha256'] != sha_file(attempt / 'terminal.json')
                or owner['release_sha256'] != sha_file(attempt / 'release.json')
                or measurement['stage'] != label or measurement['passed'] is not True
                or measurement['binding'] != digest(config['arms'][arm])
                or measurement['requests'] != boundary or measurement['stream']['completed'] != boundary):
            raise ValueError(f'Invalid accepted stage receipt for {label}')
        checked_outputs(proof_path.parent, measurement['files'])
        peaks[arm] = max(peaks[arm], measurement['peak_sample_bytes'])
        for path in (owner_path, proof_path):
            files[str(path.relative_to(root))] = sha_file(path)

    # A zero-decode request contributes zero to the aggregate decode duration
    # and is still part of request latency and model-output verification.
    summarize = _derive(run.sweep.summarize_runs, (("sum(r['decode_ms'] for r in rows)",
        "sum(r['decode_ms'] for r in rows if r['decode_ms'] is not None)"),))
    reporting = SimpleNamespace(BASELINE=run.sweep.BASELINE, summarize_runs=summarize,
                                paired_system=run.sweep.paired_system)
    result = run.rebind(run.report, sweep=reporting)(config, peaks)
    result['report_source_sha256'] = sha_file(Path(__file__))
    summary = root / 'summary.json'
    atomic_json(summary, result)
    files[summary.name] = sha_file(summary)
    atomic_json(root / 'complete.json', dict(passed=True, config_sha256=sha_file(config_path), files=files))
    run.publish('complete', requests=run.TOTAL)


if __name__ == '__main__':
    finish()
