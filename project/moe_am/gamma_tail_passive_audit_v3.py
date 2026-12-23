"""Read-only audit of PASSIVE results whose outer guard remains failed.

No GPU work, controller restart, source modification or guard-success receipt
is performed. The stored terminal and release evidence are checked separately
from the worker's numerical outputs; exact exit/reinspect timing is unknown.
"""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import subprocess

from .common import atomic_json, read_json, sha_file
from . import gamma_tail_wait_passive_v2 as source

ROOT = source.ROOT
AUDIT = ROOT/'recovery/passive_evidence_v3.json'
JOURNAL = ROOT/'recovery/passive_guard_journal_v3.txt'
FAILED = source.EXECUTION/'guard/attempts/gamma-passive-v2_20261101T210639_426f7b90'
PROJECT = Path('/opt/moe/project')
SOURCES = ('moe_am/gamma_tail_passive_audit_v3.py', 'tests/test_gamma_tail_passive_audit_v3.py')


def validate_failure(outcome, terminal, release, journal):
    # Same validation as the independent default audit, with the failed
    # PASSIVE attempt's own bound container identity and exact exit evidence.
    source.validate_failure(outcome, terminal, release, journal)
    if terminal.get('Status') != 'exited' or terminal.get('Pid') != 0:
        raise ValueError('PASSIVE terminal state differs')
    return True


def compute():
    from .gamma_async_experiment import _full_reference
    contract = source.verify_contract()
    stage = source.verify_stage(contract['identity'])
    default = source.verify_default_evidence()
    if stage is None or default.get('passed') is not True:
        raise ValueError('Completed worker and audited default are required')
    if (ROOT/'receipts/passive.json').exists():
        raise ValueError('Unexpected successful controller receipt for this failed attempt')
    if JOURNAL.is_symlink() or not JOURNAL.is_file():
        raise ValueError('Preserved PASSIVE guard journal is missing')
    outcome = read_json(FAILED/'complete.json')
    terminal = read_json(FAILED/'terminal.json')
    release = read_json(FAILED/'release.json')
    validate_failure(outcome, terminal, release, JOURNAL.read_text())
    # The default audit already checked native generation and route hashes
    # against the SHA-bound pure model reference; compare PASSIVE to those same
    # exact default rows and also directly to the original GPU event reference.
    old_stage = read_json(source.old.ROOT/'default/complete.json')
    native = {}
    for rel in old_stage['outputs']:
        if rel.endswith('/trial.json'):
            row = read_json(source.old.ROOT/rel)
            t = row['trial']
            native[(row['request_id'], row['round'])] = (
                t['generated_token_ids'], t['stop_reason'], t['native_expert_sha256'], t['model_text_sha256'])
    refs = {rid: _full_reference(source.old.source.prior.PRIOR_GAMMA, rid)['gpu'] for rid in source.old.REQUESTS}
    paths = sorted(ROOT/rel for rel in stage['outputs'] if rel.endswith('/trial.json'))
    if len(paths) != 6 or len(stage['outputs']) != 38:
        raise ValueError('PASSIVE output/trial count differs')
    seen, count = set(), 0
    for path in paths:
        row = read_json(path)
        t = row['trial']
        rid, rnd = row['request_id'], row['round']
        key = (rid, rnd)
        if (key in seen or key not in native or row.get('policy') != 'passive'
                or t.get('passed') is not True or t.get('method') != 'B-S'
                or t.get('decode_forwards') != 64 or t.get('prediction_completed') != 1600
                or t.get('prediction_failed') != 0 or t.get('prediction_pending') != 0):
            raise ValueError('PASSIVE request identity or coverage differs')
        seen.add(key)
        got = t['generated_token_ids'], t['stop_reason'], t['native_expert_sha256'], t['model_text_sha256']
        if got != native[key]:
            raise ValueError('PASSIVE native generation/routing hash differs')
        coords = set()
        with gzip.open(path.parent/'events.jsonl.gz', 'rt', encoding='utf-8') as stream:
            for line in stream:
                event = json.loads(line)
                event_key = event['decode_step'], event['target_layer']
                if (event_key in coords or event_key not in refs[rid]
                        or event.get('request_id') != rid or event.get('round') != rnd or event.get('method') != 'B-S'):
                    raise ValueError('PASSIVE event identity or duplication differs')
                coords.add(event_key)
                expected = refs[rid][event_key]
                if (event.get('predicted_ids') != expected['predicted_experts']
                        or event.get('candidate') != expected['candidate']
                        or event.get('fallback_reason') != expected['fallback_reason']):
                    raise ValueError('PASSIVE candidate/fallback/ordered Top6 differs')
                count += 1
        if coords != {(t, l) for t in range(64) for l in range(2, 27)}:
            raise ValueError('PASSIVE event coverage incomplete')
    job = read_json(source.EXECUTION/'jobs/passive.json')
    lease_path = Path(job['lease_path'])
    lease = read_json(lease_path)
    committed = (ROOT/'passive/complete.json').stat().st_mtime
    files = [ROOT/'system_config.json', ROOT/'receipts/contracts.json', ROOT/'passive/complete.json',
             source.AUDIT, FAILED/'complete.json', FAILED/'terminal.json', FAILED/'release.json',
             FAILED/'worker.log', source.EXECUTION/'jobs/passive.json', lease_path, JOURNAL]
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Unsafe or missing PASSIVE audit evidence')
    return {'passed': True, 'identity': contract['identity'], 'checked_trials': len(seen), 'checked_events': count,
            'checked_output_sha_count': len(stage['outputs']), 'original_guard_passed': False,
            'worker_exit_code': 0, 'worker_oom_killed': False, 'gpu_release_verified': True,
            'business_revoked': False,
            'bindings': {str(p): sha_file(p) for p in files},
            'source_sha256': {name: sha_file(PROJECT/name) for name in SOURCES},
            'default_audit_sha256': sha_file(source.AUDIT), 'memory_policy': stage['memory_policy'],
            'last_saved_lease_idle': lease.get('idle'), 'last_saved_lease_observed_at': lease.get('observed_at'),
            'worker_commit_mtime': committed,
            'lease_observed_minus_commit_seconds': (lease['observed_at']-committed) if type(lease.get('observed_at')) in (int,float) else None,
            'guard_recheck_interpretation': 'The new guard did not establish its required terminal condition and rethrew the original ownership error. Its unsuccessful recheck snapshot was not retained, so the precise Docker/cgroup interleaving cannot be reconstructed.',
            'limitations': ['The original PASSIVE guard remains failed; this audit does not create a successful guard receipt.',
                           'Both default and PASSIVE outputs are independently audited, rather than guard-successful trials.',
                           'Final lease snapshot cannot independently establish lease state at the exact commit instant; frozen worker performs a pre-commit check.',
                           'No formal predicted-state vectors were saved; candidate/ordered IDs are checked and earlier smoke covers residual equivalence.',
                           'The exit/cgroup race is a hypothesis; exact unsuccessful recheck state was not saved.',
                           'Finite-rate NVML samples cannot prove an instantaneous GPU bound.']}


def verify_audit():
    expected = compute()
    if AUDIT.is_symlink() or not AUDIT.is_file() or read_json(AUDIT) != expected:
        raise ValueError('Independent PASSIVE audit missing or changed')
    return expected


def run():
    if ROOT.is_symlink():
        raise ValueError('Unsafe PASSIVE audit output')
    if not JOURNAL.exists():
        result = subprocess.run(['journalctl', '-u', 'moe-gamma-tail-passive-v2.service', '--no-pager'],
                                capture_output=True, text=True, check=True, timeout=10)
        JOURNAL.parent.mkdir(parents=True, exist_ok=True)
        JOURNAL.write_text(result.stdout)
    evidence = compute()
    if AUDIT.exists():
        return verify_audit()
    atomic_json(AUDIT, evidence)
    return verify_audit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'verify'))
    args = parser.parse_args()
    value = run() if args.command == 'audit' else verify_audit()
    print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
