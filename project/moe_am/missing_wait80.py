"""Pair actual expert-weight waits in the frozen WildChat 80 stream."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import fmean

from . import idle_twoahead as trial, idle_twoahead_worker as previous
from .cache_followup_live import require
from .common import atomic_json, digest, read_json, sha_file
from .missing_wait80_probe import MIN_WAIT_MS, capture
from .paper_wildchat_supervisor import budget as disk_budget

ROOT = trial.ROOT.with_name('deepseek_wildchat_lru24g_missing_wait80_v1')
EXECUTION = trial.EXECUTION.with_name(ROOT.name)
JOBS = [(stage, arm, 0) for stage in ('smoke','diagnose') for arm in ('A','B')]


def publish(phase, **fields):
    atomic_json(ROOT/'status.json', dict(phase=phase, **fields))


def budget(additional=0):
    return disk_budget(additional, root=ROOT, execution=EXECUTION)


def cell(stage, arm, round_no):
    return ROOT/'runs'/stage/arm/f'r{round_no}'


def configuration():
    frozen = read_json(trial.ROOT/'config.json')
    require(frozen == trial.configuration(), 'The original experiment sources changed')
    sources = dict(frozen['sources'])
    for name in ('missing_wait80.py','missing_wait80_probe.py'):
        path = Path(__file__).with_name(name)
        sources[str(path.relative_to(trial.PROJECT))] = sha_file(path)
    return dict(frozen, sources=sources, measurement='actual model wait markers and H2D completion',
                reference_configuration_sha256=sha_file(trial.ROOT/'config.json'))


def save_request(out, row, result, index, files):
    name = f'wait_{index:03d}.json.gz'
    data = gzip.compress(json.dumps(dict(id=row['id'], steps=result['decode_steps'],
                  experts=result['_wait_rows']), separators=(',', ':'), allow_nan=False).encode(), mtime=0)
    require(not (out/name).is_symlink(), 'Unsafe request receipt')
    tmp = out/(name+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(out/name)
    files[name] = sha_file(out/name)


def worker(path):
    from types import SimpleNamespace
    from paper80_v2.resident import _derive

    control = SimpleNamespace(ROOT=ROOT, EXECUTION=EXECUTION, PROJECT=trial.PROJECT,
                              baseline=trial.baseline, schedule=lambda:JOBS, cell=cell)
    # The adapter keeps the original model, warm stream and both forecast paths.
    # Only diagnostic capture and persistence differ from the frozen worker.
    execute = _derive(previous.worker, (
        ("diagnostic = phase == 'diagnose' and not warming", "diagnostic = not warming"),
        ("obs = scopes.enter_context(diagnose.capture(", "obs = scopes.enter_context(capture_wait("),
        ("result['_diagnostic'] = obs.resolve(result, hint_summary)", "result['_wait_rows'] = obs.resolve(result)"),
        ("handles, wall = {}, {}", "handles, wall, wait_files = {}, {}, {}"),
        ("            del result\n            done = index + 1", 
         "            save_request(out, row, result, index, wait_files)\n            del result\n            done = index + 1"),
        ("files = {'requests.csv': sha_file(out / 'requests.csv')}",
         "files = {'requests.csv': sha_file(out / 'requests.csv'), **wait_files}"),
    ), control=control, capture_wait=capture, save_request=save_request)
    execute(path)


def read_cell(stage, arm, count):
    folder = cell(stage, arm, 0)
    receipt = read_json(folder/'complete.json')
    owner = read_json(ROOT/'owners'/f'{stage}_{arm.lower()}.json')
    require(receipt['passed'] and receipt['rows'] == count and owner['sha256'] == sha_file(folder/'complete.json'),
            f'Missing accepted {arm} receipt')
    trial.baseline.checked_outputs(folder, receipt['files'])
    with (folder/'requests.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for i,row in enumerate(rows):
        with gzip.open(folder/f'wait_{i:03d}.json.gz','rt',encoding='utf8') as stream:
            data = json.load(stream)
        require((data['id'], data['steps'], len(data['experts'])) ==
                (row['id'], int(row['decode_steps']), int(row['decode_steps'])*156), 'Incomplete expert trace')
        yield row, data['experts']


def summarize(stage):
    count = 2 if stage == 'smoke' else 80
    rows = []
    for (demand, a), (prefetch, b) in zip(read_cell(stage,'A',count), read_cell(stage,'B',count),strict=True):
        fields = ('id','category','decode_steps','generated_sha256','native_expert_sha256','stop_reason')
        require(all(demand[k]==prefetch[k] for k in fields),'Actual expert demand changed')
        entry = dict(id=demand['id'], category=demand['category'], decode_steps=int(demand['decode_steps']),
                     baseline_decode_ms=float(demand['decode_ms']), prefetch_decode_ms=float(prefetch['decode_ms']),
                     experts_with_baseline_wait=0, their_predicted=0, their_predicted_before_gate=0,
                     their_prefetched_for_target=0, their_prefetched_no_wait=0, their_no_wait=0,
                     baseline_wait_ms=0., prefetch_wait_ms=0., paired_wait_ms=0., paired_prefetch_gain_ms=0.,
                     paired_predicted_wait_gain_ms=0., paired_consumed_prefetch_wait_gain_ms=0.,
                     paired_unpredicted_wait_gain_ms=0., new_prefetch_wait_ms=0.,
                     baseline_bracket_ms=0., prefetch_bracket_ms=0.)
        for x,y in zip(a,b,strict=True):
            require(x[:3] == y[:3], 'Native expert coordinates changed')
            wait_a, wait_b = (u[3] if u[3] > MIN_WAIT_MS else 0. for u in (x,y))
            entry['baseline_wait_ms'] += wait_a
            entry['prefetch_wait_ms'] += wait_b
            entry['baseline_bracket_ms'] += x[4]
            entry['prefetch_bracket_ms'] += y[4]
            if not wait_a:
                entry['new_prefetch_wait_ms'] += wait_b
                continue
            require(x[8] == 'demand', 'Baseline exposed wait was not an actual demand copy')
            entry['experts_with_baseline_wait'] += 1
            entry['their_predicted'] += y[5]
            entry['their_predicted_before_gate'] += y[6]
            entry['their_prefetched_for_target'] += y[7]
            entry['their_prefetched_no_wait'] += y[7] and not wait_b
            entry['their_no_wait'] += not wait_b
            entry['paired_wait_ms'] += wait_b
            entry['paired_prefetch_gain_ms'] += wait_a-wait_b
            entry['paired_predicted_wait_gain_ms'] += (wait_a-wait_b) if y[5] else 0.
            entry['paired_consumed_prefetch_wait_gain_ms'] += (wait_a-wait_b) if y[7] else 0.
            entry['paired_unpredicted_wait_gain_ms'] += (wait_a-wait_b) if not y[5] else 0.
        rows.append(entry)
    tokens = sum(x['decode_steps'] for x in rows)
    summed = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ('id','category')}
    result = dict(requests=len(rows), tokens=tokens, totals=summed,
                  mean_ms_per_request={k:fmean(r[k] for r in rows) for k in summed if k.endswith('_ms')},
                  pooled_ms_per_token={k:v/tokens for k,v in summed.items() if k.endswith('_ms')})
    out = ROOT/stage
    out.mkdir(exist_ok=True)
    previous.base.write_csv(out/'by_request.csv',rows)
    atomic_json(out/'summary.json',result)
    return result


def run():
    import fcntl
    from paper80_v2.resident import _derive
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True,exist_ok=True)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            cfg = configuration()
            config = ROOT/'config.json'
            require(not config.exists() or read_json(config)==cfg, 'Frozen diagnostic configuration changed')
            budget(64<<20)
            atomic_json(config,cfg)
            attempt = _derive(trial.baseline.stage_attempt, (
                ("'moe_am.cache_followup_live'", "'moe_am.missing_wait80'"),),
                ROOT=ROOT,EXECUTION=EXECUTION,publish=publish,budget=budget)
            for stage,arm,round_no in JOBS:
                if (stage,arm)==('diagnose','A'):
                    summarize('smoke')
                out = cell(stage,arm,round_no)
                publish(stage,arm=arm,progress=str(out/'progress.json'))
                job = dict(stage=stage,arm=arm,policy='lru',round=round_no,binding=digest(cfg),
                           output=str(out),config_sha256=sha_file(config))
                attempt(f'{stage}_{arm.lower()}',out/'complete.json',None,gpu=True,job=job)
            publish('report')
            summarize('diagnose')
            atomic_json(ROOT/'complete.json',dict(passed=True,requests=80,
                        report_sha256=sha_file(ROOT/'diagnose/summary.json')))
            publish('complete',report=str(ROOT/'diagnose/summary.json'))
        except BaseException as exc:
            publish('interrupted',error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('worker','run'))
    parser.add_argument('--job',type=Path)
    options = parser.parse_args()
    worker(options.job) if options.action=='worker' else run()
