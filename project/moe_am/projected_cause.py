"""Short host and native GPU probes on the three frozen projected-residual arms."""
import argparse
import fcntl
import json
import shlex
import shutil
from pathlib import Path

from paper80_v2.resident import _derive
from . import paired_residual_6788 as measured, projected_progress as previous
from .cache_followup_live import require
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file

ROOT = previous.ROOT.with_name('deepseek_projected_decode_causes_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-projected-decode-causes-20261126-v1'
ENTRY = 'moe_am.projected_cause'
FILES = ('projected_cause.py', 'projected_cause_host.py', 'projected_cause_kernels.py', 'warm_block_kernel_phases.py')
PROJECT = previous.PROJECT
PHASES = ('host', 'kernels')
publish = _derive(measured.retained.publish, (), ROOT=ROOT)
budget = _derive(previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def launch_command():
    return [f'--unit={UNIT}' if x.startswith('--unit=') else ENTRY if x == previous.ENTRY else x
            for x in previous.launch_command()]


def schedule(cfg, stage, _):
    require(stage == 'full', 'Unexpected probe phase')
    return [(round_no, method) for round_no, methods in enumerate(cfg['probe_order']) for method in methods]


def observe(ctx, arm, args, *, active, **options):
    mode = active.get('measurement')
    if mode is None:
        return measured.execute_request(ctx, arm, args, active=active, **options)
    from . import projected_cause_host, projected_cause_kernels
    probe = projected_cause_host if mode == 'host' else projected_cause_kernels
    with probe.capture(ctx) as recorder:
        result = measured.execute_request(ctx, arm, args, active=active, **options)
    result['_cause_recorder'] = recorder
    return result


def save_sample(folder, index, item, result, mode, files):
    from . import projected_cause_kernels
    steps = item['decode_steps']
    method = item['method']
    short = read_json(measured.ROOT/f'full/r0/{method}/diagnostic.json')[index]
    native = {k:item[k] for k in measured.NATIVE}
    require(steps == 8 and native == short['native'] and item['anchor_metadata_sha256'] == short['anchor_sha256'],
            'Changed native short generation, routing or group anchor')
    recorder = result.pop('_cause_recorder')
    data = recorder.resolve(steps) if mode == 'host' else projected_cause_kernels.finish(recorder, result)
    path = folder/f'sample{index}.json'
    atomic_json(path, dict(id=item['id'], method=method, index=index, phase=mode, steps=steps,
                          native=native, forecast_sha256=item['prediction_sha256'], measurement=data))
    files[path.name] = sha_file(path)


def make_worker():
    def adjust_worker(original, edits, **scope):
        edits = (*edits,
            ("'residual6788_' + job['attempt_nonce']", "'projected_cause_' + job['attempt_nonce']"),
            ("size = PREFIX if stage == 'screen' else 80", 'size = 2'),
            ("active.update(method=method, short=True, trace=False)",
             "active.update(method=method, short=True, trace=False, measurement=None)"),
            # Use the original short reference rows and normal, non-auditing predictor.
            ('                if round_no == 0:', '                if round_no < 0:'),
            ('active.update(short=False, trace=False)',
             "active.update(short=True, trace=False, measurement=PHASES[round_no])"),
            ('item, result = measured(index, row, full_refs[index], stage)',
             "item, result = measured(index, row, smoke_refs[index], 'smoke')\n"
             "                    save_sample(folder, index, item, result, PHASES[round_no], files)"),
        )
        scope.update(ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, schedule=schedule,
                     execute_request=observe, save_sample=save_sample, PHASES=PHASES)
        return _derive(original, edits, **scope)

    def adapt_factory(original, edits, **scope):
        return _derive(original, edits, _derive=adjust_worker, **scope)
    return _derive(measured.make_worker, (), _derive=adapt_factory)()


def configuration():
    cfg = read_json(previous.ROOT/'config.json')
    sealed = read_json(previous.ROOT/'complete.json')
    require(sealed['passed'] and sealed['requests'] == 80 and sealed['config_sha256'] == sha_file(previous.ROOT/'config.json')
            and sealed['report_sha256'] == sha_file(previous.ROOT/'report/complete.json'),
            'Missing sealed layer comparison')
    checked_outputs(previous.ROOT/'report',read_json(previous.ROOT/'report/complete.json')['files'])
    measured.verify_rank(read_json(measured.ROOT/'config.json'))
    required = {f'moe_am/{name}':sha_file(PROJECT/'moe_am'/name) for name in FILES}
    return dict(cfg, sources={**cfg['sources'], **required}, new_sources=list(required),
                progress_complete_sha256=sha_file(previous.ROOT/'complete.json'),
                probe_order=[list(measured.RUN_ORDER),list(reversed(measured.RUN_ORDER))],
                probe_requests=cfg['full_ids'][:2], probe_decode_steps=8,
                diagnostic_scope='Native model, short host and Kineto probes in separate reset streams.')


def run():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    (EXECUTION/'source').mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        try:
            cfg = configuration()
            path = ROOT/'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Probe configuration changed')
            budget(16 << 20)
            atomic_json(path, cfg)
            for name in FILES:
                shutil.copyfile(PROJECT/'moe_am'/name, EXECUTION/'source'/name)
            (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch_command())+'\n')
            attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'",repr(ENTRY)),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            out = ROOT/'full'
            job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),experiment_stage='full',
                       selected_optimization=None, output=str(out),config_sha256=sha_file(path))
            publish('probe')
            attempt('cause', out/'complete.json', None, gpu=True, job=job)
            require(read_json(out/'complete.json')['rows']==12, 'Incomplete short diagnostics')
            for round_no, method in schedule(cfg, 'full', None):
                measured.retained.prior.read_cell(out, cfg, round_no, method, 2)
            publish('report')
            from .projected_cause_report import report
            report_source = EXECUTION/'source/projected_cause_report.py'
            shutil.copyfile(PROJECT/'moe_am/projected_cause_report.py',report_source)
            proof = report(ROOT)
            checked_outputs(proof.parent, read_json(proof)['files'])
            atomic_json(ROOT/'complete.json',dict(passed=True, config_sha256=sha_file(path),
                        worker_sha256=sha_file(out/'complete.json'),owner_sha256=sha_file(ROOT/'owners/cause.json'),
                        report_sha256=sha_file(proof),report_source_sha256=sha_file(report_source)))
            publish('complete', report=str(proof.parent/'summary.md'))
        except BaseException as exc:
            publish('interrupted',error=repr(exc))
            raise


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('run','worker','status'))
    cli.add_argument('--job',type=Path)
    args=cli.parse_args()
    if args.action=='worker':
        if args.job is None: cli.error('worker requires --job')
        make_worker()(args.job)
    elif args.action=='run':
        run()
    else:
        print(json.dumps({p.name:read_json(p) for p in (ROOT/'status.json',ROOT/'full/progress.json') if p.exists()}))

if __name__=='__main__':
    main()
