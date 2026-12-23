"""Test our grouped residual prediction on the released FineMoE engine."""

from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
from functools import partial
from pathlib import Path
import shlex
import shutil
import sys
from time import perf_counter_ns
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import deepseek_shifted_groups as shifted
from . import deepseek_shifted_handoff as previous
from . import finemoe_residual_copies as copies
from . import native_author_workload as workload
from . import native_baselines_80 as baseline
from . import native_baselines_report as tables
from . import native_ports_13g as ports
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .paper1600_run_control import require_controller_limits
from .paper_wildchat_supervisor import budget as stream_budget


ENTRY = 'moe_am.finemoe_residual_80'
ARM = 'finemoe_residual'
UNIT = 'moe-finemoe-residual-13g-80-v3'
ROOT = baseline.ROOT.with_name('deepseek_finemoe_residual_13g_80_v3')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
DIRECTORY = ROOT / ARM
STAGE = tables.label(ARM)
SOURCES = Path(__file__).parent
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)


def verify_layout(groups, caps):
    expected_groups = [dict(source=source, targets=list(targets)) for source, targets in shifted.GROUPS]
    if groups != expected_groups or caps != list(shifted.PLAN.caps):
        raise ValueError('The frozen eight-group layout changed')


def configuration():
    cohort = baseline.workload_config()
    rows = baseline.load_cohort(cohort)
    reference = baseline._read_accepted('finemoe', rows)
    if reference is None:
        raise ValueError('The previous FineMoE run must be accepted')
    settings = reference[2]['settings']
    reference_config = baseline.ROOT / 'finemoe/config.json'
    cfg = read_json(reference_config)
    if (reference[1]['binding'] != digest(cfg) or cfg['requests'] != 80
            or (settings['capacity'], settings['weight_bytes']) != (352, 6_090_129_408)
            or any(cfg[key] != cohort[key] for key in cohort)):
        raise ValueError('The earlier FineMoE cohort or native cache size changed')
    selected = previous.configuration()
    verify_layout(selected['shifted_groups'], selected['shifted_caps'])
    source = {**selected['sources'], **cfg['source_sha256']}
    # Bind the historical controller through its receipt and the current one
    # through the bytes that this worker actually imports.
    controller = 'native_baselines_80.py'
    source[controller] = sha_file(SOURCES / controller)
    for name in ('finemoe_residual_80.py', 'finemoe_residual_copies.py',
                 'finemoe_residual_runtime.py', 'finemoe_residual_report.py'):
        source[name] = sha_file(SOURCES / name)
    checked_outputs(SOURCES, source)
    artifact = cfg['artifacts'].copy()
    reference_path = baseline.ROOT / 'finemoe/measurement.json'
    artifact[str(reference_path)] = sha_file(reference_path)
    cfg['author_sha256'].update({name: sha_file(Path(cfg['author_path']) / name) for name in
                                 ('LICENSE', *(f'finemoe/csrc/{p}' for p in copies.CACHE_FILES))})
    return dict(cfg, engine=ARM, source_sha256=source, artifacts=artifact,
                predictor=selected['predictor'], groups=selected['shifted_groups'], caps=selected['shifted_caps'],
                expert_slots=settings['capacity'], expert_slot_bytes=settings['weight_bytes'],
                reference_measurement=str(reference_path), reference_config_sha256=sha_file(reference_config),
                score_adapter='Keep the original six softmax scores and distribute unused mass equally',
                provenance='FineMoE native dispatcher and expert graphs, residual forecasting only')


def publish(_engine, phase, **details):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **details))


run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))


def worker(job):
    supervisor = _derive(ports.worker, (
        ('    peak = 0',
         '    check_lease(lease)\n'
         '    binary = copies.build(Path(cfg["author_path"]), folder / "native")\n'
         '    env["FINEMOE_RESIDUAL_NATIVE"] = str(binary)\n'
         '    peak = 0'),
        ("'moe_am.' + cfg['module'], '--config'", f'{ENTRY!r}, "engine", "--config"'),
        ("base.child(args, folder / f'{phase}.log', env, lease, sample)",
         "base.child(args, folder / f'{phase}.log', env, lease, sample, "
         "timeout=600 if phase == 'smoke' else None)"),
    ), base=SimpleNamespace(ROOT=ROOT, SOURCE=SOURCES, child=baseline.base.child),
        publish=publish, copies=copies)
    supervisor(job)


measure = _derive(workload.measure, (
    ('engine.begin_request()', 'engine.begin_request(row)'),
    ('calls, first_decode = 0, None', 'calls, first_decode, done = 0, None, None'),
    ('engine.end_request()', 'engine.end_request(calls - 1 if done is not None else None)'),
))


def run_engine(args):
    import os
    import torch

    cfg = read_json(args.config)
    verify_layout(cfg['groups'], cfg['caps'])
    if torch.__version__ != '2.11.0+cu130' or sha_file(args.model / 'model.safetensors.index.json') != cfg['model_index_sha256']:
        raise ValueError('The pinned torch runtime or model identity changed')
    guard = partial(check_lease, args.lease)
    guard()
    workload.setup_gpu(cfg)
    counters = copies.install(Path(os.environ['FINEMOE_RESIDUAL_NATIVE']))
    from .finemoe_residual_runtime import FineMoEResidual

    rows = baseline.load_cohort(cfg)
    source = shifted.loader(previous.prior.trial.base.accepted.RequestLayout(cfg['caps'][1:]))
    started = perf_counter_ns()
    with ExitStack() as stack:
        banks = stack.enter_context(source(cfg['predictor'], args.model, guard, budget, rows,
                                          ('shifted',), check_rank=True))
        predictor = shifted.predictor_for(banks['shifted'])
        predictor.state.bindings.update(model_revision=cfg['model_revision'],
            source_revision=digest(cfg), coarse_sha256=digest(cfg['predictor']))
        engine = FineMoEResidual(workload.load_deepseek(args.model), cfg, predictor,
                                counters, guard, args.smoke, stack)
        stack.callback(engine.close)
        setup_ms = (perf_counter_ns() - started) / 1e6
        args.output.mkdir(parents=True, exist_ok=True)
        selected = rows[:2] if args.smoke else rows
        control = []
        if args.smoke:
            engine.enabled = False
            for row in selected:
                guard()
                item = measure(engine, row, 9)
                control.append(dict(item, **engine.summarize(item['decode_steps'])))
            engine.cache.clear()
            engine.enabled = True
        for index, row in enumerate(selected):
            guard()
            item = measure(engine, row, 9 if args.smoke else cfg['max_new_tokens'])
            item.update(engine.summarize(item['decode_steps']))
            if args.smoke:
                fields = ('generated_ids', 'stop_reason', 'decode_steps', 'native_ids')
                if any(item[k] != control[index][k] for k in fields):
                    raise ValueError(f'Prediction altered the real FineMoE execution: {row["id"]}')
                item['native_smoke_verified'] = True
            steps = item['decode_steps']
            delivery = item['delivery']
            if not (delivery['input_d2h_bytes'] == steps * 62 * 4096
                    and delivery['anchor_queries'] == steps * 8):
                raise ValueError('The handoff differs from the validated eight-group method')
            atomic_json(args.output / f'{index:04d}.json', item)
            if (index + 1) % 5 == 0 or args.smoke:
                print(f'{ARM} {index + 1}/{len(selected)}', flush=True)
        settings = engine.receipt()
    atomic_json(args.output / 'complete.json',
                dict(passed=True, requests=len(selected), setup_ms=setup_ms, settings=settings,
                     allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                     reserved_peak_bytes=torch.cuda.max_memory_reserved()))


def accepted(rows):
    reader = previous.prior.frozen.rebind(tables.accepted, BASE=SimpleNamespace(ROOT=ROOT))
    return reader(ARM, rows)


def report(cfg):
    from .finemoe_residual_report import report as write_report

    rows = baseline.load_cohort(cfg)
    observed, proof, final = accepted(rows)
    fine, old_proof, old_final = baseline._read_accepted('finemoe', rows)
    own, own_peak, _ = baseline.own_measurements(rows)['readback_handoff']
    budget(12 << 20)
    return write_report(ROOT, cfg, observed, proof, final, fine, old_proof, old_final, own, own_peak)


def launch():
    return [f'--unit={UNIT}' if token.startswith('--unit=') else
            ENTRY if token == baseline.ENTRY else token for token in baseline.launch()]


def run():
    require_controller_limits()
    cfg = configuration()
    budget(64 << 20)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = DIRECTORY / 'config.json'
        complete = ROOT / 'complete.json'
        if path.is_file() and read_json(path) != cfg:
            raise ValueError('Frozen FineMoE migration configuration changed')
        if complete.is_file():
            checked_outputs(ROOT, read_json(complete)['files'])
            return
        atomic_json(path, cfg)
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        for name in cfg['source_sha256']:
            shutil.copyfile(SOURCES / name, snapshot / name)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        job = dict(stage=STAGE, policy='author_runtime_residual', arm=ARM, round=0, binding=digest(cfg))
        publish(ARM, 'waiting_for_gpu', requests=80)
        try:
            run_stage(STAGE, DIRECTORY / 'measurement.json', None, gpu=True, job=job)
            files = report(cfg)
            atomic_json(complete, dict(passed=True, requests=80, files=files, at=now()))
            publish(ARM, 'complete', requests=80, formal_completed=80)
        except BaseException as error:
            publish(ARM, 'interrupted', error=repr(error))
            raise


def status():
    path = ROOT / 'status.json'
    value = read_json(path) if path.exists() else {'phase': 'not_started'}
    if value.get('attempt'):
        value['formal_completed'] = len(list((Path(value['attempt']) / 'formal').glob('[0-9][0-9][0-9][0-9].json')))
    return value


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'status', 'launch', 'worker', 'engine', 'report'))
    for field in ('job', 'config', 'output', 'lease', 'model'):
        parser.add_argument('--' + field, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.action == 'engine':
        run_engine(args)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        report(read_json(DIRECTORY / 'config.json'))
    elif args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        cfg = configuration()
        print(dict(requests=cfg['requests'], expert_slots=cfg['expert_slots'], binding=digest(cfg),
                   capacity=budget(64 << 20)))
    else:
        print(status())


if __name__ == '__main__':
    main()
