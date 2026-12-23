"""Compare Qwen staged, direct, and batched decode in one pinned worker."""

from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import subprocess
from time import monotonic
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import qwen36_decode_cache as native, qwen36_prefill_opt as prefill
from .cache_followup_queue import stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper_wildchat_supervisor import budget as stream_budget


ROOT = prefill.ROOT.with_name('qwen36_decode_optimized_v1')
EXECUTION = prefill.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.qwen36_decode_opt'
UNIT = 'moe-qwen36-decode-optimized-24g-v1'
MODES = dict(staged=0, direct=1, batch=2)
ORDER = ('direct', 'staged', 'batch')
base = prefill.live.base
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(prefill.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),
    ('from .paper1600_run_control import MODEL_PATH', 'from .qwen36_spec import MODEL_PATH')),
    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def requests(method):
    return prefill.requests(method)


def configuration(method):
    if method != 'confirm':
        raise ValueError('The Qwen decode modes share one confirmation worker')
    cfg = prefill.configuration('confirm')
    previous = prefill.ROOT/'confirm/config.json'
    if read_json(previous) != cfg or cfg['variant'] != 'direct':
        raise ValueError('The accepted Qwen prefill route and pinned storage changed')
    cfg.update(decode_options=MODES, screen_order=list(ORDER),
               screen_ids=[row['id'] for row in requests('direct')],
               previous_prefill_config_sha256=sha_file(previous))
    cfg['source'].update({str(path): sha_file(path) for path in (Path(__file__), Path(native.__file__))})
    return cfg


build_engine = rebind(prefill.build_engine, ROOT=ROOT,
    original_engine=rebind(prefill.original_engine, ROOT=ROOT),
    prompt_cache=SimpleNamespace(build=native.build, pin_projections=prefill.prompt_cache.pin_projections))


def measure(model, tokenizer, engine, scorer, bank, row, guard, maximum):
    engine.cache.mark_gate(-1, -1)
    if maximum != 9:
        return prefill.measure(model, tokenizer, engine, scorer, bank, row, guard, maximum)
    outputs = {}

    def observe(layer, _module, _args, value):
        if engine.step >= 0:
            outputs[engine.step, layer] = value.detach().clone()

    with ExitStack() as hooks:
        for layer, (_, _, block, _) in engine.modules.items():
            hook = block.register_forward_hook(partial(observe, layer))
            hooks.callback(hook.remove)
        item, route = prefill.measure(model, tokenizer, engine, scorer, bank, row, guard, maximum)
    if len(outputs) != item['decode_steps'] * len(engine.modules):
        raise ValueError('Incomplete Qwen decode audit')
    fingerprint = sha256()
    for key in sorted(outputs):
        fingerprint.update(outputs[key].contiguous().view(engine.torch.uint8).cpu().numpy().tobytes())
    item['decode_moe_sha256'] = fingerprint.hexdigest()
    return item, route


def latency(items):
    return dict(decode_ms_token=sum(row['decode_ms'] for row in items)/sum(row['decode_steps'] for row in items),
                ttft_ms=fmean(row['ttft_ms'] for row in items),
                request_ms=fmean(row['request_ms'] for row in items))


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    from .cache_transfer_probe import nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .paper1600_cleanup import close_resources
    from .qwen36_evaluate import load_record
    from .qwen36_prefill_opt_report import NATIVE, require_same
    from .token_endpoint_timing import hf_endpoints
    import sys

    job = read_json(path)
    method = job['arm']
    folder = ROOT/method
    cfg = read_json(folder/'config.json')
    if cfg != configuration(method) or job['binding'] != digest(cfg):
        raise ValueError('The Qwen decode sources or inputs changed after freezing')
    torch.set_num_threads(1)
    lease = job['lease_path']
    check_lease(lease)
    attempt = folder/'attempts'/job['attempt_nonce']
    attempt.mkdir(parents=True, exist_ok=False)
    files, screens = {}, {}
    started = monotonic()

    def save(target, item, manifest):
        budget(128 << 10)
        atomic_json(target, item)
        manifest[str(target.relative_to(folder))] = sha_file(target)

    def track(phase, count, total):
        atomic_json(folder/'progress.json', dict(phase=phase, completed=count, total=total, updated=now()))

    sampler = SampledMemoryGuard(nvml_snapshot, base.prior.enforce, lease, interval=.5, stale_after=3.,
                                 fault_path=attempt/'memory_fault.json').start()
    engine = None
    try:
        track('load', 0, len(cfg['ids']))
        labels, truth, history = base.prior.inputs()
        model, modules, tokenizer, setup = base.prior.runtime.load_model(base.spec.MODEL_PATH, sampler)
        with torch.inference_mode(), hf_endpoints():
            track('engine', 0, len(cfg['ids']))
            engine, scorer, bank, engine_setup = build_engine(model, modules, method, attempt, sampler, history)
            sampler()
            setup.update(engine_setup, initialized_seconds=monotonic()-started,
                         gpu_allocated_bytes=torch.cuda.memory_allocated(),
                         gpu_reserved_bytes=torch.cuda.memory_reserved())

            def arm(name, target, manifest, inputs, phase):
                engine.cache.clear()
                engine.native.set_decode_mode(engine.cache._native, MODES[name])
                bank.clock.clear()
                bank.group.clear()
                smokes, rows = [], []
                for i, rid in enumerate(cfg['smoke']):
                    track(phase+'_smoke', i, len(cfg['smoke']))
                    item, route = measure(model, tokenizer, engine, scorer, bank, labels[rid], sampler, 9)
                    trace = truth[rid]
                    tokens = item['generated_ids'] == read_json(trace['metadata_path'])['generated_token_ids'][:9]
                    routes = torch.equal(route, load_record(trace)['expert_ids'][:len(route)])
                    if not tokens or not routes:
                        raise ValueError(f'Qwen {name} smoke differs from the real BF16 reference')
                    item.update(reference_tokens=tokens, reference_routes=routes)
                    save(target/f'smoke_{i}.json', item, manifest)
                    smokes.append(item)
                engine.cache.clear()
                for i, row in enumerate(inputs, 1):
                    sampler()
                    track(phase, i-1, len(inputs))
                    item, _ = measure(model, tokenizer, engine, scorer, bank, row, sampler, cfg['max_new_tokens'])
                    save(target/'timing'/f'{i:03d}.json', item, manifest)
                    rows.append(item)
                    print(f'{phase} WildChat {i}/{len(inputs)}', flush=True)
                return smokes, rows

            checks = (*NATIVE, 'prediction_sha256', 'prefill_gate_sha256',
                      'prefill_moe_sha256', 'decode_moe_sha256')
            results = {}
            pilot = requests('direct')
            for name in ORDER:
                results[name] = arm(name, attempt/'screen'/name, screens, pilot, 'screen_'+name)
                require_same(results[name][0], results[ORDER[0]][0], checks)
                require_same(results[name][1], results[ORDER[0]][1], (*NATIVE, 'prediction_sha256', 'layers'))
            table = {name: latency(items) for name, (_, items) in results.items()}
            chosen = min(table, key=lambda name: table[name]['decode_ms_token'])
            setup.update(screen=table, selected_decode=chosen, screen_files=screens)
            save(attempt/'setup.json', setup, files)
            print(dict(screen=table, selected=chosen), flush=True)
            final, rows = arm(chosen, attempt, files, requests('confirm'), 'confirm')
            require_same(final, results[ORDER[0]][0], checks)
    finally:
        close_resources(engine, sampler, sys.exception(), close_slots=lambda obj: obj.close())
    check_lease(lease)
    identity = {key: job[key] for key in ('stage', 'arm', 'policy', 'round', 'binding')}
    receipt = dict(**identity, passed=True, files=files, requests=len(rows), seconds=monotonic()-started,
                   peak_sample_bytes=sampler.max_device_used_bytes, results=str(attempt),
                   host_peak_bytes=int(Path('/sys/fs/cgroup/memory.peak').read_text()))
    atomic_json(folder/'timing.json', receipt)
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=len(rows)+len(cfg['smoke']), at=now()))
    track('worker_finished', len(rows), len(rows))


def launch(_method=None, _smoke=False):
    return [f'--unit={UNIT}' if part.startswith('--unit=') else ENTRY if part == prefill.ENTRY else part
            for part in prefill.launch()]


control = rebind(base.control, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, configuration=configuration,
                 publish=publish, launch=launch, run_stage=run_stage)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        configuration('confirm')
        budget(64 << 20)
        subprocess.run(launch(), check=True)
    elif args.action == 'worker':
        worker(args.job)
    elif args.action in ('run', 'report'):
        from .qwen36_decode_opt_report import report

        if args.action == 'run':
            try:
                control('confirm', False)
            except RuntimeError as error:
                if 'scientific result saved but platform revoked before clean exit' not in str(error):
                    raise
                print(repr(error), flush=True)
        print(report(), flush=True)
    else:
        for path in (ROOT/'status.json', ROOT/'confirm/progress.json'):
            if path.is_file():
                print(read_json(path))


if __name__ == '__main__':
    main()
