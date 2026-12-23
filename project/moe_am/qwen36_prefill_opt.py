"""Optimize Qwen prompt routing with the accepted one-layer residual predictor."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import qwen36_finemoe_cache as cache, qwen36_prefill_cache as prompt_cache
from . import qwen36_prefill_route as prompt, qwen36_residual_adapt_live as live
from .cache_followup_queue import stage_attempt
from .common import digest, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper_wildchat_supervisor import budget as stream_budget


ROOT = live.ROOT.with_name('qwen36_prefill_optimized_v1')
EXECUTION = live.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.qwen36_prefill_opt'
UNIT = 'moe-qwen36-prefill-optimized-24g-v1'
SCREEN = ('reference', 'resident', 'direct')
ARMS = (*SCREEN, 'confirm')
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(live.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),
    ('from .paper1600_run_control import MODEL_PATH', 'from .qwen36_spec import MODEL_PATH')),
    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def requests(method):
    full = live.base.requests()
    if method == 'confirm':
        return full
    counts = Counter()
    sample = []
    for row in full:
        category = row['category']
        if counts[category] < 2:
            sample.append(row)
            counts[category] += 1
    if len(sample) != 16:
        raise ValueError('Expected two sealed screening requests per WildChat category')
    return sample


def configuration(method):
    cfg = live.configuration(live.METHOD)
    previous = live.ROOT/'adapted/config.json'
    if cfg != read_json(previous):
        raise ValueError('The accepted one-layer Qwen implementation changed')
    variant = read_json(ROOT/'screen.json')['chosen'] if method == 'confirm' else method
    cfg.update(method=method, variant=variant, ids=[row['id'] for row in requests(method)],
               adaptation_sha256=sha_file(previous), prompt_lookahead=(3 if variant != 'reference' else 1),
               pinned_prompt_weights=(variant == 'direct'))
    cfg['source'].update({str(file): sha_file(file)
                         for file in (Path(__file__), Path(prompt_cache.__file__), Path(prompt.__file__))})
    return cfg


original_engine = rebind(live.build_engine, ROOT=ROOT)
original_implementation = live.pilot.implementation
prompt_forward = _derive(live.pilot.native.GraphEngine._forward, (
    ('routed, shared_output = route_prompt(flat, selected, weights, self.cache, layer, TOP_K,\n'
     '            partial(shared, block), gather=True,\n'
     "            first_expert=partial(first_prompt_expert, self.torch, self.native) if self.mode == 'ours' else None)",
     'routed, shared_output = ordered_prompt(flat, selected, weights, self.cache, layer, TOP_K,\n'
     '            partial(shared, block), self.native)'),
), ordered_prompt=prompt.route_prompt)


def implementation(design, scale):
    result = original_implementation(design, scale)

    class Graph(result.Graph):
        _forward = prompt_forward

    result.Graph = Graph
    return result


def build_engine(model, modules, method, attempt, guard, history):
    cfg = read_json(ROOT/method/'config.json')
    direct = cfg['pinned_prompt_weights']
    pinned = prompt_cache.pin_projections(modules, guard) if direct else 0
    if direct and pinned != 40 * 256 * cache.EXPERT_BYTES:
        raise ValueError('Pinned Qwen master inventory differs from the checkpoint')
    with ExitStack() as stack:
        if cfg['variant'] != 'reference':
            stack.enter_context(patch.object(cache, 'build', partial(prompt_cache.build, direct=direct)))
            stack.enter_context(patch.object(live.pilot, 'implementation', implementation))
        engine, scorer, bank, setup = original_engine(model, modules, method, attempt, guard, history)
    setup.update(prefill_variant=cfg['variant'], host_pinned_expert_bytes=pinned,
                 host_pinned_total_bytes=pinned + setup['pinned_staging_bytes'],
                 expert_prefill_window=cfg['prompt_lookahead'])
    return engine, scorer, bank, setup


fingerprinted = _derive(live.base.measure, (
    ('        result.update(quality(actor, engine.routes))',
     '        result.update(quality(actor, engine.routes))\n'
     '        result["prediction_sha256"] = digest(sorted(actor.forecasts.items()))'),
))


def measure(model, tokenizer, engine, scorer, bank, row, guard, maximum):
    if maximum != 9:
        return fingerprinted(model, tokenizer, engine, scorer, bank, row, guard, maximum)
    gates, outputs = {}, {}

    def save(table, layer, extract, _module, _args, value):
        if engine.step == -1:
            table[layer] = extract(value).detach().clone()

    with ExitStack() as hooks:
        for layer, (_, _, block, _) in engine.modules.items():
            gate = block.gate.register_forward_hook(partial(save, gates, layer, lambda out: out[2]))
            output = block.register_forward_hook(partial(save, outputs, layer, lambda out: out))
            hooks.callback(gate.remove)
            hooks.callback(output.remove)
        receipt, real = fingerprinted(model, tokenizer, engine, scorer, bank, row, guard, maximum)
    for name, table in (('prefill_gate_sha256', gates), ('prefill_moe_sha256', outputs)):
        if len(table) != len(engine.modules):
            raise ValueError('The real Qwen prompt audit needs every routed layer')
        receipt[name] = [sha256(table[layer].contiguous().view(engine.torch.uint8).cpu().numpy().tobytes()).hexdigest()
                         for layer in engine.modules]
    return receipt, real


worker = _derive(live.base.worker, (
    ('                rows = requests()', '                rows = requests(method)'),
    ('                  peak_sample_bytes=sampler.max_device_used_bytes, results=str(attempt))',
     '                  peak_sample_bytes=sampler.max_device_used_bytes, results=str(attempt),\n'
     '                  host_peak_bytes=int(Path("/sys/fs/cgroup/memory.peak").read_text()))'),
), ROOT=ROOT, budget=budget, configuration=configuration, build_engine=build_engine, measure=measure,
    requests=requests)


def launch(_method=None, _smoke=False):
    original = live.launch()
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == live.ENTRY else arg
            for arg in original[:-2]]


control = rebind(live.base.control, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, configuration=configuration,
                 publish=publish, launch=launch, run_stage=run_stage)


def controller():
    from .qwen36_prefill_opt_report import screen, report

    for method in SCREEN:
        control(method, False)
    result = screen()
    if result['chosen'] != 'reference':
        control('confirm', False)
    print(report(), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        configuration('reference')
        budget(64 << 20)
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        controller()
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'report':
        from .qwen36_prefill_opt_report import report
        print(report(), flush=True)
    else:
        for method in ARMS:
            path = ROOT/method/'progress.json'
            if path.is_file():
                print(method, read_json(path))
        state = ROOT/'status.json'
        if state.is_file():
            print(read_json(state))


if __name__ == '__main__':
    main()
