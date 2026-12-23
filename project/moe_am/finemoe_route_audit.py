"""Check the released FineMoE graph against the frozen DeepSeek reference."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import os
import shlex
import shutil
from statistics import fmean
import sys
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import native_author_recheck_80 as sealed
from . import native_author_workload as workload
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .native_baselines_13g import child
from .paper1600_run_control import require_controller_limits


ENTRY = 'moe_am.finemoe_route_audit'
UNIT = 'moe-finemoe-route-audit-13g-v1'
BASE = Path('/opt/moe/project/data/finemoe_route_audit_13g_v1')
ROOT, EXECUTION = BASE / 'results', BASE / 'execution'
SEALED = sealed.ROOT / 'finemoe'
REQUESTS = (0, 5, 12, 26, 27, 39, 58, 64)
PROBE_TOKENS = 13


def publish(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **fields))


def budget(additional=0):
    from .paper_predictors_shared_80 import ROOT_BUDGET

    if shutil.disk_usage('/opt/moe/data').free - additional < 41 << 29:
        raise RuntimeError('20.5 GiB free disk reserve would be violated')
    return sealed.rebind(ROOT_BUDGET, BASE=BASE)(additional)


def command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == sealed.ENTRY else arg
            for arg in sealed.launch()]


def decode_ms(row):
    return row['decode_ms'] / row['decode_steps']


def same_output(a, b):
    return (a['stop_reason'], a['generated_ids']) == (b['stop_reason'], b['generated_ids'])


def archived(rows):
    from .finemoe_residual_report import paired

    fine, _, result = sealed.accepted('finemoe', rows)
    baseline = sealed.native_reference(rows)
    matches = [(i, a, b) for i, (a, b) in enumerate(zip(fine, baseline, strict=True)) if same_output(a, b)]
    different = [(i, a, b) for i, (a, b) in enumerate(zip(fine, baseline, strict=True)) if not same_output(a, b)]
    first = {str(i): next((pos for pos, (x, y) in enumerate(zip(a['generated_ids'], b['generated_ids']), 1)
                          if x != y), min(len(a['generated_ids']), len(b['generated_ids'])) + 1)
             for i, a, b in different}
    return dict(requests=len(rows), equal=len(matches), first_different_token=first,
                all_ms=[fmean(map(decode_ms, fine)), fmean(map(decode_ms, baseline))],
                equal_ms=[fmean(decode_ms(row[pos]) for row in matches) for pos in (1, 2)],
                different_ms=[fmean(decode_ms(row[pos]) for row in different) for pos in (1, 2)],
                equal_paired=paired(fine, baseline, exact=True), all_paired=paired(fine, baseline),
                author_settings=result['settings'])


def config():
    cohort = sealed.workload_config()
    rows = sealed.previous.load_cohort(cohort)
    cfg = read_json(SEALED / 'config.json')
    checked_outputs(Path(cfg['author_path']), cfg['author_sha256'])
    if any(cfg[key] != value for key, value in cohort.items()):
        raise ValueError('FineMoE used a different cohort')
    return dict(cfg, probe_indices=REQUESTS, probe_tokens=PROBE_TOKENS,
                adapter_sha256=sha_file(Path(__file__))), rows


def run():
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    budget(8 << 20)
    cfg, rows = config()
    atomic_json(ROOT / 'config.json', cfg)
    atomic_json(ROOT / 'archive-comparison.json', archived(rows))
    label = 'finemoe-route-audit'
    job = dict(stage=label, policy='author_gate_audit', arm='finemoe', round=0, binding=digest(cfg))
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
    publish('waiting_for_idle_gpu')
    try:
        attempt(label, ROOT / 'measurement.json', None, gpu=True, job=job)
        publish('complete')
    except BaseException as error:
        publish('interrupted', error=repr(error))
        raise


def worker(path):
    import pynvml

    job = read_json(path)
    cfg = read_json(ROOT / 'config.json')
    if job['binding'] != digest(cfg) or cfg['adapter_sha256'] != sha_file(Path(__file__)):
        raise ValueError('The FineMoE audit identity changed')
    checked_outputs(Path(cfg['author_path']), cfg['author_sha256'])
    folder = ROOT / 'attempts' / job['attempt_nonce']
    folder.mkdir(parents=True)
    env = dict(os.environ, PYTHONPATH=':'.join(('/opt/moe/project', cfg['author_path'], '/opt/moe/data/runtime_deps')),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['LD_LIBRARY_PATH'] = ':'.join(('/usr/local/lib/python3.12/site-packages/torch/lib',
                                      '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib',
                                      env.get('LD_LIBRARY_PATH', '')))
    lease = job['lease_path']
    peak = 0
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def sample():
        nonlocal peak
        peak = max(peak, int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used))
        if peak > cfg['gpu_sample_bytes']:
            raise RuntimeError(f'FineMoE exceeded the sampled 13 GB limit: {peak}')

    try:
        publish('loading_author_engine', attempt=str(folder))
        child([sys.executable, '-B', '-m', ENTRY, 'engine', '--output', str(folder), '--lease', str(lease)],
              folder / 'engine.log', env, lease, sample)
        result = read_json(folder / 'gate-probe.json')
        if result['requests'] != 2 * len(REQUESTS) or result['verified_dispatches'] == 0:
            raise ValueError('The FineMoE route audit is incomplete')
        eager = result['attention']['eager']
        if all(item['equal_layer_sets'] == item['layers'] and item['equal_greedy_tokens'] == item['tokens']
               and not item['exact_mix_math'].get('unequal_layers') for item in eager):
            publish('timing_aligned', attempt=str(folder), requests=cfg['requests'])
            child([sys.executable, '-B', '-m', ENTRY, 'timing', '--output', str(folder / 'aligned'),
                   '--lease', str(lease)], folder / 'aligned.log', env, lease, sample)
            aligned = read_json(folder / 'aligned/complete.json')
            if not aligned['passed'] or aligned['requests'] != cfg['requests']:
                raise ValueError('The full FineMoE run with aligned attention is incomplete')
    finally:
        pynvml.nvmlShutdown()
    files = {str(file.relative_to(ROOT)): sha_file(file) for file in folder.rglob('*.json')}
    atomic_json(ROOT / 'measurement.json',
                dict(**{k: job[k] for k in ('stage', 'policy', 'arm', 'round', 'binding')},
                     passed=True, files=files, peak_sample_bytes=peak, attempt=str(folder)))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=result['requests'], at=now()))


def golden(rows):
    from .paper1600_reference import request_folder
    from .paper_wildchat_events import unpack
    from .paper_wildchat_supervisor import ROOT as reference_root

    root = reference_root / 'accuracy/repeat80'
    hashes = read_json(root / 'complete.json')['request_metadata_sha256']
    ids = read_json(root / 'block-0000-0080/commit.json')['request_ids']
    if set(ids) != {row['id'] for row in rows} or len(ids) != len(rows):
        raise ValueError('The committed Gate traces cover a different cohort')
    reference = sealed.native_reference(rows)
    selected = []
    for index in REQUESTS:
        row = rows[index]
        folder = request_folder(root, row['id'], ids.index(row['id']), len(ids))
        p = folder / 'metadata.json'
        if sha_file(p) != hashes[row['id']]:
            raise ValueError('The source reference metadata changed')
        meta = read_json(p)
        path = folder / 'local.pwc'
        if sha_file(path) != meta['local_pwc_sha256'] or meta['input_ids'] != row['input_ids']:
            raise ValueError('The source Gate reference changed')
        rid, category, events = unpack(path.read_bytes())
        tokens = reference[index]['generated_ids'][:PROBE_TOKENS]
        if (rid, category) != (row['id'], row['category']) or tokens != meta['generated_token_ids'][:PROBE_TOKENS]:
            raise ValueError('Teacher forcing and native expert verification refer to different rows')
        events = events[:(len(tokens) - 1) * 26]
        if [(e['decode_step'], e['target_layer']) for e in events] != [
                (step, layer) for step in range(len(tokens) - 1) for layer in range(1, 27)]:
            raise ValueError('The native Gate trace is not in token/layer order')
        selected.append((index, row, tokens, [e['native_selected_experts'] for e in events]))
    return selected


def accumulator_probe(torch):
    import triton
    from finemoe.kernels.experts import _accumulate

    result = Counter()
    for scalar in (.0193, .043827, .12839, .209347, .5, .728195):
        value = torch.randn((1, 2048), dtype=torch.bfloat16, device='cuda')
        initial = torch.randn_like(value)
        weight = torch.full((1, 1), scalar, dtype=torch.float32, device='cuda')
        output = initial.clone()
        _accumulate[(triton.cdiv(value.numel(), 256),)](value, weight, output, 2048, 256, enable_fp_fusion=False)
        expected = initial.clone()
        token = torch.zeros(1, dtype=torch.int64, device='cuda')
        expected.index_add_(0, token, (value * weight).to(value.dtype))
        result['elements'] += value.numel()
        result['unequal'] += int((expected != output).sum().item())
        result['max_abs'] = max(result['max_abs'], float((expected.float() - output.float()).abs().max().item()))
    return dict(result)


class Trace:
    def __init__(self, engine):
        self.engine = engine
        self.dispatch = []
        self.math = Counter()
        self.audit_math = False

    def observe(self, layer, probabilities, selected):
        self.real = layer, selected.detach()

    def call(self, parent, ranked, hidden, weights, graph, shared):
        import torch
        from torch.nn import functional as F

        layer, selected = self.real
        ids = selected[0, -1].tolist()
        if (len(ranked) != 6 or len(set(ids)) != 6 or weights.dtype != torch.float32
                or tuple(weights.shape) != (6,) or
                ranked != [(j, (layer, ids[j])) for j in sorted(range(6), key=ids.__getitem__)]):
            raise ValueError('The native FineMoE dispatch changed the actual Gate or coefficient rank')
        value, shared_result = parent(ranked, hidden, weights, graph, shared)
        self.dispatch.append((layer, ids))
        if self.audit_math and len(self.dispatch) <= 52:
            expected = torch.zeros_like(hidden)
            token = torch.zeros(1, dtype=torch.int64, device=hidden.device)
            for rank, key in ranked:
                a, b = (t.to(hidden.device) for t in self.engine.cache.host_weights[key])
                gate, up = F.linear(hidden, a).chunk(2, dim=-1)
                down = F.linear(F.silu(gate) * up, b)
                expected.index_add_(0, token, (down * weights[rank].reshape(1, 1)).to(hidden.dtype))
            self.math['layers'] += 1
            if not torch.equal(value, expected):
                self.math['unequal_layers'] += 1
                self.math['unequal_elements'] += int((value != expected).sum().item())
                self.math['max_abs'] = max(self.math['max_abs'],
                                           float((value.float() - expected.float()).abs().max().item()))
        return value, shared_result


def force_tokens(model, row, tokens, torch):
    from transformers import LogitsProcessorList

    picks = []

    def choose(_ids, logits):
        position = len(picks)
        picks.append(logits.argmax(-1).detach())
        forced = torch.full_like(logits, float('-inf'))
        forced[:, tokens[position]] = 0
        return forced

    inputs = torch.tensor([row['input_ids']], dtype=torch.long, device='cuda')
    with torch.no_grad():
        output = model.generate(inputs, attention_mask=torch.ones_like(inputs), do_sample=False, use_cache=True,
                                max_new_tokens=len(tokens), logits_processor=LogitsProcessorList([choose]),
                                pad_token_id=model.generation_config.eos_token_id)
    if output[0, inputs.shape[1]:].tolist() != tokens:
        raise ValueError('Teacher forcing failed to replay the golden tokens')
    return torch.cat(picks).tolist()


def author_adapters():
    from .native_finemoe_13g import DeepSeekFineMoE, DeepSeekMoE, torch

    warm = torch.no_grad()(DeepSeekMoE.warmup.__wrapped__)
    forward = _derive(DeepSeekMoE.forward, (('weights[0].to(flat.dtype)', 'weights[0].float()'),))
    return DeepSeekFineMoE, torch, (patch.object(DeepSeekMoE, 'warmup', warm),
                                   patch.object(DeepSeekMoE, 'forward', forward))


def trace_request(engine, index, row, tokens, reference, torch):
    trace = Trace(engine)
    trace.audit_math = index in (26, 64)
    original, real_observer = engine.cache.compute_routed, engine.observe

    def observe(layer, probabilities, elected):
        trace.observe(layer, probabilities, elected)
        return real_observer(layer, probabilities, elected)

    engine.begin_request()
    try:
        with (patch.object(engine, 'observe', observe),
              patch.object(engine.cache, 'compute_routed', partial(trace.call, original))):
            picks = force_tokens(engine.model, row, tokens, torch)
    finally:
        engine.end_request()
    # Prefill precedes the decode frames recorded in the frozen reference.
    dispatch = trace.dispatch[-len(reference):]
    if len(dispatch) != len(reference) or [layer for layer, _ in dispatch] != [*range(26)] * (len(tokens) - 1):
        raise ValueError('The author dispatch trace does not cover the requested layers')
    differences = [dict(step=pos // 26 + 1, layer=layer + 1, actual=ids, reference=expected)
                   for pos, ((layer, ids), expected) in enumerate(zip(dispatch, reference, strict=True))
                   if set(ids) != set(expected)]
    return dict(index=index, id=row['id'], category=row['category'], equal_layer_sets=len(reference)-len(differences),
                layers=len(reference), different_routes=differences,
                equal_greedy_tokens=sum(a == b for a, b in zip(picks, tokens, strict=True)),
                tokens=len(tokens), exact_mix_math=dict(trace.math))


def experiment(output, lease):
    DeepSeekFineMoE, torch, adapters = author_adapters()
    cfg = read_json(ROOT / 'config.json')
    rows = sealed.previous.load_cohort(cfg)
    selected = golden(rows)
    check_lease(lease)
    workload.setup_gpu(cfg)
    arithmetic = accumulator_probe(torch)
    atomic_json(output / 'accumulator.json', arithmetic)
    print('Triton accumulator comparison', arithmetic, flush=True)
    results = {}
    with ExitStack() as stack:
        for adapter in adapters:
            stack.enter_context(adapter)
        engine = DeepSeekFineMoE(workload.load_deepseek(Path(cfg['model_path'])), cfg)
        try:
            for attention in ('sdpa', 'eager'):
                engine.model.set_attn_implementation(attention)
                items = results[attention] = []
                for index, row, tokens, reference in selected:
                    check_lease(lease)
                    answer = trace_request(engine, index, row, tokens, reference, torch)
                    items.append(answer)
                    atomic_json(output / f'{attention}-{index:02d}.json', answer)
                    publish('teacher_forced', attention=attention, completed=len(items),
                            requests=len(selected), attempt=str(output))
        finally:
            engine.close()
    all_items = [item for items in results.values() for item in items]
    atomic_json(output / 'gate-probe.json', dict(requests=len(all_items), attention=results, accumulator=arithmetic,
                verified_dispatches=sum(item['layers'] for item in all_items)))


def aligned_timing(output, lease):
    from types import SimpleNamespace

    builder, _, adapters = author_adapters()
    load_eager = _derive(workload.load_deepseek, (("attn_implementation='sdpa'", "attn_implementation='eager'"),))
    cfg = read_json(ROOT / 'config.json')
    args = SimpleNamespace(config=ROOT / 'config.json', output=output, lease=lease,
                           model=Path(cfg['model_path']), smoke=False)
    with ExitStack() as stack:
        for adapter in adapters:
            stack.enter_context(adapter)
        stack.enter_context(patch.object(workload, 'inputs', sealed.previous.load_cohort))
        stack.enter_context(patch.object(workload, 'load_deepseek', load_eager))
        workload.run(args, builder)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'engine', 'timing'))
    for flag in ('job', 'output', 'lease'):
        parser.add_argument('--' + flag, type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(command()))
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'engine':
        experiment(args.output, args.lease)
    elif args.action == 'timing':
        aligned_timing(args.output, args.lease)
    else:
        run()


if __name__ == '__main__':
    main()
