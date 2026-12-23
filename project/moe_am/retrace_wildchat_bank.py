"""Build Qwen score histories from the same independent prompts as DeepSeek."""

from contextlib import contextmanager
from fractions import Fraction
from itertools import groupby
import json
from operator import itemgetter
from pathlib import Path
from shutil import disk_usage
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import history_bank_capacity as deep_bank
from . import qwen36_spec as spec, wildchat1600_queue as queue, wildchat1600_runtime as live
from .common import atomic_json, digest, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper_wildchat_supervisor import FREE_RESERVE


INPUTS = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/inputs/build.jsonl')
SELECTION = deep_bank.previous.SELECTION
RETAIN = 4


def inputs(test):
    from .wildchat_data import GroupPool

    selection = read_json(SELECTION)
    selected = selection['representatives'][:384]
    by_id = {point['request_id']: point for point in selected}
    with INPUTS.open(encoding='utf-8') as stream:
        rows = sorted((row for row in map(json.loads, stream) if row['id'] in by_id), key=lambda row: row['id'])
    if (not selection['passed'] or len(selected) != 384 or len(rows) != len(by_id)
            or {r['id'] for r in rows} != by_id.keys()
            or any(r['document_group'] != by_id[r['id']]['document_group'] or r['truncated'] for r in rows)):
        raise ValueError('The selected DeepSeek coordinates do not bind the original WildChat prompts')
    disjoint = ('id', 'document_group', 'normalized_text_sha256', 'input_ids_sha256')
    if any({row[key] for row in rows} & {row[key] for row in test} for key in disjoint):
        raise ValueError('The shared WildChat construction and evaluation sets overlap')
    lookup = GroupPool(rows)
    if any(lookup.matching(row) for row in test):
        raise ValueError('A WildChat evaluation input shares a turn or near-duplicate with the construction set')
    plan = dict(dataset='WildChat', inputs=str(INPUTS), input_sha256=sha_file(INPUTS),
                deepseek_selection=str(SELECTION), selection_sha256=sha_file(SELECTION),
                model_revision=spec.REVISION, tested_independence=[*disjoint, 'turn_identifiers', 'word_5gram_jaccard_0.90'],
                candidate_rows_per_request=RETAIN,
                request_ids=[row['id'] for row in rows], deepseek_coords=[
                    [p['request_id'], p['decode_step']] for p in selected], coarse=384)
    return rows, plan


def sample_positions(steps):
    """Keep the first distinct legal positions visited by Qwen's existing sampler."""
    if steps <= 1:
        return []
    taken = {}
    for level in range(1, 9):
        for part in range(1, 2**level, 2):
            step = 1 + min(steps - 2, int((steps - 1) * Fraction(part, 2**level)))
            taken[step] = None
            if len(taken) == RETAIN:
                return list(taken)
    return list(taken)


def save_tensors(path, **payload):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    save_file({name: value.contiguous() for name, value in payload.items()}, str(temporary))
    temporary.replace(path)


class BuildRequests(live.Requests):
    def save(self, item, keys, delta, positions):
        self.guard()
        row = self.rows[self.index]
        if item['id'] != row['id'] or item['decode_steps'] != len(item['generated_ids']) - 1:
            raise ValueError('Qwen construction trace differs from the scheduled input')
        if not 0 <= item['decode_steps'] < self.cfg['max_new_tokens'] or positions != sample_positions(item['decode_steps']):
            raise ValueError('Qwen construction trace changed the legal decode interval')
        path = self.folder / 'requests' / f'{self.index:04d}.json'
        payload = self.folder / 'candidates' / f'{self.index:04d}.safetensors'
        if path.exists():
            raise ValueError('Refusing to replace a completed Qwen construction request')
        if disk_usage(self.folder).free < FREE_RESERVE + keys.nbytes + delta.nbytes + (1 << 20):
            raise RuntimeError('20 GiB free disk reserve would be violated')
        save_tensors(payload, keys=keys, delta=delta)
        atomic_json(path, dict(index=self.index, binding=self.job['binding'], id=row['id'],
            document_group=row['document_group'], category=row['category'], source_input_sha256=row['input_ids_sha256'],
            model_input_sha256=digest(item['input_ids']), input_ids=item['input_ids'], generated_ids=item['generated_ids'],
            native_sha256=item['native_sha256'], n_decode=item['decode_steps'], stop_reason=item['stop_reason'],
            positions=positions, payload=str(payload.relative_to(self.folder)), payload_sha256=sha_file(payload),
            attempt=self.job['attempt_nonce']))
        self.index += 1
        if self.index == 1 or self.index % 10 == 0 or self.index == len(self.rows):
            queue.progress('qwen', self.method, 'building_wildchat', completed=self.index, total=len(self.rows))


def collect(run, lifetime):
    import torch

    from . import qwen36_baseline_repairs as repairs, qwen36_group_live as grouped
    from . import qwen36_wildchat_24g as base, qwen36_wildchat_retest as recent
    from .cache_transfer_probe import nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .qwen36_prefill_opt import prompt_forward
    from .token_endpoint_timing import hf_endpoints

    guard = SampledMemoryGuard(nvml_snapshot, base.prior.enforce, run.job['lease_path'],
                               fault_path=run.attempt / 'memory_fault.json').start()
    lifetime.callback(guard.stop)
    lifetime.enter_context(torch.inference_mode())
    lifetime.enter_context(hf_endpoints())
    model, modules, tokenizer, setup = base.prior.runtime.load_model(spec.MODEL_PATH, guard)

    class Capture(grouped.Actor):
        def __init__(self, torch, cache, _, gpu, _cpu, _guard):
            self.gpu, self.cache = gpu, cache

        def enter(self, step, layer):
            self.cache.mark_gate(step, layer)

        def embedding(self, step, value):
            self.enter(step, -1)
            self.gpu[step, spec.LAYERS].copy_(value.reshape(-1))

        def release(self, _step, _layer):
            pass

        def token_done(self, _step):
            pass

        def finish(self):
            pass

    class CollectionGraph(grouped.Graph):
        begin = rebind(grouped.Graph.begin, Prediction=lambda *_: None, ResidualActor=Capture)
        _forward = prompt_forward

        def end(self):
            super().end()

    def no_history(*args):
        return (None,) * 4

    with patch.object(recent, 'build_banks', no_history), patch.object(grouped, 'Graph', CollectionGraph):
        backend, _, metadata = recent.build_engine(model, modules, 'ours', run.attempt, guard, ())
    lifetime.callback(backend.close)
    scorer = grouped.GROUPED.scorer(modules, epsilon=model.config.text_config.rms_norm_eps)
    atomic_json(run.attempt / 'setup.json', dict(setup, **metadata, prediction_during_build=False))
    for row in run.pending:
        guard()
        item, _ = base.measure(model, tokenizer, backend, None, None, row, guard, run.cfg['max_new_tokens'])
        positions = sample_positions(item['decode_steps'])
        batch = backend.gpu_history[positions].cpu() if positions else backend.gpu_history[:0].cpu()
        z, a = batch[:, :spec.LAYERS + 1], batch[:, spec.LAYERS + 1:]
        if not torch.equal((z[:, spec.LAYERS] + a[:, 0]).view(torch.uint16), z[:, 0].view(torch.uint16)):
            raise ValueError('Qwen construction embedding and attention do not reproduce the layer-0 residual')
        keys, delta, valid = scorer.table(z, a, a[:, :0])
        if not bool(valid.all()):
            raise ValueError('A sampled Qwen construction coordinate has invalid projected values')
        run.save(item, keys, delta, positions)


def finalize(run, receipts):
    import torch
    from safetensors.torch import load_file

    from .qwen36_grouped_cpu import choose_history

    torch.set_num_threads(1)
    coordinates = choose_history(receipts)
    requests = {row['id']: row for row in receipts}
    keys, deltas = [], []
    files = {row['payload']: row['payload_sha256'] for row in receipts}
    queue.checked_outputs(run.folder, files)
    for rid, points in groupby(coordinates, key=itemgetter(0)):
        run.guard()
        receipt = requests[rid]
        path = run.folder / receipt['payload']
        payload = load_file(path, device='cpu')
        available = {step: index for index, step in enumerate(receipt['positions'])}
        selected = [step for _, step in points]
        if not set(selected) <= available.keys():
            raise ValueError(f'Missing Qwen representative positions for {rid}: {sorted(set(selected) - available.keys())}')
        indices = [available[step] for step in selected]
        keys.append(payload['keys'][indices])
        deltas.append(payload['delta'][indices])
    path = run.folder / 'bank.safetensors'
    if disk_usage(run.folder).free < FREE_RESERVE + sum(t.nbytes for t in (*keys, *deltas)) + (1 << 20):
        raise RuntimeError('20 GiB free disk reserve would be violated')
    save_tensors(path, keys=torch.cat(keys).transpose(0, 1), delta=torch.cat(deltas))
    manifest = run.folder / 'bank.json'
    atomic_json(manifest, dict(dataset='WildChat', revision=spec.REVISION, coordinates=coordinates,
        records=len(coordinates), requests=len(receipts), represented_requests=len({rid for rid, _ in coordinates}),
        input_sha256=run.cfg['input_sha256'], binding=run.job['binding'],
        bank_sha256=sha_file(path), bank_bytes=path.stat().st_size))
    return dict(files, **{name: sha_file(run.folder / name) for name in ('bank.safetensors', 'bank.json')})


def load_bank(folder, guard):
    from safetensors.torch import load_file

    folder = Path(folder)
    manifest = read_json(folder / 'bank.json')
    path = folder / 'bank.safetensors'
    guard()
    if (manifest['revision'] != spec.REVISION or manifest['records'] != 384
            or sha_file(path) != manifest['bank_sha256']):
        raise ValueError('The sealed Qwen WildChat history changed')
    data = load_file(path, device='cpu')
    return (data['keys'], data['delta']), tuple(map(tuple, manifest['coordinates']))


@contextmanager
def workspace(folder, rows, plan):
    with patch.multiple(queue, COUNT=len(rows), directory=lambda *_: folder,
                        cohort=lambda: (rows, {'rows_sha256': digest(plan)})):
        yield


worker = _derive(live.worker, ((
    '    segments = {r[\'attempt\'] for r in receipts}',
    '    bank_files = finalize(run, receipts)\n'
    "    segments = {r['attempt'] for r in receipts}",
), (
    '    atomic_json(run.folder / \'measurement.json\', dict(',
    "    files.update(bank_files)\n    atomic_json(run.folder / 'measurement.json', dict(",
)), Requests=BuildRequests, finalize=finalize)
engine = rebind(live.engine, Requests=BuildRequests, qwen_engine=collect)
