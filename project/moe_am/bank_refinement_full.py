"""Replay the locked capacity on the original 1,600-request native stream."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os

from . import history_bank_capacity as capacity
from . import paper1600_checkpoint as checkpoint
from . import paper1600_stream as stream
from . import wildchat_weight_1600 as reference
from . import wildchat_weight_completion as native
from .common import atomic_json, check_lease, read_json, sha_file
from .paper_wildchat_supervisor import budget as project_budget


def locked_arm(root, choice):
    if read_json(root / 'choice.json') != choice:
        raise ValueError('Final capacity differs from the locked validation selection')
    c, f = choice['coarse'], choice['fine']
    if type(c) is not int or type(f) is not int or not (1 <= c <= 1000 or c == 1024) or f < 1:
        raise ValueError('Invalid coarse or fine capacity')
    return capacity.Arm(c, f)


def save_active(folder, history, engine, end, *, total, budget):
    """Save only this block's active records, in the established restore format.

    The original writer enforces capacity 64. The original reader validates
    arbitrary capacities against the instantiated state, including every slot,
    source, generation, LRU order and GPU mapping.
    """
    import numpy as np
    state = history.state
    if (state.replacement_policy != 'lru' or history._request is not None
            or not checkpoint._boundary(end, total) or len(history.completed_requests) != end):
        raise ValueError('LRU checkpoint must follow a complete idle request block')
    order = list(state.lru_slots)
    expert = engine.snapshot_metadata()
    if expert is None:
        raise ValueError('The expert-cache engine is not drained')
    budget(sum(a.nbytes for a in state.fine.values()) + (1 << 20))
    # stream.run owns this fresh per-block directory. Its commit makes the
    # payload visible only after the manifest and every request have verified.
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    tmp = folder / 'fine.tmp'
    with tmp.open('xb') as out:
        np.savez(out, a=state.fine['values_a'][order], m=state.fine['values_m'][order],
                 keys_a=state.fine['keys_a'][:, order].transpose(1, 0, 2),
                 keys_m=state.fine['keys_m'][:, order].transpose(1, 0, 2),
                 flags=state.fine['flags'][:, order].T)
        out.flush()
        os.fsync(out.fileno())
    digest = sha_file(tmp)
    file = folder / f'fine-{digest}.npz'
    tmp.replace(file)
    original = list(state.source_refs)
    try:
        for i, slot in enumerate(order):
            state.source_refs[slot] = dict(trace_path=str(file), trace_sha256=digest,
                decode_step=state.coordinates[slot]['decode_step'], payload_index=i)
        fine = state.snapshot(stream_position=end, random_state=None)
    finally:
        state.source_refs[:] = original
    size = file.stat().st_size
    manifest = dict(schema=checkpoint.SCHEMA, checkpoint_kind='system', payload_name=file.name,
                    payload_sha256=digest, payload_bytes=size, fine=fine, expert=expert,
                    completed_requests=history.completed_requests, stream_position=end, stream_total=total)
    atomic_json(folder / 'checkpoint.json', manifest)
    return dict(stream_position=end, payload_bytes=size, payload_sha256=digest, slots=len(order))


def run_worker(root: Path, execution: Path, choice: dict, *, lease):
    import torch
    from . import capacity_grid_bank
    from .coarse1000_layer1_eval import Predictor26, replay_request
    from .coarse_replay import context
    from .paper1600_local import StreamHistory26
    from .paper1600_sealed_bank import load_banks

    reference.require(lease and torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1,
                      'A leased worker in the fixed runtime with one compute thread is required')
    guard = lambda: check_lease(lease)
    guard()
    arm = locked_arm(root, choice)
    folder = root / 'full1600'
    folder.mkdir(exist_ok=True)
    budget = lambda extra=0: project_budget(extra, root=root, execution=execution)
    job, rows, metadata_sha, commits, original = reference.source()
    selected = capacity.previous.SELECTION
    reference.require(sha_file(selected) == original['coarse_selection_sha256'],
                      'Frozen representatives changed')
    binding = dict(choice_sha256=sha_file(root / 'choice.json'), choice=arm.name,
                   implementation_sha256=sha_file(__file__), capacity_source_sha256=sha_file(capacity.__file__),
                   native_capture_source_sha256=sha_file(native.__file__), original=original,
                   weight=[0.5, 0.5], policy='lru', stride=1)
    if arm.coarse == 1024:
        binding['extension'] = capacity_grid_bank.extension_bindings(root)
    with load_banks(guard=guard, budget=budget) as (banks, *_):
        arrays, coords, audit = banks['candidate']
        reference.require(audit['selection_sha256'] == original['coarse_selection_sha256'],
                          'Loaded coarse bank differs from the selected one')
        bank = capacity_grid_bank.prefix_bank(
            root, arrays, coords, read_json(selected)['representatives'], arm.coarse, guard=guard)
        reference.require(len(bank[1]) == arm.coarse, 'Unexpected final coarse bank length')
        state = capacity.make_state(bank, arm)
        state.bindings.update(model_revision=job['model_revision'],
                              source_revision=read_json(reference.OLD / 'config.json')['dataset_revision'],
                              coarse_sha256=audit['selection_sha256'], choice_sha256=binding['choice_sha256'])
        params = context(job['model_path'])
        candidate = SimpleNamespace(state=state, completed_requests={}, _request=None,
                                    predictor=Predictor26(state, *params))
        control = StreamHistory26(arrays, coords, params, lease=lease)
        used_coordinates = (*coords, *bank[1])
        reference.require(not ({r['id'] for r in rows} & {r['request_id'] for r in used_coordinates})
                          and not ({r['document_group'] for r in rows} &
                                   {r['document_group'] for r in used_coordinates}),
                          'Final evaluation overlaps a fixed representative')
        # The existing capture uses its module ROOT only to locate memory
        # faults. Direct it to this attempt without editing its frozen source.
        with patch.object(native, 'ROOT', folder), native.native_capture(
                torch, job, rows, lease, guard) as (capture, engine):

            def score_one(row, index):
                old, truth = reference.reference(row, index, metadata_sha, commits)
                out = capture(row)
                n = out['decode_steps']
                reference.require((out['generated_token_ids'], out['stop_reason']) ==
                    (old['generated_token_ids'], old['stop_reason']) and len(truth) == n * 26
                    and out['route_checks'] == n * 26 and out['residual_checks'] == n * 54
                    and len(out['cache_checks']) == n + 1, f'Native generation differs for {row["id"]}')

                def replay(history):
                    if row['id'] in history.completed_requests:
                        raise ValueError('A completed request cannot reenter the history')
                    item = replay_request(history.state, history.predictor, row, out['trace'],
                                          out['supplement'], guard=guard)
                    history.completed_requests[row['id']] = n
                    return item['events']

                if index < 2:
                    for actual, saved in zip(replay(control), truth, strict=True):
                        reference.require(all(actual[k] == saved[k] for k in reference.FIELDS),
                                          'Full-bank predictor control differs from original reference')
                counts = dict(candidate=native.count_scores(replay(candidate), truth),
                              baseline=native.count_scores(truth, truth))
                return dict(request_id=row['id'], category=row['category'], decode_steps=n,
                            counts=counts, native_labels_verified=len(truth),
                            original_50_reference_checked=index < 2)

            def write(directory, index, row, value):
                name = f'requests/{index:04d}.json'
                atomic_json(directory / name, value)
                return [name]

            def restore(directory, end):
                receipt = checkpoint.restore(directory, candidate, engine, observe=guard)
                reference.require(receipt['stream_position'] == end and
                    set(candidate.completed_requests) == {r['id'] for r in rows[:end]},
                    'Capacity restore differs from the stream prefix')

            measured = stream.run(folder / 'stream', rows, arm='local', binding=binding,
                run_one=score_one, write_result=write,
                save_checkpoint=lambda p, end: save_active(p, candidate, engine, end, total=len(rows), budget=budget),
                restore_checkpoint=restore, guard=guard, budget=budget,
                progress=lambda p: atomic_json(folder / 'progress.json', p))
    reference.require(measured['completed'] == native.TOTAL and measured['blocks'] == native.TOTAL // native.BLOCK,
                      'Final evaluation still has uncommitted requests')
    guard()
    atomic_json(folder / 'worker_complete.json', dict(choice=choice, binding=binding, stream=measured,
                                                       budget=budget()))
