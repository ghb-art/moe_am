"""Run the refined LRU capacity grid on the archived 80/200 WildChat cohorts."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

from . import history_bank_capacity as capacity
from . import history_bank_capacity_report as metrics
from .common import atomic_json, digest, read_json, sha_file


def _as_arms(pairs):
    arms = [p if isinstance(p, capacity.Arm) else capacity.Arm(*p) for p in pairs]
    if not arms or len(arms) != len(set(arms)):
        raise ValueError('A capacity phase needs a nonempty, distinct set of arms')
    for arm in arms:
        if (type(arm.coarse) is not int or not (0 <= arm.coarse <= 1000 or arm.coarse == 1024)
                or type(arm.fine) is not int or arm.fine < 0
                or arm.policy != 'lru' or arm.stride != 1):
            raise ValueError(f'Unexpected replay rule for {arm}')
    return arms


def _archive_index(scope):
    """Authenticate original arm output hashes using its worker and owner receipts."""
    old = capacity.ROOT
    owner = old / f'{scope}_owner.json'
    worker = old / f'{scope}_worker.json'
    receipt = old / scope / 'complete.json'
    if (read_json(old / 'complete.json')['owner_sha256'][scope] != sha_file(owner)
            or read_json(owner)['sha256'] != sha_file(worker)
            or read_json(worker)['sha256'] != sha_file(receipt)):
        raise ValueError(f'Original {scope} receipts disagree')
    return read_json(receipt)['arms']


def _reference(output, source, hashes, *, timing):
    """Publish a read-only reference to an original completed arm, also on resume."""
    required = {'counts.npz', 'quality.json'}
    if timing:
        required.update(('timing.json', 'timing_complete.json'))
    if not required <= hashes.keys() or any(
            sha_file(source / name) != hashes[name] for name in required):
        raise ValueError(f'Reused capacity results changed for {source}')
    if not metrics.done(source, timing):
        raise ValueError(f'Reused capacity arm is incomplete: {source}')
    output.mkdir(exist_ok=True)
    pointer = output / 'reference.json'
    record = dict(directory=str(source), files={key: hashes[key] for key in sorted(required)})
    if pointer.exists():
        if read_json(pointer) != record:
            raise ValueError(f'Capacity reference changed: {output}')
    else:
        if any(output.iterdir()):
            raise ValueError(f'A reused arm already contains local results: {output}')
        atomic_json(pointer, record)


def arm_directory(folder, arm):
    """Return the directory holding the real counts, whether measured or referenced."""
    output = Path(folder) / arm.name
    pointer = output / 'reference.json'
    if not pointer.exists():
        return output
    expected = capacity.ROOT / output.parent.name / arm.name
    if read_json(pointer)['directory'] != str(expected):
        raise ValueError(f'Unexpected external capacity arm: {output}')
    return expected


def _summarize(output, arm, rows, groups, dev, reused):
    import numpy as np

    metadata = read_json(output / 'quality.json')
    with np.load(output / 'counts.npz', allow_pickle=False) as archive:
        counts = archive['counts']
    metrics.validate_counts(counts, rows, early=metadata['early'])
    summary = next(row for row in metrics.quality_rows(arm, counts, groups)
                   if (row['phase'], row['panel'], row['category']) == ('main', 'layers2_26', 'all'))
    memory = metadata['memory']
    summary.update(coarse=arm.coarse, fine=arm.fine, policy=arm.policy, stride=arm.stride,
                   numeric_payload_bytes=memory['borrowed_coarse_payload_bytes'] + memory['fine_preallocated_payload_bytes'],
                   score_workspace_bytes=memory['score_workspace_bytes'],
                   metadata_array_bytes=memory['metadata_array_bytes'],
                   metadata_python_bytes=memory['metadata_python_bytes'],
                   reused=reused, counts_path=str(output / 'counts.npz'),
                   counts_sha256=metadata['counts_sha256'])
    if dev:
        summary['timing_path'] = str(output / 'timing.json')
        summary.update({key: value for key, value in read_json(output / 'timing.json').items() if key != 'trials'})
    return summary


def _run(root, execution, pairs, scope, *, guard, budget):
    from . import capacity_grid_bank
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks

    root, execution = Path(root), Path(execution)
    arms = _as_arms(pairs)
    guard()
    orders = capacity.cohorts()
    previous_config = read_json(capacity.ROOT / 'config.json')
    if capacity.configuration(capacity.load_upstream(), orders) != previous_config:
        raise ValueError('Original replay sources, trace manifest or request order changed')
    rows = orders[scope]
    evaluated_ids = {row['id'] for row in rows}
    evaluated_groups = {row['document_group'] for row in rows}
    groups = metrics.groups_for(rows)
    dev = scope == 'development'
    archived = _archive_index(scope)
    binding = dict(scope=scope, arms=[arm.name for arm in arms],
                   prior_config_sha256=sha_file(capacity.ROOT / 'config.json'),
                   prior_receipt_sha256=sha_file(capacity.ROOT / scope / 'complete.json'),
                   cohort_sha256=digest(previous_config['cohorts'][scope]),
                   implementation_sha256=sha_file(Path(__file__)))
    if any(arm.coarse == 1024 for arm in arms):
        binding['extension'] = capacity_grid_bank.extension_bindings(root)
    folder = root / scope
    folder.mkdir(exist_ok=True, parents=True)
    plan = folder / 'plan.json'
    if plan.exists():
        if read_json(plan) != binding:
            raise ValueError(f'{scope} resumed with different inputs or capacities')
    else:
        atomic_json(plan, binding)

    summaries = []
    artifacts = {}
    ranked = read_json(capacity.previous.SELECTION)['representatives']
    progress = execution / f'{scope}_progress.json'
    with ExitStack() as resources:
        banks = None
        for position, arm in enumerate(arms):
            guard()
            output = folder / arm.name
            reused = arm.name in archived
            atomic_json(progress, dict(scope=scope, completed_arms=position, total=len(arms), arm=arm.name))
            print(scope, position + 1, '/', len(arms), arm.name, 'archived' if reused else 'replay', flush=True)
            if output.is_symlink():
                raise ValueError(f'Capacity results must use regular files: {output}')
            if reused:
                _reference(output, capacity.ROOT / scope / arm.name, archived[arm.name], timing=dev)
            else:
                if (output / 'reference.json').exists():
                    raise ValueError(f'New measurement unexpectedly refers to an archive: {output}')
                output.mkdir(exist_ok=True)
                if not metrics.done(output, dev):
                    if banks is None:
                        banks, _, _, _, embedding = resources.enter_context(load_banks(guard=guard, budget=budget))
                        params = context(str(MODEL))
                    arrays, coordinates, _ = banks['candidate']
                    bank = capacity_grid_bank.prefix_bank(
                        root, arrays, coordinates, ranked, arm.coarse, guard=guard)
                    if len(bank[1]) != arm.coarse:
                        raise ValueError(f'Unexpected coarse bank length for {arm.name}')
                    if any(row['request_id'] in evaluated_ids or row['document_group'] in evaluated_groups
                           for row in bank[1]):
                        raise ValueError(f'Historical representatives overlap evaluation for {arm.name}')
                    if not metrics.done(output, False):
                        capacity.evaluate(arm, bank, rows, params, embedding, scope, guard, {}, output)
                    if dev:
                        timing = capacity.formal_timing(arm, bank, rows, params, embedding, guard)
                        metrics.save_timing(output, timing)
                    del bank
            budget(2 << 20)
            summaries.append(_summarize(arm_directory(folder, arm), arm, rows, groups, dev, reused))
            artifacts[arm.name] = {path.name: sha_file(path) for path in output.iterdir() if path.is_file()}
    metrics.table(folder / 'arms.csv', summaries)
    outputs = {name: sha_file(folder / name) for name in ('arms.csv', 'plan.json')}
    atomic_json(folder / 'complete.json', dict(outputs=outputs, arms=artifacts))
    atomic_json(progress, dict(scope=scope, completed_arms=len(arms), total=len(arms)))
    return folder / 'complete.json'


def run_development(root, execution, pairs, *, guard, budget):
    """Replay the 80 development prompts and time the five fixed requests."""
    return _run(root, execution, pairs, 'development', guard=guard, budget=budget)


def run_validation(root, execution, pairs, order, *, guard, budget):
    """Replay one of the two sealed 200-prompt streams from a fresh LRU."""
    if str(order) not in ('17', '23'):
        raise ValueError('Refinement uses the original confirmation orders 17 and 23')
    return _run(root, execution, pairs, str(order), guard=guard, budget=budget)
