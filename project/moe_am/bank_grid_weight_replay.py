"""Replay every capacity, including the reference, using the locked retrieval weight."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from weakref import WeakSet

from . import bank_refinement_dev as previous, history_bank_capacity as capacity
from . import history_bank_capacity_report as metrics, wildchat_weight_completion as weights
from .common import atomic_json, digest, read_json, sha_file


@contextmanager
def weighted_states(attention_percent):
    """Install the measured scoring rule for every state built by the frozen replay/timer.

    The installed factory is local to a single-process CPU worker. The weight
    study's existing instance scorer is also removed on exit to break its
    self-reference. The 50:50 control uses its original arithmetic throughout.
    """
    if type(attention_percent) != int or attention_percent not in weights.ALL:
        raise ValueError('Unsupported attention weight')
    if attention_percent == 50:
        yield
        return
    make_state = capacity.make_state
    installed = WeakSet()

    def create(*args, **kwargs):
        state = make_state(*args, **kwargs)
        weights.set_weight(SimpleNamespace(state=state), attention_percent)
        installed.add(state)
        return state

    try:
        with patch.object(capacity, 'make_state', create):
            yield
    finally:
        for state in installed:
            del state._score_layer


def _archive(scope, percentage, previous_config):
    """The sealed capacity archive has an explicit two-component weight binding."""
    if previous_config['weight'] != [percentage/100, (100-percentage)/100]:
        return {}
    return previous._archive_index(scope)


def _measure(output, arm, bank, rows, params, embedding, scope, percent, guard):
    # capacity.evaluate's special-case shadow uses a fixed historical 50:50
    # candidate/state oracle; applying it to a different weight is invalid.
    # All arms, including the newly measured non-50 reference, retain the same
    # native labels and live LRU updates in the ordinary evaluation path.
    development = scope == 'development'
    with weighted_states(percent), ExitStack() as context:
        if percent != 50 and development and arm == capacity.BASELINE:
            context.enter_context(patch.object(capacity, 'BASELINE', None))
        if not metrics.done(output, False):
            capacity.evaluate(arm, bank, rows, params, embedding, scope, guard, {}, output)
        if development:
            result = capacity.formal_timing(arm, bank, rows, params, embedding, guard)
            metrics.save_timing(output, result)


def _run(root, execution, pairs, scope, *, attention_percent, guard, budget):
    from . import capacity_grid_bank
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context
    from .grid40_weight_choice import read_weight
    from .paper1600_sealed_bank import load_banks

    root, execution = Path(root), Path(execution)
    locked = read_weight(root)
    if type(attention_percent) != int or attention_percent != locked['attention_percent']:
        raise ValueError('Requested score differs from the locked five-weight result')
    arms = previous._as_arms(pairs)
    guard()
    orders = capacity.cohorts()
    prior = read_json(capacity.ROOT/'config.json')
    if capacity.configuration(capacity.load_upstream(), orders) != prior:
        raise ValueError('Original inputs, request order or replay source changed')
    archived = _archive(scope, attention_percent, prior)
    folder = root/scope
    folder.mkdir(exist_ok=True, parents=True)
    plan = folder/'plan.json'
    binding = dict(scope=scope, attention_percent=attention_percent, moe_percent=100-attention_percent,
                   weight_choice_sha256=sha_file(root/'weight_choice.json'),
                   weight_formula_sha256=sha_file(weights.__file__), weight=locked['weight'],
                   arms=[arm.name for arm in arms], cohort_sha256=digest(prior['cohorts'][scope]),
                   prior_config_sha256=sha_file(capacity.ROOT/'config.json'),
                   prior_receipt_sha256=sha_file(capacity.ROOT/scope/'complete.json'),
                   implementation_sha256=sha_file(__file__))
    if any(arm.coarse == 1024 for arm in arms):
        binding['extension'] = capacity_grid_bank.extension_bindings(root)
    if plan.is_file():
        if read_json(plan) != binding:
            raise ValueError(f'Cannot resume {scope} with a different weight, bank or cohort')
    else:
        if any(folder.iterdir()):
            raise ValueError(f'Cannot reuse unbound {scope} outputs')
        atomic_json(plan, binding)

    rows = orders[scope]
    excluded_ids = {row['id'] for row in rows}
    excluded_groups = {row['document_group'] for row in rows}
    groups = metrics.groups_for(rows)
    development = scope == 'development'
    ranked = read_json(capacity.previous.SELECTION)['representatives']
    progress = execution/f'{scope}_progress.json'
    summaries, artifacts = [], {}
    with ExitStack() as resources:
        banks = None
        for pos, arm in enumerate(arms):
            guard()
            output = folder/arm.name
            reused = arm.name in archived
            atomic_json(progress, dict(scope=scope, completed_arms=pos, total=len(arms),
                                       arm=arm.name, attention_percent=attention_percent))
            print(scope, pos+1, '/', len(arms), arm.name, f'a={attention_percent}%',
                  'archived' if reused else 'replay', flush=True)
            if output.is_symlink():
                raise ValueError(f'Expected a regular result directory: {output}')
            if reused:
                previous._reference(output, capacity.ROOT/scope/arm.name, archived[arm.name], timing=development)
            else:
                if (output/'reference.json').exists():
                    raise ValueError(f'Mismatched archive reference for {arm.name}')
                output.mkdir(exist_ok=True)
                if not metrics.done(output, development):
                    if banks is None:
                        banks, _, _, _, embedding = resources.enter_context(load_banks(guard=guard, budget=budget))
                        params = context(str(MODEL))
                    arrays, coordinates, _ = banks['candidate']
                    bank = capacity_grid_bank.prefix_bank(root, arrays, coordinates, ranked, arm.coarse, guard=guard)
                    if len(bank[1]) != arm.coarse or any(r['request_id'] in excluded_ids or
                                                         r['document_group'] in excluded_groups for r in bank[1]):
                        raise ValueError(f'Coarse capacity or history isolation differs for {arm.name}')
                    _measure(output, arm, bank, rows, params, embedding, scope, attention_percent, guard)
                    del bank
            budget(2<<20)
            row = previous._summarize(previous.arm_directory(folder, arm), arm, rows, groups, development, reused)
            summaries.append(dict(**row, attention_percent=attention_percent, moe_percent=100-attention_percent))
            artifacts[arm.name] = {p.name:sha_file(p) for p in output.iterdir() if p.is_file()}
    metrics.table(folder/'arms.csv', summaries)
    outputs = {name:sha_file(folder/name) for name in ('arms.csv','plan.json')}
    atomic_json(folder/'complete.json', dict(outputs=outputs, arms=artifacts))
    atomic_json(progress, dict(scope=scope, completed_arms=len(arms), total=len(arms), attention_percent=attention_percent))
    return folder/'complete.json'


def run_development(root, execution, pairs, *, attention_percent, guard, budget):
    return _run(root, execution, pairs, 'development', attention_percent=attention_percent, guard=guard, budget=budget)


def run_validation(root, execution, pairs, order, *, attention_percent, guard, budget):
    if str(order) not in ('17','23'):
        raise ValueError('Expected the two sealed request orders 17 and 23')
    return _run(root, execution, pairs, str(order), attention_percent=attention_percent, guard=guard, budget=budget)
