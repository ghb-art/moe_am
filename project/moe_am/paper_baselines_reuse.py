"""Read-only reuse of the nine accepted validation cells from the prior run."""
from pathlib import Path

from .common import digest, read_json, sha_file
from .cache_followup_queue import checked_outputs
from .speculating_experts import usable


OLD_ROOT = Path('/opt/moe/data/results/deepseek_paper_baselines1600_v3')
OLD_EXECUTION = Path('/opt/moe/data/execution/deepseek_paper_baselines1600_v3')
REUSABLE = (
    ('none', 'demand'), ('none', 'local'), ('none', 'fate'), ('none', 'dali'),
    ('none', 'finemoe'), ('none', 'moe_infinity'), ('none', 'speculating'),
    ('arc', 'demand'), ('arc', 'local'),
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _identity(path, expected, parent):
    path, parent = Path(path), Path(parent)
    _require(path.is_file() and not path.is_symlink()
             and path.resolve().is_relative_to(parent.resolve())
             and sha_file(path) == expected, 'Changed or invalid reusable validation file')
    return read_json(path)


def _validated(mode, method, entry):
    folder = OLD_ROOT/'runs/smoke'/mode/method
    complete = folder/'complete.json'
    owner_path = OLD_ROOT/'owners'/f'smoke_{mode}_{method}.json'
    configuration = OLD_ROOT/'config.json'
    expected_paths = dict(complete=str(complete), owner=str(owner_path), config=str(configuration))
    _require(all(entry.get(key+'_path') == path for key, path in expected_paths.items()),
             'Reusable validation points outside its original accepted cell')
    receipt = _identity(complete, entry['complete_sha256'], OLD_ROOT)
    owner = _identity(owner_path, entry['owner_sha256'], OLD_ROOT)
    prior = _identity(configuration, entry['config_sha256'], OLD_ROOT)
    _require(receipt.get('passed') is True and receipt.get('stage') == 'smoke'
             and receipt.get('policy') == mode and receipt.get('arm') == method
             and receipt.get('round') == 0 and receipt.get('completed') == 2
             and receipt.get('binding') == digest(prior), 'Wrong reusable validation identity')
    _require(owner.get('proof') == str(complete) and owner.get('gpu') is True
             and owner.get('sha256') == entry['complete_sha256'], 'Unaccepted reusable validation')
    attempt = Path(owner['attempt'])
    _require(attempt.resolve().is_relative_to((OLD_EXECUTION/'guard/attempts').resolve())
             and not attempt.is_symlink(), 'Reusable validation has a foreign resource owner')
    for name in ('terminal', 'release'):
        _identity(attempt/(name+'.json'), owner[name+'_sha256'], OLD_EXECUTION)
    _require(usable(attempt, True), 'Reusable validation resource release was not accepted')
    checked_outputs(folder, receipt['files'])
    stream = Path(receipt['stream_path'])
    _require(stream.resolve().is_relative_to((OLD_ROOT/'system').resolve())
             and not stream.is_symlink(), 'Reusable validation has a foreign result stream')
    checked_outputs(stream, dict(receipt['ledger'], **{'stream.json': receipt['stream_sha256']}))
    for block in receipt['ledger']:
        location = stream/Path(block).parent
        checked_outputs(location, read_json(stream/block)['files'])
    return folder, prior


def manifest():
    """Freeze original result, owner and configuration identities without copying data."""
    result = {}
    for mode, method in REUSABLE:
        paths = dict(complete=OLD_ROOT/'runs/smoke'/mode/method/'complete.json',
                     owner=OLD_ROOT/'owners'/f'smoke_{mode}_{method}.json',
                     config=OLD_ROOT/'config.json')
        entry = {}
        for kind, path in paths.items():
            entry[kind+'_path'] = str(path)
            entry[kind+'_sha256'] = sha_file(path)
        _validated(mode, method, entry)
        result[mode+'_'+method] = entry
    return result


def resolve(root, configuration, mode, method):
    """Return the original accepted cell and binding, or the new run's cell."""
    key = mode+'_'+method
    entry = configuration.get('reused_smokes', {}).get(key)
    if entry is None:
        return Path(root)/'runs/smoke'/mode/method, digest(configuration)
    _require((mode, method) in REUSABLE, 'This prior validation was not selected for reuse')
    folder, prior = _validated(mode, method, entry)
    excluded = {'sources', 'reused_smokes'}
    before = {key: value for key, value in prior.items() if key not in excluded}
    after = {key: value for key, value in configuration.items() if key not in excluded}
    _require(before == after, 'Reusable validation has different scientific settings or inputs')
    return folder, digest(prior)
