"""Recover only the idle-copy diagnostic using the arbiter's bound cache."""

import argparse
from pathlib import Path
from unittest.mock import patch

from paper80_v2.resident import _derive
from . import idle_twoahead_diagnose as probe
from . import idle_twoahead_worker as frozen
from .common import read_json, sha_file


def register_copy():
    # SlotRequestRuntime.begin constructs the arbiter on the model thread with
    # the current cache. The arbiter uses this same handle for the submitted
    # reservation until the worker is drained. The model-side request.cache
    # property checks ownership and must never be evaluated on the copy thread.
    return _derive(probe.DemandObserver._register, ((
        'with req.cache._metadata_lock:\n            reservation = req.cache._starting.get(key)',
        'cache = req.arbiter.cache\n        with cache._metadata_lock:\n            reservation = cache._starting.get(key)',
    ),))


def worker(path):
    job = read_json(path)
    if (job.get('stage'), job.get('arm'), job.get('policy'), job.get('round')) != ('diagnose', 'D', 'lru', 0):
        raise ValueError('This worker is restricted to the D readiness diagnostic')
    if job.get('probe_sha256') != sha_file(__file__):
        raise ValueError('Diagnostic adapter source does not match the guarded job')
    with patch.object(probe.DemandObserver, '_register', register_copy()):
        frozen.worker(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker',))
    parser.add_argument('--job', type=Path, required=True)
    worker(parser.parse_args().job)
