"""Continue Qwen WildChat baselines after the adapted method has exited."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
import sys
from time import sleep

from . import qwen36_wildchat_24g as comparison, qwen36_wildchat_author as author
from .cache_followup_queue import service_state
from .common import atomic_json, now, read_json, sha_file
from .paper1600_run_control import require_controller_limits


ENTRY = 'moe_am.qwen36_wildchat_campaign'
UNIT = 'moe-qwen36-wildchat-baselines'
ORDER = ('finemoe', 'dali', 'fate', 'infinity', 'mixtral')


def publish(state, **fields):
    atomic_json(comparison.ROOT/'campaign_status.json', dict(state=state, updated=now(), **fields))


def accepted(method):
    path = comparison.ROOT/method/'timing.json'
    if not path.exists() or read_json(path).get('requests') != 80:
        return False
    owners = comparison.ROOT/'owners'
    file_hash = sha_file(path)
    return any(read_json(owner).get('sha256') == file_hash for owner in owners.glob(f'qw36-{method}-timing-*.json'))


def current_worker():
    return service_state('moe-qwen36-wildchat-ours')['ActiveState'] in ('active', 'activating', 'deactivating')


def safe_release(method):
    attempts = comparison.EXECUTION/'guard/attempts'
    paths = sorted(attempts.glob(f'ecf-qw36-{method}-timing-*'),
                   key=lambda path: path.name.rsplit('_', 2)[1:])
    if not paths:
        return True
    release, terminal = (paths[-1]/name for name in ('release.json', 'terminal.json'))
    if not release.is_file() or not terminal.is_file():
        return False
    state, freed = read_json(terminal), read_json(release)
    return (freed.get('released') is True and freed.get('gpu_release', {}).get('verified') is True
            and not state.get('Running') and state.get('Pid') == 0)


def disk_held():
    return shutil.disk_usage('/opt/moe/data').free < (20 << 30) + (8 << 20)


def wait_for_disk(method):
    if disk_held():
        publish('waiting_for_disk_reserve', method=method, completed=[x for x in comparison.METHODS if accepted(x)])
        while disk_held():
            sleep(20)


def run():
    require_controller_limits()
    publish('waiting_for_ours', scheduled=list(ORDER))
    while current_worker():
        sleep(10)
    if not accepted('ours') and not safe_release('ours'):
        publish('release_unconfirmed', method='ours')
        raise RuntimeError('The current Qwen worker did not verify GPU release')
    failures = {}
    for method in ORDER:
        if accepted(method):
            continue
        while True:
            wait_for_disk(method)
            publish('starting', method=method, completed=[x for x in comparison.METHODS if accepted(x)], errors=failures)
            argv = [sys.executable, '-B', '-m', author.ENTRY, 'run', '--method', method]
            result = subprocess.run(argv, check=False)
            if not result.returncode:
                break
            if not safe_release(method):
                publish('release_unconfirmed', method=method, errors=failures)
                raise RuntimeError(f'{method}: author worker release has not been verified')
            status = read_json(comparison.ROOT/'status.json')
            disk_error = status.get('method') == method and '20 GiB free disk reserve' in status.get('error', '')
            if not disk_held() and not disk_error:
                failures[method] = dict(returncode=result.returncode, at=now())
                break
        comparison.report()
    from .qwen36_wildchat_report import report
    report()
    complete = [method for method in comparison.METHODS if accepted(method)]
    publish('complete' if len(complete) == len(comparison.METHODS) else 'needs_followup',
            completed=complete, errors=failures)


def launch():
    argv = author.launch('finemoe', False)
    end = argv.index('run')
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == author.ENTRY else arg
            for arg in argv[:end+1]]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'launch'))
    if parser.parse_args().action == 'launch':
        subprocess.run(launch(), check=True)
    else:
        run()
