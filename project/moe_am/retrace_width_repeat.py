"""One independent DeepSeek rerun after the complete two-model width sweep."""

import fcntl
import json
from pathlib import Path
from time import sleep
from unittest.mock import patch

from paper80_v2.resident import _derive
from . import retrace_width_bench as bench
from .common import read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_width_repeat_report import compare
from .retrace_width_report import report as width_report


UPSTREAM, UPSTREAM_EXECUTION, UPSTREAM_UNIT = bench.ROOT, bench.EXECUTION, bench.UNIT
original_accepted = bench.accepted
ENTRY = 'moe_am.retrace_width_repeat'
UNIT = 'moe-retrace-width80-deepseek-repeat-v1'
ROOT = UPSTREAM.with_name('deepseek_retrace_width80_repeat_v1')
EXECUTION = UPSTREAM_EXECUTION.with_name(ROOT.name)
WIDTHS = dict(deepseek=bench.COMMON)
ARMS = [('deepseek', f'h{h}') for h in WIDTHS['deepseek']]
progress = rebind(bench.prior.progress, ROOT=ROOT)
launch = rebind(bench.prior.launch, ENTRY=ENTRY, UNIT=UNIT)
accepted = rebind(bench.prior.accepted, ROOT=ROOT)


def plan():
    old = read_json(UPSTREAM/'schedule.json')
    if [pair for pair in old['order'] if pair[0]=='deepseek'] != [list(p) for p in ARMS]:
        raise ValueError('Original DeepSeek order changed')
    sources = dict(old['sources'])
    for name in ('retrace_width_repeat.py', 'retrace_width_repeat_report.py'):
        sources[name] = sha_file(bench.SOURCE/name)
    bench.prior.queue.checked_outputs(bench.SOURCE, sources)
    schedule = dict(old, sources=sources, order=[list(p) for p in ARMS], widths=WIDTHS,
                    original_schedule_sha256=sha_file(UPSTREAM/'schedule.json'))
    for family, arm in ARMS:
        ref = read_json(UPSTREAM/family/arm/'config.json')
        cfg = bench.configuration(family, arm, schedule)
        # Only the new queue manifest and its source inventory may differ.
        if cfg != dict(ref, width_binding=cfg['width_binding'], queue_sources=sources):
            raise ValueError(f'Repeat would change the first run settings for {arm}')
    return schedule


def ready():
    receipt = UPSTREAM/'complete.json'
    if not receipt.is_file() or read_json(UPSTREAM/'status.json')['phase'] != 'complete':
        return False
    unit = bench.prior.service_state(UPSTREAM_UNIT)
    if unit['ActiveState'] != 'inactive' or unit.get('MainPID','0') != '0' or unit.get('Result','success') != 'success':
        return False
    with (UPSTREAM_EXECUTION/'controller.lock').open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if (UPSTREAM_EXECUTION/'gpu_inflight_or_unknown.json').exists():
            return False
        done = read_json(receipt)
        n = sum(map(len, read_json(UPSTREAM/'schedule.json')['widths'].values()))
        if not done['passed'] or n != 19 or done['requests'] != 80*n:
            raise ValueError('Incomplete original sweep')
        bench.prior.queue.checked_outputs(UPSTREAM, done['files'])
        if original_accepted('qwen','h40') is None:
            raise ValueError('Missing final Qwen measurement or release')
        return True


def wait_for_sweep():
    # Only the repeat controller lock is held here. Do not enter the GPU guard yet.
    bench.hp.freeze(ROOT/'schedule.json', plan())
    progress('waiting_for_upstream', upstream=str(UPSTREAM), planned_requests=80*len(ARMS))
    while not ready():
        sleep(30)


def status():
    state = read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {}
    done = [a for f,a in ARMS if (ROOT/'owners'/f'prefill-{f}-{a}.json').is_file()]
    info = dict(unit=bench.prior.service_state(UNIT), root=str(ROOT), current=state,
                accepted=done, accepted_requests=80*len(done), planned_requests=80*len(ARMS))
    if state.get('phase') == 'waiting_for_upstream':
        info['upstream'] = read_json(UPSTREAM/'status.json')
    if state.get('phase') == 'measuring' and state.get('attempt'):
        info['current_attempt_requests'] = len(list(Path(state['attempt']).glob('requests/*.json')))
    print(json.dumps(info, indent=2, ensure_ascii=False))


def report(root, results, widths):
    repeat = {h: rows for (_,h),rows in results.items()}
    original = {h: original_accepted('deepseek', f'h{h}')[0] for h in repeat}
    compare(root, original, repeat)
    return width_report(root, results, widths)


def installed():
    return patch.multiple(bench, ENTRY=ENTRY, UNIT=UNIT, ROOT=ROOT, EXECUTION=EXECUTION,
                          ARMS=ARMS, WIDTHS=WIDTHS, progress=progress, launch=launch,
                          accepted=accepted, plan=plan, status=status, report=report)


def controller():
    # Keep the same guarded stages, restart behavior and final seal as the first sweep.
    return _derive(bench.run, (
        ("        progress('checking_inputs')", "        wait_for_sweep()\n        progress('checking_inputs')"),
        ("'report.md','REPRODUCE.txt'", "'report.md','REPRODUCE.txt','comparison.md','comparison.csv'"),
    ), wait_for_sweep=wait_for_sweep)


if __name__ == '__main__':
    with installed(), patch.object(bench, 'run', controller()):
        bench.main()
