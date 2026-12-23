"""Run the frozen Prefill workers with the B/D pairing used by the screen."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess

from paper80_v2.resident import _derive
from . import retrace_prefill_safe_bench as bench
from .common import sha_file
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.retrace_prefill_safe_pair'
UNIT = 'moe-retrace-prefill-safe-20261216-v2'
launch = rebind(bench.launch, ENTRY=ENTRY, UNIT=UNIT)

# Only the report knows about this change. Keep the original stage, entry
# point, schedule, worker hashes and CPU build receipt for both GPU arms.
timings = _derive(bench.timings, ((
    "(('A', 'B'), ('A', 'C'), ('B', 'C'))", "(('B', 'D'),)"
),))


def prepare():
    source = Path(__file__)
    bench.prior.freeze(bench.ROOT / 'pairing.json', {
        'source': source.name, 'sha256': sha_file(source),
        'pair': 'D-B', 'worker': bench.ENTRY,
    })
    snapshot = bench.EXECUTION / 'source' / source.name
    if not snapshot.exists():
        bench.copyfile(source, snapshot)
    if sha_file(snapshot) != sha_file(source):
        raise ValueError('Prefill report source changed')
    return rebind(bench.prepare, launch=launch)()


run = _derive(bench.run, ((
    "files = ['schedule.json', 'native.json'", "files = ['pairing.json', 'schedule.json', 'native.json'"
),), prepare=prepare, timings=timings)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run'))
    if parser.parse_args().action == 'launch':
        subprocess.run(launch(), check=True)
    else:
        try:
            run()
        except Exception as error:
            bench.progress('interrupted', error=repr(error))
            raise
