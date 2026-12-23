"""Continue the fixed-width sweep, permitting an empty *initial* history prefix."""

from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

from paper80_v2.resident import _derive
from . import retrace_width_bench as bench
from .common import read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_width_recovery'
SOURCE = Path(__file__).resolve()
launch = rebind(bench.launch, ENTRY=ENTRY)


class Requests(bench.Requests):
    # An unstarted bank has no payloads to verify. A resumed bank must still
    # verify every completed payload before accepting another request.
    __init__ = _derive(bench.Requests.__init__, ((
        "        prior.queue.checked_outputs(self.folder, {r['payload']:r['payload_sha256'] for r in done})",
        "        if done:\n"
        "            prior.queue.checked_outputs(self.folder, {r['payload']:r['payload_sha256'] for r in done})",
    ),))


def snapshot():
    path = bench.EXECUTION/'source'/SOURCE.name
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        copyfile(SOURCE,path)
    if sha_file(path) != sha_file(SOURCE):
        raise ValueError('Changed history bootstrap implementation')
    bench.hp.freeze(bench.ROOT/'recovery/empty_prefix.json', dict(
        source=str(path), sha256=sha_file(path), initial_count=0,
        verify_nonempty_prefix=True, original_source=sha_file(bench.SOURCE/'retrace_width_bench.py')))


def main():
    import sys

    if sys.argv[1:2] == ['run']:
        bench.prior.queue.require_controller_limits()
        bench.budget(160<<20)
        snapshot()
    elif sys.argv[1:2] in (['worker'], ['engine']):
        proof = read_json(bench.ROOT/'recovery/empty_prefix.json')
        if sha_file(SOURCE) != proof['sha256']:
            raise ValueError('Changed history bootstrap implementation')
    with patch.multiple(bench, Requests=Requests, ENTRY=ENTRY, launch=launch):
        bench.main()


if __name__ == '__main__':
    main()
