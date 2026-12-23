"""Resume the Prefill screen with labels accepted by the GPU guard."""

from argparse import ArgumentParser
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import retrace_prefill_ablation as prefill, retrace_unified_recovery as previous
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.retrace_prefill_launch_repair'
UNIT = 'moe-retrace-prefill-ablation-20261215-v3'
ATTEMPT_LABEL_EDIT = ("label_tag='ecf-'+label.replace('_','-')",
                      "label_tag='ecf-'+label.lower().replace('_','-')")
run_stage = _derive(prefill.run_stage, ((
    '    stage = _derive(queue.stage_attempt, (\n',
    f'    stage = _derive(queue.stage_attempt, (\n        {ATTEMPT_LABEL_EDIT!r},\n',
),))


def launch():
    command = previous.launch_command('prefill')
    return [*(f'--unit={UNIT}' if arg == f'--unit={previous.PREFILL_UNIT}' else arg
              for arg in command[:-2]), ENTRY, 'run']


def run():
    with patch.object(prefill, 'run_stage', run_stage):
        rebind(previous.run_prefill, launch_command=lambda _: launch())()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run'))
    if parser.parse_args().action == 'launch':
        subprocess.run(launch(), check=True)
    else:
        try:
            run()
        except Exception as error:
            prefill.progress('interrupted', error=repr(error))
            raise
