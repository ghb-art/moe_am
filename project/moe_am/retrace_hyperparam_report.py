"""Read compact timing receipts with the shared paired-statistics interface."""

from argparse import ArgumentParser
import subprocess
from unittest.mock import patch

from . import paper1600_report as paired
from . import retrace_hyperparams as study
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.retrace_hyperparam_report'
UNIT = 'moe-retrace-hyperparams-20261212-v3'
launch = rebind(study.launch, ENTRY=ENTRY, UNIT=UNIT)
paired_system = paired.paired_system


def compare(left, right, key, **options):
    left = [dict(row, request_id=row['id']) for row in left]
    right = [dict(row, request_id=row['id']) for row in right]
    return paired_system(left, right, key, **options)


def report():
    from .retrace_hyperparam_system import report_results

    with patch.object(paired, 'paired_system', compare):
        return report_results()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'report'))
    action = parser.parse_args().action
    if action == 'launch':
        subprocess.run(launch(), check=True)
    elif action == 'run':
        with patch.multiple(study, report=report, launch=launch):
            study.run()
    else:
        report()


if __name__ == '__main__':
    main()
