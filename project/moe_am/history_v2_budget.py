"""Global result and disk-reserve budget for the separate v2 history run."""
from pathlib import Path
import shutil

from .history_common import RESULTS_ROOT

DEFAULT_LIMIT = 16 << 30
DISK_RESERVE = 20 << 30


def v2_budget(additional=0, *, limit_bytes=DEFAULT_LIMIT, root=RESULTS_ROOT):
    if type(additional) is not int or additional < 0:
        raise ValueError('Additional budget must be nonnegative integer bytes')
    if type(limit_bytes) is not int or limit_bytes < DEFAULT_LIMIT:
        raise ValueError('Results limit must be at least the original 16 GiB')
    root=Path(root)
    used=0
    for path in root.rglob('*'):
        try:
            if path.is_file():used+=path.stat().st_size
        except FileNotFoundError:
            continue
    if used+additional > limit_bytes:
        raise RuntimeError(f'Global results budget reached ({limit_bytes} bytes)')
    if shutil.disk_usage(root).free < DISK_RESERVE+additional:
        raise RuntimeError('Disk reserve of 20 GiB reached')
    return used
