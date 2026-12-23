"""Strict storage scanner with a single non-following stat per entry.

An entry disappearing during atomic publication is absent, not a special file.
Symlinks, sockets, devices, FIFOs and unknown errors remain fatal. Limits and
GPU/business admission rules are unchanged.
"""
from __future__ import annotations
import os
from pathlib import Path
import stat

def tree_bytes(root):
    root=Path(root)
    try: info=root.lstat()
    except FileNotFoundError: return 0
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise ValueError('Expected real experiment directory: '+str(root))
    total=0; pending=[root]
    while pending:
        directory=pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try: metadata=entry.stat(follow_symlinks=False)
                    except FileNotFoundError: continue
                    if stat.S_ISDIR(metadata.st_mode): pending.append(Path(entry.path))
                    elif stat.S_ISREG(metadata.st_mode): total+=metadata.st_size
                    else: raise ValueError('Non-regular experiment output: '+entry.path)
        except FileNotFoundError:
            # A disappearing directory can be an atomic publication source;
            # no file under it remains reachable at this observation.
            continue
    return total
