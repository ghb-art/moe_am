"""Do not import Torch or start work before host verifies kernel limits."""
import argparse
import os
from pathlib import Path
import sys
import time
from .common import check_lease, read_json, BusinessBusy

def main():
    p = argparse.ArgumentParser();p.add_argument('--approval', required=True)
    p.add_argument('--token', required=True);p.add_argument('--lease', required=True)
    args, command = p.parse_known_args()
    if command and command[0] == '--': command = command[1:]
    path = Path(args.approval);deadline = time.monotonic() + 30
    while not path.exists():
        if time.monotonic() > deadline:raise RuntimeError('Host kernel limit approval timeout')
        time.sleep(.1)
    if read_json(path).get('token') != args.token:raise RuntimeError('Host approval token differs')
    try:check_lease(args.lease)
    except BusinessBusy:raise SystemExit(75)
    os.nice(15)
    os.execvp(command[0], command)

if __name__ == '__main__':main()
