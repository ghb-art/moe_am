import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

EPSILON = 1e-8
ROOT = Path(__file__).resolve().parent.parent

class BusinessBusy(RuntimeError):
    pass

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read_json(path):
    return json.loads(Path(path).read_text())

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def check_lease(path=None):
    if path is None:
        return
    lease = read_json(path)
    if not lease.get('idle') or time.time() > lease.get('expires_at', 0):
        raise BusinessBusy('Business lease busy, unknown or expired')
    if lease.get('host_available_bytes', 0) < (24 << 30):
        raise BusinessBusy('Host memory reserve reached')

def load_requests(path, limit=None):
    rows = []
    ids = set()
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get('id'), (str, int)) or isinstance(row.get('id'), bool):
                raise ValueError(f'Invalid request id at line {line_number}')
            row['id'] = str(row['id'])
            if row['id'] in ids or not isinstance(row.get('prompt'), str) or not row['prompt'].strip():
                raise ValueError(f'Duplicate id or empty prompt at line {line_number}')
            ids.add(row['id'])
            rows.append(row)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError('No requests')
    return rows

def request_folder(index, request_id):
    return f'{index:04d}_{hashlib.sha256(str(request_id).encode()).hexdigest()[:12]}'
