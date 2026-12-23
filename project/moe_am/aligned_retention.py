"""Commit verified WildChat statistics before retiring accepted request files.

A directory flock serializes publication and cleanup with readers. The existing
owner and measurement remain the authorities for the successful attempt.
"""

from contextlib import contextmanager
import fcntl
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import stat
from statistics import fmean
import uuid

from .common import digest


ARCHIVE = 'compact.json.gz'
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
TIMINGS = ('prefill_ms', 'request_ms', 'decode_ms', 'decode_steps', 'stop_reason',
           'model_input_sha256', 'source_input_sha256')
OPTIONAL = ('setup_ms', 'service_ttft_ms', 'tpot_ms', 'service_ms', 'native_sha256', 'category')
COUNTERS = ('dali', 'promoe', 'mixtral_counters', 'fate_counters')


@contextmanager
def _directory(path):
    """Pin every path component, refusing links even in intermediate directories."""
    path = Path(path).absolute()
    if '..' in path.parts:
        raise ValueError('Parent traversal in retention directory')
    fd = os.open('/', DIR_FLAGS)
    try:
        for component in path.parts[1:]:
            child = os.open(component, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def read_lock(folder):
    """Hold across archive lookup and any fallback reads of uncompressed reports."""
    with _directory(folder) as fd:
        fcntl.flock(fd, fcntl.LOCK_SH)
        yield fd


def _read(fd, name, expected=None):
    handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(handle, 'rb') as stream:
        meta = os.fstat(handle)
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
            raise ValueError(f'Unsafe evidence file {name}')
        raw = stream.read()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError(f'Changed evidence file {name}')
    return raw, meta


def _identity(folder, proof):
    attempt = proof['attempt']
    role, family, method = folder.parts[-3:]
    if (role not in ('smoke', 'formal') or not isinstance(attempt, str)
            or not re.fullmatch('[A-Za-z0-9_-]+', attempt)
            or proof['stage'] != f'af-{role}-{family}-{method}'
            or proof.get('passed') is not True or type(proof['requests']) is not int
            or proof['requests'] != (2 if role == 'smoke' else 1600)):
        raise ValueError('Expected a successful aligned smoke or formal attempt')
    return folder/'attempts'/attempt


def _evidence(folder, fd, attempt_fd, proof):
    raw, _ = _read(fd, 'measurement.json')
    proof_hash = sha256(raw).hexdigest()
    if digest(json.loads(raw)) != digest(proof):
        raise ValueError('Measurement does not match the submitted proof')
    with _directory(folder.parents[2]/'owners') as owners:
        owner_raw, _ = _read(owners, proof['stage']+'.json')
    owner = json.loads(owner_raw)
    if (owner['sha256'] != proof_hash or owner['gpu'] is not True
            or owner['proof'] != str(folder/'measurement.json')):
        raise ValueError('Missing matching GPU owner')
    with _directory(owner['attempt']) as guard:
        terminal = json.loads(_read(guard, 'terminal.json', owner['terminal_sha256'])[0])
        release = json.loads(_read(guard, 'release.json', owner['release_sha256'])[0])
        complete, _ = _read(guard, 'complete.json')
        done = json.loads(complete)
        if (done['passed'] is not True or done.get('business_revoked')
                or terminal['ExitCode'] != 0 or terminal['Running'] or terminal['Pid'] or terminal['OOMKilled']
                or release['released'] is not True or release['gpu_release']['verified'] is not True):
            raise ValueError('Guard did not confirm clean exit and GPU release')
    prefix = 'attempts/' + proof['attempt'] + '/'
    files = proof['files']
    names = {prefix + f'{i:04d}.json' for i in range(proof['requests'])}
    if set(files) != names | {'config.json', prefix+'settings.json', prefix+'memory.json'}:
        raise ValueError('Unexpected request manifest')
    if not all(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for h in files.values()):
        raise ValueError('Invalid manifest digest')
    cfg = json.loads(_read(fd, 'config.json', files['config.json'])[0])
    if (digest(cfg) != proof['binding'] or cfg['requests'] != proof['requests'] or cfg.get('prepare')
            or cfg['smoke'] is not (folder.parts[-3] == 'smoke')
            or cfg['family'] != folder.parent.name or cfg['method'] != folder.name
            or not 0 <= proof['peak_sample_bytes'] <= cfg['budget_bytes']):
        raise ValueError('Configuration or memory budget mismatch')
    for name in ('settings.json', 'memory.json'):
        _read(attempt_fd, name, files[prefix+name])
    return dict(measurement_sha256=proof_hash, owner_sha256=sha256(owner_raw).hexdigest(),
                complete_sha256=sha256(complete).hexdigest(), stage=proof['stage'], attempt=proof['attempt'],
                token_stream_sha256=cfg.get('token_stream_sha256'))


def _counters(fields):
    """Discard free text and traces even if an adapter adds them to its counters."""
    return {key: _counters(value) if isinstance(value, dict) else value
            for key, value in fields.items() if type(value) in (int, float, dict)}


def _project(row, i, proof):
    if (row['index'] != i or row['attempt'] != proof['attempt'] or row['binding'] != proof['binding']
            or len(row['generated_ids']) != row['decode_steps'] + 1):
        raise ValueError('Request does not belong to this accepted attempt')
    metrics = {name: row[name] for name in TIMINGS}
    metrics.update({name: row[name] for name in OPTIONAL if name in row})
    metrics.update({name: _counters(row[name]) for name in COUNTERS if name in row})
    if 'dali_layers' in row:
        metrics['dali_layers'] = [_counters(layer) for layer in row['dali_layers']]
    return dict(metrics, generated_sha256=digest(row['generated_ids']))


def _validate(data, proof, evidence):
    if data['schema'] != 1 or data['evidence'] != evidence:
        raise ValueError('Archive belongs to another acceptance record')
    rows = data['metrics']
    if len(rows) != proof['requests']:
        raise ValueError('Incomplete archived statistics')
    tokens = digest([r['model_input_sha256'] for r in rows])
    if evidence['token_stream_sha256'] is not None and tokens != evidence['token_stream_sha256']:
        raise ValueError('Input stream changed')
    decode = [r['decode_ms']/r['decode_steps'] for r in rows if r['decode_steps']]
    mean = fmean(decode) if decode else None
    expected = dict(requests=len(rows), decode_requests=len(decode),
                    prefill_ms=fmean(r['prefill_ms'] for r in rows),
                    request_ms=fmean(r['request_ms'] for r in rows),
                    decode_ms_per_token=mean, decode_tokens_per_second=1000/mean if mean else None,
                    peak_sample_bytes=proof['peak_sample_bytes'], binding=proof['binding'])
    if digest(data['summary']) != digest(expected):
        raise ValueError('Summary differs from the archived statistics')
    return expected


def _archive(fd):
    try:
        raw, _ = _read(fd, ARCHIVE)
    except FileNotFoundError:
        return None
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode='rb') as archive:
        payload = archive.read((32 << 20) + 1)
    if len(payload) > 32 << 20:
        raise ValueError('Oversized statistics archive')
    entry = json.loads(payload)
    if entry['sha256'] != digest(entry['data']):
        raise ValueError('Statistics archive checksum mismatch')
    return entry['data']


def _publish(fd, data):
    tmp = '.compact-' + uuid.uuid4().hex
    handle = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    try:
        with os.fdopen(handle, 'wb') as stream:
            payload = json.dumps(dict(sha256=digest(data), data=data), allow_nan=False,
                                 ensure_ascii=False, separators=(',', ':')).encode()
            stream.write(gzip.compress(payload, mtime=0))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, ARCHIVE, src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        try:
            os.unlink(tmp, dir_fd=fd)
        except FileNotFoundError:
            pass


def load_compact(folder, proof):
    """Read only a validated summary. An invalid archive never falls back to raw files."""
    folder = Path(folder).absolute()
    with read_lock(folder) as fd:
        data = _archive(fd)
        if data is None:
            return None
        with _directory(_identity(folder, proof)) as attempt_fd:
            return _validate(data, proof, _evidence(folder, fd, attempt_fd, proof))


def compact(folder, proof, summary):
    """Archive an accepted report, or resume cleanup after an interrupted commit."""
    folder = Path(folder).absolute()
    attempt = _identity(folder, proof)
    with _directory(folder) as fd, _directory(attempt) as attempt_fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        evidence = _evidence(folder, fd, attempt_fd, proof)
        data = _archive(fd)
        if data is not None:
            if digest(summary) != digest(_validate(data, proof, evidence)):
                raise ValueError('Cannot replace an accepted summary')
        metrics, pending = [], []
        for i in range(proof['requests']):
            name = f'{i:04d}.json'
            key = f"attempts/{proof['attempt']}/{name}"
            try:
                raw, meta = _read(attempt_fd, name, proof['files'][key])
            except FileNotFoundError:
                if data is None:
                    raise
                continue
            projected = _project(json.loads(raw), i, proof)
            if data is not None and projected != data['metrics'][i]:
                raise ValueError('Residual request differs from archived metrics')
            metrics.append(projected)
            pending.append((name, meta))
        if data is None:
            data = dict(schema=1, evidence=evidence, metrics=metrics, summary=summary)
            _validate(data, proof, evidence)
            _publish(fd, data)
        # Even after a crash between rename and fsync, require a durable, readable
        # archive and recheck retained evidence before deleting any original.
        os.fsync(fd)
        saved = _archive(fd)
        if saved is None or digest(saved) != digest(data):
            raise ValueError('Archive did not survive publication')
        accepted = _validate(saved, proof, _evidence(folder, fd, attempt_fd, proof))
        with _directory(attempt) as current:
            if not os.path.samestat(os.fstat(current), os.fstat(attempt_fd)):
                raise ValueError('Attempt directory changed during cleanup')
        for name, meta in pending:
            current = os.stat(name, dir_fd=attempt_fd, follow_symlinks=False)
            if not os.path.samestat(current, meta) or current.st_ctime_ns != meta.st_ctime_ns:
                raise ValueError(f'Request changed during cleanup: {name}')
            os.unlink(name, dir_fd=attempt_fd)
        os.fsync(attempt_fd)
        return accepted
