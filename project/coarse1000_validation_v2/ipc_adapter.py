"""V2 peer-file verifier layered on the existing private socket helpers."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import struct

from moe_am.coarse1000_layer1_docker_adapter import FileIPC


def _need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def _sha(path, guard):
    value = hashlib.sha256()
    with path.open('rb') as source:
        while True:
            guard(); block = source.read(1 << 20)
            if not block:
                break
            value.update(block)
    return value.hexdigest()


def _file(root, relative, expected, guard):
    _need(isinstance(relative, str) and isinstance(expected, str) and
          re.fullmatch('[0-9a-f]{64}', expected) is not None, 'Malformed artifact binding')
    path = root / relative
    _need(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(root),
          'Artifact missing or outside experiment')
    _need(_sha(path, guard) == expected, 'Artifact digest differs')
    return path


def source_token_hash(row, guard):
    """Read only the original I64 safetensors token field, preserving its bytes."""
    path = Path(row['trace_path'])
    _need(not path.is_symlink() and path.is_file() and _sha(path, guard) == row['trace_sha256'],
          'Validation source differs')
    with path.open('rb') as source:
        raw = source.read(8)
        _need(len(raw) == 8, 'Incomplete tensor header')
        size = struct.unpack('<Q', raw)[0]
        _need(0 < size <= 8 << 20, 'Tensor header is oversized')
        header = json.loads(source.read(size))
        field = header.get('input_token_ids') if isinstance(header, dict) else None
        n = row['n_decode']
        _need(isinstance(field, dict) and field.get('dtype') == 'I64' and
              field.get('shape') == [n], 'Token dtype or shape differs')
        offsets = field.get('data_offsets')
        _need(isinstance(offsets, list) and len(offsets) == 2 and
              all(type(x) is int and x >= 0 for x in offsets) and
              offsets[1] - offsets[0] == 8 * n and
              8 + size + offsets[1] <= path.stat().st_size, 'Token offsets differ')
        source.seek(8 + size + offsets[0]); data = source.read(8 * n)
        _need(len(data) == 8 * n and all(v[0] >= 0 for v in struct.iter_unpack('<q', data)),
              'Invalid or incomplete token data')
        return hashlib.sha256(data).hexdigest()


class ValidationIPC(FileIPC):
    """Reuse private nonce/socket/PID checks; verify V2 outputs independently."""
    def __init__(self, *, directory, root, phase, rows, manifest_sha256, guard_callback, mode):
        super().__init__(directory=directory, root=root, rows=rows,
                         manifest_sha256=manifest_sha256, guard_callback=guard_callback)
        self.phase = Path(phase)
        self.mode = mode
        expected = 2 if mode == 'smoke' else 80 if mode == 'full' else 0
        _need(len(rows) == expected and self.phase.resolve().is_relative_to(self.root),
              'Invalid V2 phase or request count')

    def _read_proof(self, name):
        self.guard()
        path = self.phase / name
        _need(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(self.root),
              'Peer proof unavailable')
        with path.open('rb') as stream:
            raw = stream.read((2 << 20) + 1)
        _need(len(raw) <= 2 << 20, 'Peer proof oversized')
        proof = json.loads(raw)
        _need(isinstance(proof, dict), 'Peer proof malformed')
        return proof

    def verify_outputs(self, cpu, gpu, identity, ids):
        _need(self.identity == identity and [row['id'] for row in self.rows] == ids and
              gpu.get('validation_manifest_sha256') == self.manifest_sha256 and
              gpu.get('nonce_sha256') == self.nonce_sha256, 'Producer identity differs')
        completed, outputs = gpu.get('completed'), cpu.get('outputs')
        _need(isinstance(completed, list) and len(completed) == len(ids) and isinstance(outputs, dict),
              'Peer artifacts incomplete')
        prefix = self.phase.relative_to(self.root).as_posix() + '/'
        names = [prefix + 'requests/' + hashlib.sha256(row['id'].encode()).hexdigest()[:24] + '.json.gz'
                 for row in self.rows]
        fixed = ({prefix + name for name in ('by_request_layer.csv.gz', 'by_request.csv.gz',
                                               'summary.csv', 'paired.csv')}
                 if self.mode == 'full' else {prefix+'scalar_oracle.json'})
        _need(len(set(names)) == len(names) and set(outputs) == set(names) | fixed,
              'CPU output inventory differs')
        for name in sorted(fixed):
            _file(self.root, name, outputs[name], self.guard)
        if self.mode == 'smoke':
            oracle=json.loads((self.root/(prefix+'scalar_oracle.json')).read_text())
            arms=('baseline_coarse_only','candidate_coarse_only','baseline_fifo64','candidate_fifo64')
            expected={(arm,row['id'],step,target) for arm in arms for row in self.rows
                      for step in (0,1) if step<row['n_decode'] for target in (1,12,26)}
            events=oracle.get('events') if isinstance(oracle,dict) else None
            _need(isinstance(events,list) and all(isinstance(e,dict) for e in events),
                  'Smoke predictor oracle events missing')
            actual={(e.get('arm'),e.get('request_id'),e.get('decode_step'),e.get('target_layer')) for e in events}
            _need(oracle.get('schema')=='coarse1000-validation-scalar-oracle-v1' and
                  oracle.get('passed') is True and oracle.get('scope_complete') is True and
                  oracle.get('failed_events')==0 and oracle.get('checked_events')==len(expected) and
                  oracle.get('expected_events')==len(expected) and len(events)==len(actual) and actual==expected and
                  all(e.get('passed') is True and isinstance(e.get('checks'),dict) and
                      all(e['checks'].get(k) is True for k in ('candidate','source','fallback','state_bits','top6_set'))
                      for e in events), 'Smoke predictor oracle differs')
        for index, (row, record, name) in enumerate(zip(self.rows, completed, names, strict=True)):
            self.guard()
            _need(isinstance(record, dict) and record.get('request_id') == row['id'] and
                  record.get('source_trace_sha256') == row['trace_sha256'] and
                  record.get('n_decode') == row['n_decode'] and
                  record.get('cpu_request_receipt_sha256') == outputs[name] and
                  record.get('input_token_sha256') == source_token_hash(row, self.guard) and
                  isinstance(record.get('transient_a0_sha256'), str) and
                  re.fullmatch('[0-9a-f]{64}', record['transient_a0_sha256']) is not None,
                  'Producer request coordinates differ')
            path = _file(self.root, name, outputs[name], self.guard)
            with gzip.open(path, 'rb') as source:
                raw = source.read((2 << 20) + 1)
            _need(len(raw) <= 2 << 20, 'Request summary oversized')
            proof = json.loads(raw); summary = proof.get('summary', {})
            _need(proof.get('schema') == 'coarse1000-validation-request-v1' and
                  proof.get('identity') == identity and proof.get('stream_index') == index and
                  summary.get('request_id') == row['id'] and summary.get('category') == row['category'] and
                  summary.get('source_trace_sha256') == row['trace_sha256'] and
                  summary.get('transient_a0_sha256') == record['transient_a0_sha256'],
                  'Producer and CPU sealed request differ')
        return True
