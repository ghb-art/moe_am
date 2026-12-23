"""Sealed bank-directory adapter for the explicitly authorized 2500-row bank.

``prepare`` publishes only a small manifest in the new result directory; it
does not read or allocate any source tensor. ``load_bank`` verifies the index,
the completed independent audit, its release receipt, and the user's explicit
600 MB coarse-data allowance before calling the existing 2500-row loader.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from . import coarse_2500_bank as native
from .common import check_lease, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_coarse2500_fifo500_v1')
INDEX = ROOT/'selection.json'
AUDIT = ROOT/'bank_audit.json'
AUTHORIZATION = EXECUTION/'coarse_limit_authorization.json'
AUDIT_RECEIPT = EXECUTION/'bank_audit.json'
COARSE_LIMIT_BYTES = 600_000_000
SCHEMA = 'coarse2500-bank-directory-adapter-v1'
EXPECTED_INDEX_SHA256 = 'be26e09a1dc18c997cd1066e37ee647c902cebe8edddd296a7fc4ee6c0e63f9e'
EXPECTED_AUDIT_SHA256 = 'bbb99bd8557917108b7c7537e6bfc0c46a8a0a1ac0302ee62f3eea12c4b1b4df'
EXPECTED_AUTHORIZATION_SHA256 = '064c911db6699d2a60796730b8c343794340c1e9be5c7001d1e0b3aacddaa510'
EXPECTED_RECEIPT_SHA256 = '2377fb784022e939d24e69b945b020c635936d5c5e134c5fb2c0c198170be6c3'


def _regular(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('A bound artifact is missing or is not a nonsymlink file: '+str(path))
    return path.resolve(strict=True)


def _bank_folder(folder, *, exists):
    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError('The bank directory cannot be a symlink')
    allowed = ROOT.resolve(strict=True)/'bank'
    resolved = folder.resolve(strict=exists)
    if resolved != allowed or (exists and not resolved.is_dir()):
        raise ValueError('Only the new experiment bank directory is allowed')
    return resolved


def _validate_source_artifacts(*, guard):
    """Bind user allowance, prior numeric audit, source index, and release."""
    guard()
    index_path, audit_path = _regular(INDEX), _regular(AUDIT)
    authorization_path, receipt_path = _regular(AUTHORIZATION), _regular(AUDIT_RECEIPT)
    index_sha, audit_sha = sha_file(index_path), sha_file(audit_path)
    auth_sha, receipt_sha = sha_file(authorization_path), sha_file(receipt_path)
    index, audit = read_json(index_path), read_json(audit_path)
    authorization, receipt = read_json(authorization_path), read_json(receipt_path)
    if (type(authorization.get('coarse_limit_bytes')) is not int
            or authorization['coarse_limit_bytes'] != COARSE_LIMIT_BYTES
            or receipt.get('authorization_sha256') != auth_sha):
        raise ValueError('The explicit 600 MB user allowance or its audit binding changed')
    if (index_sha != EXPECTED_INDEX_SHA256 or audit_sha != EXPECTED_AUDIT_SHA256
            or auth_sha != EXPECTED_AUTHORIZATION_SHA256 or receipt_sha != EXPECTED_RECEIPT_SHA256):
        raise ValueError('A pinned index, audit, authorization, or receipt identity changed')
    if (index.get('passed') is not True or index.get('index_only') is not True
            or index.get('selected_count') != native.EXPECTED_ROWS
            or index.get('logical_payload_bytes') != native.EXPECTED_PAYLOAD_BYTES
            or index.get('model_revision') != native.manifest.REVISION):
        raise ValueError('The audited 2500-row coordinate index changed')
    storage, similarity = audit.get('storage', {}), audit.get('similarity', {})
    if (audit.get('passed') is not True or audit.get('records') != native.EXPECTED_ROWS
            or audit.get('selection_index_sha256') != index_sha
            or audit.get('cuda_initialized') is not False
            or storage.get('coarse_limit_bytes') != COARSE_LIMIT_BYTES
            or storage.get('numeric_payload_bytes') != native.EXPECTED_PAYLOAD_BYTES
            or storage.get('index_identity', {}).get('sha256') != index_sha
            or audit.get('source_audit', {}).get('rows_checked') != native.EXPECTED_ROWS
            or similarity.get('pairs_checked') != native.EXPECTED_ROWS*(native.EXPECTED_ROWS-1)//2
            or similarity.get('threshold_strict') != .9
            or not isinstance(similarity.get('nearest_max'), (int,float))
            or not similarity['nearest_max'] < .9
            or audit.get('consumer_audit', {}).get('layers_checked') != 25):
        raise ValueError('The prior source, similarity, or CPU consumer audit is incomplete')
    native_sha = sha_file(native.__file__)
    if (receipt.get('passed') is not True or audit.get('code_sha256') != native_sha
            or receipt.get('sources', {}).get('moe_am/coarse_2500_bank.py') != native_sha):
        raise ValueError('The completed audit does not bind the current native loader')
    attempt = Path(receipt.get('attempt', '')).resolve(strict=True)
    if not attempt.is_relative_to((EXECUTION/'guard/attempts').resolve(strict=True)):
        raise ValueError('The audit attempt is outside this experiment')
    release, terminal, complete = (_regular(attempt/name) for name in
                                    ('release.json','terminal.json','complete.json'))
    if (sha_file(release) != receipt.get('release_sha256')
            or read_json(release).get('released') is not True
            or read_json(terminal).get('Running') is not False
            or read_json(terminal).get('ExitCode') != 0
            or read_json(terminal).get('OOMKilled') is not False):
        raise ValueError('The independent audit worker release is not verified')
    completion = read_json(complete)
    if (completion.get('passed') is not True or completion.get('exit_code') != 0
            or completion.get('GPU') is not False or completion.get('business_revoked') is not False):
        raise ValueError('The independent CPU audit did not complete normally')
    guard()
    return {'index':{'path':str(index_path),'sha256':index_sha},
            'audit':{'path':str(audit_path),'sha256':audit_sha},
            'authorization':{'path':str(authorization_path),'sha256':auth_sha},
            'audit_receipt':{'path':str(receipt_path),'sha256':receipt_sha},
            'audit_release':{'path':str(release),'sha256':sha_file(release)},
            'native_loader_sha256':native_sha}


def prepare(bank_folder, *, guard=lambda:None):
    """Publish a small manifest only; an existing manifest is never changed."""
    guard()
    folder = _bank_folder(bank_folder, exists=False)
    identities = _validate_source_artifacts(guard=guard)
    record = {'schema':SCHEMA, 'passed':True, 'records':native.EXPECTED_ROWS,
              'model_revision':native.manifest.REVISION,
              'coarse_limit_bytes':COARSE_LIMIT_BYTES,
              'numeric_payload_bytes':native.EXPECTED_PAYLOAD_BYTES,
              'numeric_payload_loaded':False, 'adapter_sha256':sha_file(__file__),
              'artifacts':identities, 'created_at':now()}
    data = (json.dumps(record,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')
    if shutil.disk_usage(ROOT).free - len(data) < (20 << 30):
        raise OSError('The 20 GiB free-space reserve prevents manifest publication')
    folder.mkdir(parents=False, exist_ok=True)
    target = folder/'manifest.json'
    if target.exists() or target.is_symlink():
        raise FileExistsError('The existing bank manifest is immutable')
    if any(folder.iterdir()):
        raise ValueError('The new bank directory must be empty')
    with tempfile.NamedTemporaryFile(mode='wb',prefix='.bank-manifest-',dir=folder,delete=False) as stream:
        temp=Path(stream.name)
        try:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        guard()
        os.link(temp,target)
    finally:
        temp.unlink(missing_ok=True)
    return {'passed':True, 'manifest_path':str(target), 'manifest_sha256':sha_file(target),
            'records':record['records'], 'numeric_payload_loaded':False}


def load_bank(bank_folder, *, guard=lambda:None):
    """Stream-compatible loader, bound to the actual 600 MB user allowance."""
    guard()
    folder = _bank_folder(bank_folder, exists=True)
    path = _regular(folder/'manifest.json')
    record = read_json(path)
    if (record.get('schema') != SCHEMA or record.get('passed') is not True
            or record.get('records') != native.EXPECTED_ROWS
            or record.get('model_revision') != native.manifest.REVISION
            or record.get('coarse_limit_bytes') != COARSE_LIMIT_BYTES
            or record.get('numeric_payload_bytes') != native.EXPECTED_PAYLOAD_BYTES
            or record.get('numeric_payload_loaded') is not False
            or record.get('adapter_sha256') != sha_file(__file__)):
        raise ValueError('The bank adapter manifest has changed or is not authorized')
    actual = _validate_source_artifacts(guard=guard)
    if record.get('artifacts') != actual:
        raise ValueError('A bound bank, audit, authorization, or receipt identity changed')
    guard()
    arrays, coordinates, audit = native.load_bank(INDEX,
        coarse_limit_bytes=COARSE_LIMIT_BYTES, guard=guard)
    if (len(coordinates) != native.EXPECTED_ROWS
            or audit.get('coarse_limit_bytes') != COARSE_LIMIT_BYTES
            or audit.get('numeric_payload_bytes') != native.EXPECTED_PAYLOAD_BYTES
            or audit.get('index_identity', {}).get('sha256') != actual['index']['sha256']):
        raise ValueError('The loaded bank differs from the independently audited source')
    return arrays, coordinates, {'records':len(coordinates),
        'adapter_manifest_sha256':sha_file(path), 'artifacts':actual,
        'coarse_limit_bytes':COARSE_LIMIT_BYTES, 'native_audit':audit}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare',))
    parser.add_argument('--bank-dir',type=Path,required=True)
    parser.add_argument('--lease',type=Path,required=True)
    args=parser.parse_args()
    result=prepare(args.bank_dir,guard=lambda:check_lease(args.lease))
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
