"""Immutable identity for the mixed-bank streaming validation workers.

Import and identity checks are read-only.  The host supervisor is responsible
for recording the returned configuration and freezing a separate source copy.
"""
from __future__ import annotations
from pathlib import Path
import re

from moe_am.common import digest, read_json, sha_file

PACKAGE=Path(__file__).resolve().parent
HEX=re.compile(r'^[0-9a-f]{64}$')


def require(value, message):
    if not value: raise ValueError(message)


def source_hashes():
    require(PACKAGE.is_dir() and not PACKAGE.is_symlink(), 'Unsafe validation source directory')
    files=sorted(PACKAGE.glob('*.py'))
    require(bool(files), 'Missing validation source files')
    result={}
    for path in files:
        require(path.is_file() and not path.is_symlink(), 'Unsafe validation source file')
        result[path.name]=sha_file(path)
    return result


def current_config(mode):
    """Bind exact upstream receipts, source bytes, input and smoke identities."""
    from moe_am import coarse_1000_layer1 as study, coarse1000_layer1_worker as old
    from coarse1000_resume_v2 import runner as resume
    from coarse1000_select_v2 import runner as select
    from coarse1000_values_v2 import runner as values
    require(mode in ('smoke','full'), 'Unknown validation mode')
    legacy=study.verify_config()
    for stage in ('contracts','smoke'):
        require(study.completed(stage,legacy), 'Missing original prerequisite: '+stage)
    prior=resume.current_config();resume.verify_snapshot(prior);resume.resume_receipt(prior)
    selection=select.read_config();select.verify_selection_receipt(selection)
    val=values.read_config();values.verify_values_receipt(val)
    require(prior['identity']==selection['continuation_identity']==val['continuation_identity']
            and selection['identity']==val['selection_identity'], 'Validation upstream identities differ')
    input_sha=sha_file(old.VALIDATION)
    require(input_sha==legacy['input_manifest_sha256'].get(str(old.VALIDATION)),
            'Validation manifest differs from frozen input')
    checks=study.ROOT/'phases/smoke/checks.json'
    marker=read_json(study.ROOT/'phases/smoke/complete.json')
    require(not checks.is_symlink() and checks.is_file() and
            marker.get('outputs',{}).get('phases/smoke/checks.json')==sha_file(checks),
            'Original real smoke checks changed')
    smoke=read_json(checks)
    ids=[r.get('request_id') for r in smoke.get('requests',[])]
    require(smoke.get('passed') is True and len(ids)==2 and len(set(ids))==2 and
            all(isinstance(x,str) and x for x in ids), 'Expected two fixed smoke requests')
    body={'schema':'coarse1000-validation-v2', 'mode':mode,
          'legacy_identity':legacy['identity'],
          'legacy_config_sha256':sha_file(study.ROOT/'run_config.json'),
          'continuation_identity':prior['identity'],
          'continuation_receipt_sha256':sha_file(resume.RESULT/('owner_receipt_'+prior['identity']+'.json')),
          'selection_identity':selection['identity'],
          'selection_receipt_sha256':sha_file(select.RESULT/('owner_receipt_'+selection['identity']+'.json')),
          'values_identity':val['identity'],
          'values_receipt_sha256':sha_file(values.RESULT/('owner_receipt_'+val['identity']+'.json')),
          'validation_manifest_sha256':input_sha,'smoke_checks_sha256':sha_file(checks),
          'smoke_ids':ids,'revision':old.REVISION,'source_sha256':source_hashes()}
    return dict(body, identity=digest(body))


def verify_config(config):
    require(isinstance(config,dict) and config.get('mode') in ('smoke','full') and
            config==current_config(config['mode']), 'Validation config or source/upstream changed')
    require(isinstance(config.get('identity'),str) and HEX.fullmatch(config['identity']),
            'Validation identity malformed')
    return config


def validate_job(job,config):
    """Validate a single host-created job shared by the two roles."""
    from moe_am import coarse_1000_layer1 as study
    from moe_am.common import check_lease
    verify_config(config)
    require(isinstance(job,dict) and job.get('stage')=='validation_evaluate' and
            job.get('identity')==config['identity'] and job.get('mode')==config['mode'] and
            job.get('legacy_identity')==config['legacy_identity'] and
            job.get('source_sha256')==config['source_sha256'] and
            job.get('validation_manifest_sha256')==config['validation_manifest_sha256'] and
            job.get('smoke_ids')==config['smoke_ids'], 'Validation job identity differs')
    lease=Path(job.get('lease_path',''))
    require(not lease.is_symlink() and lease.is_file() and
            lease.resolve().is_relative_to((study.EX/'guard'/'leases').resolve()),
            'Validation lease is not owned by this study')
    phase=Path(job.get('phase_directory',''))
    expected=study.ROOT/'validation_v2'/config['mode']
    require(not phase.is_symlink() and phase.resolve()==expected.resolve(), 'Validation output directory differs')
    check_lease(str(lease))
    return job
