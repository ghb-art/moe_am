"""Stdlib-only exact selection identity; safe for host verification."""
import re
from moe_am.common import digest

SCHEMA = 'coarse1000-mixed-selection-draft-v1'


def _sha(value, name):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}',value) is None:
        raise ValueError('Expected exact SHA256: '+name)
    return value


def make_binding(*, legacy_identity, legacy_config_sha256, resume_identity,
                 resume_owner_sha256, build_manifest_sha256, validation_manifest_sha256,
                 frozen_select_sha256, mixed_join_sha256, adapter_sha256,
                 smoke_marker_sha256, model_receipt_sha256):
    """Hash *verified* old/new evidence and every changed algorithm source."""
    data={'schema':SCHEMA, 'legacy_identity':_sha(legacy_identity,'legacy identity'),
          'legacy_config_sha256':_sha(legacy_config_sha256,'legacy config'),
          'resume_identity':_sha(resume_identity,'resume identity'),
          'resume_owner_sha256':_sha(resume_owner_sha256,'resume owner'),
          'smoke_marker_sha256':_sha(smoke_marker_sha256,'smoke marker'),
          'model_receipt_sha256':_sha(model_receipt_sha256,'model receipt'),
          'build_manifest_sha256':_sha(build_manifest_sha256,'build manifest'),
          'validation_manifest_sha256':_sha(validation_manifest_sha256,'validation manifest'),
          'frozen_select_sha256':_sha(frozen_select_sha256,'frozen selection engine'),
          'mixed_join_sha256':_sha(mixed_join_sha256,'mixed join source'),
          'adapter_sha256':_sha(adapter_sha256,'selection adapter source'),
          'target_layers':list(range(1,27)), 'capacity':1000, 'quota':25}
    return dict(data,identity=digest(data))


