"""Single FIFO80 pass using the frozen, already exercised system runtime.

Only the plan, reused-reference location and diagnostic labels are adapted.
The actual predictor, expert cache, transfers and native model remain the
original implementation. No GPU work, test or controller starts on import.
"""
from pathlib import Path
import hashlib
import inspect
import textwrap

from .common import atomic_json, read_json, sha_file

PRIOR = Path('/opt/moe/data/results/deepseek_wildchat_system_v1')
FROZEN_LIVE_SHA256 = '7b21b44f574a660089633c677a76686e8638d13236f6ea9fd62876a7b8fe3a4f'


def require(ok,message):
    if not ok:raise ValueError(message)


def schedule80(rows,rounds):
    require(rounds==1 and len(rows)==len({r['id'] for r in rows})==80,
            'Exactly80 distinct FIFO requests, once each, are required')
    return [dict(round=0,stream_position=position,request_id=row['id'],arm='fifo')
            for position,row in enumerate(rows)]


def reference_root(experiment):
    cfg=experiment.config()
    path=Path(cfg.get('reference_prepare_path',PRIOR/'prepare/complete.json')).resolve()
    require(path==PRIOR.resolve()/'prepare/complete.json' and path.is_file() and not path.is_symlink(),
            'Reuse only the completed original alternating-stream CPU reference')
    expected=cfg.get('reference_prepare_sha256')
    require(isinstance(expected,str) and len(expected)==64 and sha_file(path)==expected,
            'Reused CPU reference receipt SHA differs')
    return path.parent


def reference_ok(manifest,rows,cfg):
    require(manifest.get('passed') is True
            and manifest.get('binding',{}).get('ordered_request_ids')==[row['id'] for row in rows]
            and manifest['binding'].get('model_revision')=='604d5664dddd88a0433dbae533b7fe9472482de0'
            and manifest['binding'].get('fifo_capacity')==64
            and manifest['binding'].get('coarse_records')==1024,
            'Reused CPU reference method or alternating80 stream changed')
    path=Path(cfg['reference_prepare_path']).resolve()
    require(sha_file(path)==cfg['reference_prepare_sha256'],'Reused CPU receipt changed while reading')
    for name,expected in manifest['outputs'].items():
        target=(path.parent/name).resolve()
        require(target.is_relative_to(path.parent) and sha_file(target)==expected,'Reused CPU artifact changed: '+name)
    return True


def clone_runner():
    """Auditable literal-only edits; reversing them recovers exact old source."""
    from . import wildchat_system_live as old
    require(sha_file(old.__file__)==FROZEN_LIVE_SHA256,'Original frozen system source changed')
    source=textwrap.dedent(inspect.getsource(old.run))
    changes=(
        ("phase in ('smoke','timing','diagnose')", "phase == 'timing'",1),
        ("Path(experiment.ROOT)/'prepare/complete.json'", "(reference_root(experiment)/'complete.json')",2),
        ("Path(experiment.ROOT)/'prepare',rows", "reference_root(experiment),rows",1),
        ("reference_manifest['binding']['config_identity']==cfg['identity']", "reference_ok(reference_manifest,rows,cfg)",1),
        ("rounds=3 if phase=='timing' else 1", "rounds=1 if phase=='timing' else 1",2),
        ("for arm,history in histories.items():", "for arm,history in ():",1),
        ("if phase!='smoke':", "if False:  # no additional GPU warmup requests",1),
        ("diagnostic=phase=='diagnose'", "diagnostic=True",1),
        ("else 80))*3*rounds", "else 80))*1*rounds",1),
        ("formal_timing=phase=='timing'", "formal_timing=False,measured_with_probes=True",1),
        ("diagnostic_probe_enabled=phase=='diagnose'", "diagnostic_probe_enabled=True",1),
    )
    adapted=source
    for before,after,count in changes:
        require(adapted.count(before)==count,'Frozen runtime plan boundary changed: '+before)
        adapted=adapted.replace(before,after)
    recovered=adapted
    for before,after,count in reversed(changes):
        require(recovered.count(after)==count,'Ambiguous reverse adaptation: '+after)
        recovered=recovered.replace(after,before)
    require(recovered==source,'Original system runtime was not exactly recovered')
    namespace=dict(vars(old));namespace.update(schedule=schedule80,reference_root=reference_root,reference_ok=reference_ok)
    exec(compile(adapted,__file__+':single_fifo80_plan','exec'),namespace)
    proof=dict(passed=True,old_source_sha256=FROZEN_LIVE_SHA256,
        original_run_sha256=hashlib.sha256(source.encode()).hexdigest(),
        adapted_run_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        exact_reverse_verified=True,replacements=[dict(before=a,after=b,count=c) for a,b,c in changes],
        schedule_replacement='one fifo arm, one round, original alternating80 order',
        new_GPU_warmup_requests=0,new_GPU_smoke_requests=0,new_CPU_accuracy_replays=0,
        timing_scope='Actual80 requests instrumented with per-block/core/real-z/copy diagnostics; not uninstrumented throughput')
    return namespace['run'],proof


def run(lease,experiment):
    """Exactly the requested80 real requests; admission remains external."""
    require(bool(lease),'External platform admission lease is required')
    old_reference=reference_root(experiment)
    cfg=experiment.config();manifest=read_json(old_reference/'complete.json')
    require(cfg.get('request_ids')==manifest['binding']['ordered_request_ids'],
            'Use the original alternating80 inputs without replacement')
    reference_ok(manifest,[{'id':rid} for rid in cfg['request_ids']],cfg)
    function,proof=clone_runner()
    proof.update(reference_prepare_path=str(old_reference/'complete.json'),
        reference_prepare_sha256=cfg['reference_prepare_sha256'],
        reference_prepare_identity=manifest['identity'],config_identity=cfg['identity'])
    path=Path(experiment.ROOT)/'adapter.json'
    if path.exists():require(read_json(path)==proof,'Immutable single80 adapter proof changed')
    else:
        experiment.budget(64<<10);atomic_json(path,proof)
    return function('timing',lease,experiment)
