"""Guarded real-model test of MoE-Infinity demand LRU on the fixed WildChat 80."""
import argparse
import fcntl
from pathlib import Path
import shlex
import subprocess

from paper80_v2.resident import _derive
from . import paired67
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .cache_followup_queue import stage_attempt
from .infinity_policy_slots import BUILD, LIB

ROOT = paired67.ROOT.with_name('deepseek_official_infinity_lru80_v1')
PROJECT = Path('/opt/moe/project')
ENTRY = 'moe_am.official_infinity_lru80'
REV = 'a306c25df26f0669d3d3636cf1e417e48bf057c1'
UPSTREAM = {'eviction_policy.h':'c0c468c6508e2a3e3305840e94f95c6e3dc8e2b3ca0ebd250e60abb2b94c22b1',
            'eviction_policy.cpp':'4d02f0fa87aaebe8dc167afd323934c9c7b72468a61df7a3048f25b7464f5c0c'}
budget = _derive(paired67.projected_progress.budget, (), ROOT=ROOT, EXECUTION=BUILD)
publish = _derive(paired67.previous.retained.publish, (), ROOT=ROOT)


def command(phase):
    return [f'--unit=moe-infinity-lru80-{phase}' if w.startswith('--unit=') else
            ENTRY if w == paired67.ENTRY else phase if w == 'run' else w for w in paired67.command()]


def sources(names):
    return {n: sha_file(PROJECT/'moe_am'/n) for n in names}


def compile_bridge():
    from .infinity_policy_slots import native
    inc = BUILD/'upstream'
    for name, required in UPSTREAM.items():
        if sha_file(inc/'prefetch'/name) != required:
            raise ValueError('Upstream source digest mismatch: ' + name)
    tmp = LIB.with_suffix('.building.so')
    subprocess.run(['g++', '-O2', '-std=c++17', '-shared', '-fPIC', '-I', str(inc),
                    str(inc/'prefetch/eviction_policy.cpp'), str(PROJECT/'moe_am/infinity_policy_bridge.cpp'),
                    '-o', str(tmp)], check=True)
    tmp.replace(LIB)
    lib = native()
    p = lib.new_lru(3)
    import ctypes
    try:
        for n in (64, 128, 192):
            lib.touch_lru(p, -1, n)
        lib.touch_lru(p, 64, 64)
        if lib.victim_lru(p, 257, None, 0) != 128:
            raise AssertionError('Oldest cross-layer expert not selected')
        if lib.victim_lru(p, 257, (ctypes.c_int * 1)(128), 1) != 192:
            raise AssertionError('Active victim exclusion failed')
        lib.touch_lru(p, 128, 257)
        if lib.victim_lru(p, 66, None, 0) != 192:
            raise AssertionError('Admission order changed')
    finally:
        lib.drop_lru(p)
    atomic_json(ROOT/'policy_build.json', dict(passed=True, sha256=sha_file(LIB), revision=REV,
        upstream=UPSTREAM, bridge=sources(['infinity_policy_bridge.cpp', 'infinity_policy_slots.py'])))


def stage(label, proof, argv=None, *, job=None):
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=BUILD, publish=publish, budget=budget)
    return attempt(label, proof, argv, gpu=job is not None, job=job)


def control(phase):
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    with (BUILD/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        budget(8 << 20)
        if phase in ('build', 'policy'):
            stage('policy_build', ROOT/'policy_build.json', ['python3','-B','-m',ENTRY,'compile'])
        if phase == 'build':
            return
        if phase == 'policy':
            recovered = ROOT/'policy_gpu_recovered.json'
            if recovered.is_file():
                r = read_json(recovered)
                measurement = ROOT/'gpu_policy/run/complete.json'
                if not r['passed'] or r['sha256'] != sha_file(measurement):
                    raise ValueError('Recovered measurement was changed')
                paired67.checked_outputs(measurement.parent, read_json(measurement)['files'])
                return
            files=sources(['infinity_policy_trial.py','infinity_policy_slots.py','infinity_policy_bridge.cpp'])
            cfg = dict(revision=REV, source=files, scope='upstream C++ LRU in project model runner',
                       build_sha256=sha_file(LIB), prior_config=sha_file(paired67.ROOT/'config.json'),
                       requests=80, slots=895, resident_routed_layers=[], prefetch=False,
                       gpu_sample_limit=24000000000, allocator_limit=22000000000,
                       submitted=shlex.join(command(phase)))
            cfg_path=ROOT/'policy_config.json'
            atomic_json(cfg_path, cfg)
            job=dict(stage='timing',policy='lru',arm='official_policy',round=0,binding=digest(cfg))
            proof=ROOT/'policy_gpu_complete.json'
            try:
                stage('official_policy_gpu', proof, job=job)
            except BaseException as exc:
                publish('interrupted', error=repr(exc))
                raise
            publish('policy_complete', proof=str(proof))
            return
        raise ValueError(phase)


def worker(path):
    from .infinity_policy_trial import worker as measure
    job=read_json(path)
    def guard():
        check_lease(job['lease_path'])
    cfg=read_json(ROOT/'policy_config.json')
    if digest(cfg)!=job['binding'] or cfg['source']!=sources(cfg['source']) or sha_file(LIB)!=cfg['build_sha256']:
        raise RuntimeError('Worker input or source identity changed')
    guard()
    results=measure(job, guard)
    receipt=ROOT/'gpu_policy/run/complete.json'
    if not receipt.exists():
        raise RuntimeError('Missing real-model result receipt')
    atomic_json(ROOT/'policy_gpu_complete.json', dict(passed=True, **{k:job[k] for k in
        ('stage','arm','policy','round','binding')}, measurement=str(receipt), sha256=sha_file(receipt)))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=80, at=now()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['compile','build','policy','worker'])
    p.add_argument('--job',type=Path)
    a=p.parse_args()
    if a.phase=='compile':
        compile_bridge()
    elif a.phase=='worker':
        worker(a.job)
    else:
        control(a.phase)

if __name__=='__main__':
    main()
