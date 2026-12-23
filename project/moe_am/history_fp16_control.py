"""Control-only heartbeat scheduling fix; all frozen scientific files stay intact."""
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from .common import atomic_json,digest,now,read_json,sha_file
from . import history_fp16_hardware as main

POLL_SECONDS=1


def monitor_factory(original):
    def factory(parent):
        class FreshCpuMonitor(original(parent)):
            def __init__(self,*args,**kwargs):
                # The original four-second expiry and every admission/running
                # predicate remain intact. Reduce only the wait after a probe.
                kwargs['poll']=POLL_SECONDS
                super().__init__(*args,**kwargs)
        return FreshCpuMonitor
    return factory


def run():
    from . import cpu_incremental_cpu_guard as cpu_guard
    before=main.freeze()
    suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_history_fp16_control')
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    if not tests.wasSuccessful() or tests.skipped:raise ValueError('CPU heartbeat control contracts failed')
    observation=main.EXECUTION/'heartbeat_observation.json'
    seen=read_json(observation)
    if not any(v['remaining']<0 and v['idle'] and not v['error'] for v in seen['samples']):
        raise ValueError('Expected recorded expiry evidence')
    body={'scientific_identity':before,'controller_sha256':sha_file(Path(__file__)),
        'tests_sha256':sha_file(Path('/opt/moe/project/tests/test_history_fp16_control.py')),
        'observation_sha256':sha_file(observation),'previous_poll_seconds':2,'poll_seconds':POLL_SECONDS,
        'expiry_seconds_unchanged':4,'business_and_resource_predicates_unchanged':True,
        'scientific_sources_unchanged':True,'container_argv_and_limits_unchanged':True,
        'scope':'CPU-only controller wait interval, no changes to experiment mathematics or precision'}
    revision=digest(body);path=main.EXECUTION/'operational_revision.json'
    if path.exists():
        if read_json(path)['identity']!=revision:raise ValueError('Operational revision changed')
    else:
        dest=main.EXECUTION/'operational_source';dest.mkdir(exist_ok=True)
        shutil.copyfile(Path(__file__),dest/'history_fp16_control.py')
        shutil.copyfile(Path('/opt/moe/project/tests/test_history_fp16_control.py'),dest/'test_history_fp16_control.py')
        atomic_json(path,{'passed':True,'identity':revision,**body,'at':now()})
    original=cpu_guard.cpu_monitor_type
    with patch.object(cpu_guard,'cpu_monitor_type',monitor_factory(original)):
        main.run()
    if main.freeze()!=before:raise ValueError('Scientific identity changed')
    atomic_json(main.ROOT/'operational_complete.json',{'passed':True,'identity':revision,
        'scientific_identity':before,'campaign_complete_sha256':sha_file(main.ROOT/'campaign_complete.json'),'at':now()})


if __name__=='__main__':run()
