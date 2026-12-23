"""CPU-only reporting recovery; never repeat completed accuracy or timing."""
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file
from . import history_fp16_hardware as main


def run():
    identity=main.freeze()
    if not all(read_json(main.ROOT/name).get('passed') for name in ('accuracy/complete.json','benchmark/complete.json')):
        raise ValueError('Do not recover reporting from incomplete experiment data')
    names=('history_fp16_finalize.py','history_fp16_report_recovery.py')
    paths=[Path(__file__).with_name(n) for n in names]+[Path('/opt/moe/project/tests/test_history_fp16_report_recovery.py')]
    before={str(p):sha_file(p) for p in paths}
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_history_fp16_report_recovery'))
    if not tests.wasSuccessful() or tests.skipped:raise ValueError('Report serialization contracts failed')
    content={'scientific_identity':identity,'sources':before,'tests':tests.testsRun,
        'original_report_sha256':sha_file(Path(__file__).with_name('history_fp16_report.py')),
        'scope':'CSV union-of-fields serialization only; original frozen scientific report math unchanged',
        'control_revision_sha256':sha_file(main.EXECUTION/'operational_revision.json')}
    revision=digest(content);folder=main.EXECUTION/'report_recovery';folder.mkdir(exist_ok=True)
    path=folder/'revision.json'
    if path.exists():
        if read_json(path)['identity']!=revision:raise ValueError('Report recovery revision changed')
    else:
        for p in paths:shutil.copyfile(p,folder/p.name)
        partial=folder/'partial_output_before_fix';partial.mkdir(exist_ok=True)
        if (main.ROOT/'report').exists():
            for p in (main.ROOT/'report').iterdir():
                if p.is_file():shutil.copyfile(p,partial/p.name)
        atomic_json(path,{'passed':True,'identity':revision,**content,'at':now()})
    seal=main.ROOT/'report/publication.json';start=time.time()
    if not seal.exists():
        from .history_prediction import configure
        from .local_single_pipeline import MODEL
        from .c4_guarded_docker_v1 import run_cpu_container
        from .cpu_incremental_cpu_guard import cpu_monitor_type
        from .history_fp16_control import monitor_factory
        main.status('report_recovery')
        with main.guarded() as guard:
            cls=monitor_factory(cpu_monitor_type)(guard.GammaBudgetMonitor)
            with cls(output=main.ROOT,execution=main.EXECUTION) as monitor:
                configure(monitor,main.ROOT,MODEL)
                while True:
                    try:
                        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=',
                            'OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                            'python3','-m','moe_am.history_fp16_report_recovery','--lease-path',str(monitor.path)],
                            label='fp16-hardware-report-recovery');break
                    except BusinessBusy:monitor.rearm()
        if not seal.exists() or not read_json(seal).get('passed'):raise ValueError('Recovered report not sealed')
        atomic_json(main.ROOT/'report_release.json',{'passed':True,'attempt':str(attempt),
            'seal_sha256':sha_file(seal),'recovery_revision_sha256':sha_file(path),'at':now()})
        clock=read_json(main.ROOT/'campaign_clock.json')
        clock['stages']['report']={'attempt':str(attempt),'wall_seconds':time.time()-start,'report_recovery':True}
        atomic_json(main.ROOT/'campaign_clock.json',clock)
    if {str(p):sha_file(p) for p in paths}!=before or main.freeze()!=identity:
        raise ValueError('Reporting sources changed during publication')
    main.run()  # All four seals exist: finalization only, no container launch.
    done=read_json(main.ROOT/'campaign_complete.json');done.update(report_recovered=True,report_recovery_sha256=sha_file(path))
    atomic_json(main.ROOT/'campaign_complete.json',done)
    atomic_json(main.ROOT/'report_recovery_complete.json',{'passed':True,'identity':revision,
        'scientific_identity':identity,'campaign_complete_sha256':sha_file(main.ROOT/'campaign_complete.json'),'at':now()})
    main.status('complete_with_report_recovery',automatic_resume=False,report_recovery_identity=revision)


if __name__=='__main__':run()
