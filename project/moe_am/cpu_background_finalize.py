"""CPU-only publication of completed timing, with profiler failure explicit."""
from .common import atomic_json,now,read_json,sha_file


def main():
    from .cpu_background import guarded,EXECUTION,status
    from .cpu_background_accuracy import ROOT
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .common import BusinessBusy
    with guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                    'moe_am.cpu_background_report','--allow-missing-profile'],label='cpu-background-timing-report')
                break
            except BusinessBusy:monitor.rearm()
    result=read_json(ROOT/'report/summary.json')
    if not result.get('passed') or result.get('trials')!=45:
        raise ValueError('Completed formal timing report required')
    prior=ROOT/'report/status_before_publication.json'
    if not prior.exists():atomic_json(prior,read_json(ROOT/'status.json'))
    atomic_json(ROOT/'report/publication.json',{'passed':True,'attempt':str(attempt),
        'summary_sha256':sha_file(ROOT/'report/summary.json'),
        'profiler_measured':result['independent_profile_measured'],'at':now()})
    status('complete' if result['independent_profile_measured'] else 'complete_with_profile_warning')


if __name__=='__main__':main()
