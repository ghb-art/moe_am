"""CPU-only verification/publication of the completed fair timing comparison."""
from .common import BusinessBusy,atomic_json,now,read_json,sha_file


def main():
    from .cpu_fast_pipeline import ROOT,EXECUTION,guarded
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    with guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                    'moe_am.cpu_fast_report','--variant','cache'],label='cpu-fast-cache-report')
                break
            except BusinessBusy:monitor.rearm()
    result=read_json(ROOT/'report/cache.json')
    if not result.get('complete') or not result.get('passed'):raise ValueError('Formal timing incomplete')
    atomic_json(ROOT/'report/publication.json',{'passed':True,'attempt':str(attempt),
        'report_sha256':sha_file(ROOT/'report/cache.json'),'at':now()})
    atomic_json(ROOT/'status.json',{'phase':'timing_complete','variant':'cache',
        'faster_than_lru_with_ci':result['faster_than_lru_with_ci'],'at':now()})


if __name__=='__main__':main()
