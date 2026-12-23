"""Run only CPU equivalence over existing traces, under existing resource caps."""
from .common import BusinessBusy,atomic_json,now,read_json,sha_file


def main():
    from .cpu_fast_pipeline import ROOT,EXECUTION,guarded,space
    from .cpu_native_core import DEFAULT_BUILD
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    prepared=read_json(ROOT/'native_prepare/complete.json')
    if prepared.get('passed') is not True:raise ValueError('Native CPU contracts required')
    for rel,wanted in prepared['sources'].items():
        if sha_file('/opt/moe/project/'+rel)!=wanted:raise ValueError('Native tested source differs')
    space(32<<20)
    with guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                    'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m','moe_am.cpu_native_replay',
                    '--lease',str(monitor.path),'--build-dir',str(DEFAULT_BUILD)],label='cpu-native-80000-equivalence')
                break
            except BusinessBusy:monitor.rearm()
    summary=read_json(ROOT/'native_accuracy/summary.json')
    if summary.get('passed') is not True or summary.get('events')!=80000 or summary.get('mismatch_events')!=0:
        raise ValueError('All native events must reproduce exactly')
    atomic_json(ROOT/'native_accuracy/release_complete.json',{'passed':True,'attempt':str(attempt),
        'report_sha256':sha_file(ROOT/'native_accuracy/summary.json'),'at':now()})


if __name__=='__main__':main()
