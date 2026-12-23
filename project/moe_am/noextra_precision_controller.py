"""Record pinned-image reduction settings under a CPU-only business lease."""
from .common import atomic_json,now
from .full_trace_precheck import OLD,NEW,LIMIT
from .guard import retry_container,snapshot
from .history_common import MODEL_PATH,MODEL_REVISION
from .history_cpu_guard import HistoryCPUMonitor
from .history_prediction import configure
from .noextra_audit import ROOT
from .pipeline import save_job


def main():
    root=ROOT.resolve();state=snapshot();pids=state.get('foreign_gpu_pids')
    if state.get('error') or not isinstance(pids,list) or any(type(x) is not int or x<=0 for x in pids):
        raise RuntimeError('GPU inventory unavailable')
    with HistoryCPUMonitor(allowed_pids=set(pids)) as monitor:
        configure(monitor,root,MODEL_PATH.resolve())
        job={'mode':'capture','source_dir':str(OLD.resolve()),'output_dir':str(root),
             'source_precheck_path':str((NEW/'precheck.json').resolve()),'model_path':str(MODEL_PATH.resolve()),
             'model_key':'deepseek','revision':MODEL_REVISION,'result_limit_bytes':LIMIT,
             'lease_path':str(monitor.path),'seed':17}
        path=root/'jobs/precision_early.json';path.parent.mkdir(parents=True,exist_ok=True);save_job(path,job)
        atomic_json(root/'precision_status.json',{'phase':'waiting_or_recording','lease_path':str(monitor.path),'updated_at':now()})
        retry_container(monitor,['python','-m','moe_am.noextra_precision','--capture-job',str(path)],gpu=False,label='noextra-precision-early')
        atomic_json(root/'precision_status.json',{'phase':'complete','updated_at':now()})


if __name__=='__main__':main()
