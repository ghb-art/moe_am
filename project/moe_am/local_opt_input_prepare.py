"""Run the fixed GSM8K text recovery in a guarded CPU-only container."""
from .common import atomic_json, now
from .full_trace_precheck import OLD, NEW, LIMIT
from .guard import retry_container, snapshot
from .history_common import MODEL_PATH, MODEL_REVISION
from .history_cpu_guard import HistoryCPUMonitor
from .history_prediction import configure
from .local_opt_preflight import ROOT
from .pipeline import save_job


def main():
    root=ROOT.resolve();state=snapshot();pids=state.get('foreign_gpu_pids')
    if state.get('error') or not isinstance(pids,list) or any(type(x) is not int or x<=0 for x in pids):
        raise RuntimeError('GPU inventory unknown')
    with HistoryCPUMonitor(allowed_pids=set(pids)) as monitor:
        configure(monitor,root,MODEL_PATH.resolve())
        job={'mode':'prepare','source_dir':str(OLD.resolve()),'output_dir':str(root),
             'precheck_path':str((NEW/'precheck.json').resolve()),'model_path':str(MODEL_PATH.resolve()),
             'model_key':'deepseek','revision':MODEL_REVISION,'result_limit_bytes':LIMIT,
             'lease_path':str(monitor.path)}
        path=root/'jobs'/'request_prepare.json';path.parent.mkdir(parents=True,exist_ok=True);save_job(path,job)
        atomic_json(root/'input_prepare_status.json',{'phase':'waiting_or_preparing','updated_at':now(),'lease_path':str(monitor.path)})
        retry_container(monitor,['python','-m','moe_am.local_cross_layer_request','--job',str(path)],
                        gpu=False,label='local-opt-prepare-questions')
        atomic_json(root/'input_prepare_status.json',{'phase':'complete','updated_at':now()})


if __name__=='__main__':main()
