"""Run baseline operator profiling under the existing GPU-priority monitor."""
from .common import atomic_json,now,read_json
from .full_trace_precheck import OLD,NEW,LIMIT
from .guard import retry_container
from .history_common import MODEL_PATH,MODEL_REVISION
from .history_prediction import configure
from .joint_guard import Monitor
from .noextra_audit import ROOT
from .pipeline import save_job


def main():
    root=ROOT.resolve()
    if not read_json(root/'audit.json').get('passed'):raise ValueError('Source audit required')
    with Monitor() as monitor:
        configure(monitor,root,MODEL_PATH.resolve())
        job={'mode':'profile_live','source_dir':str(OLD.resolve()),'output_dir':str(root),
             'precheck_path':str((NEW/'precheck.json').resolve()),'source_precheck_path':str((NEW/'precheck.json').resolve()),
             'model_path':str(MODEL_PATH.resolve()),'model_key':'deepseek','revision':MODEL_REVISION,
             'result_limit_bytes':LIMIT,'lease_path':str(monitor.path),'seed':17}
        path=root/'jobs/profile_live.json';path.parent.mkdir(parents=True,exist_ok=True);save_job(path,job)
        atomic_json(root/'profile_live_status.json',{'phase':'waiting_or_profiling','lease_path':str(monitor.path),'updated_at':now()})
        retry_container(monitor,['python','-m','moe_am.noextra_profile_live','--job',str(path)],gpu=True,label='noextra-profile-live')
        if not read_json(root/'profile_live/complete.json').get('passed'):raise ValueError('Profile did not pass')
        atomic_json(root/'profile_live_status.json',{'phase':'complete','updated_at':now()})


if __name__=='__main__':main()
