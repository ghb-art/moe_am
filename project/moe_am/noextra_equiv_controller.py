"""Admission and native A equivalence under the platform GPU guard."""
from .common import atomic_json,now,read_json,sha_file
from .full_trace_precheck import OLD,NEW,LIMIT
from .guard import retry_container
from .history_common import MODEL_PATH,MODEL_REVISION
from .history_prediction import configure
from .joint_guard import Monitor
from .noextra_audit import ROOT
from .pipeline import save_job


def main():
    root=ROOT.resolve()
    if not read_json(root/'audit.json').get('passed') or not read_json(root/'profile/complete.json').get('passed'):
        raise ValueError('Audited inputs and baseline profile required')
    with Monitor() as monitor:
        configure(monitor,root,MODEL_PATH.resolve())
        for test in ('test_noextra_candidates.py','test_noextra_equivalence.py','test_noextra_request.py'):
            atomic_json(root/'equiv_status.json',{'phase':'cpu_contracts','test':test,'lease_path':str(monitor.path),'updated_at':now()})
            retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests','-p',test,'-v'],
                            gpu=False,label='noextra-test-'+test[:-3])
        for mode,marker,gpu in [('smoke','equivalence/A/smoke/complete.json',True),
                               ('equivalence','equivalence/A/full/complete.json',True),
                               ('accuracy','accuracy/A/complete.json',False)]:
            job={'mode':mode,'version':'A','enabled':[],'source_dir':str(OLD.resolve()),'output_dir':str(root),
                 'precheck_path':str((NEW/'precheck.json').resolve()),'source_precheck_path':str((NEW/'precheck.json').resolve()),
                 'model_path':str(MODEL_PATH.resolve()),'model_key':'deepseek','revision':MODEL_REVISION,
                 'result_limit_bytes':LIMIT,'lease_path':str(monitor.path),'seed':17}
            path=root/'jobs'/('a_'+mode+'.json');save_job(path,job)
            atomic_json(root/'equiv_status.json',{'phase':'A_'+mode,'lease_path':str(monitor.path),'updated_at':now()})
            if not (root/marker).is_file():
                retry_container(monitor,['python','-m','moe_am.noextra_equivalence','--job',str(path)],gpu=gpu,label='noextra-a-'+mode)
            if not read_json(root/marker).get('passed'):raise ValueError('A stage did not pass: '+mode)
        atomic_json(root/'equiv_status.json',{'phase':'A_complete','updated_at':now()})


if __name__=='__main__':main()
