"""Guarded fixed-image build and CPU contracts; never auto-start on import."""
from pathlib import Path
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_cpp_projection_v1')
    execution=Path('/opt/moe/data/execution/local_single_cpp_projection_v1')
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/cpp/local_single_projection.cpp','moe_am/local_single_cpp_projection.py',
           'moe_am/local_single_cpp_projection_tests.py','moe_am/history_evaluation.py',
           'moe_am/local_single_cpu_core.py','moe_am/local_single_cpu_prestage.py',
           'moe_am/local_cross_layer_index.py','tests/test_local_single_cpp_projection.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p','test_local_single_cpp_projection.py','-v'],gpu=False,label='local-single-cpp-projection-tests')
        if 'skipped=' in (attempt/'worker.log').read_text():raise RuntimeError('Fixed-image C++ tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:raise RuntimeError('Projection source changed during tests')
        build_path=execution/'build_receipt.json';build=read_json(build_path)
        if (build.get('source_sha256')!=sha_file(base/'moe_am/cpp/local_single_projection.cpp') or
                sha_file(Path(build['library']))!=build.get('library_sha256')):
            raise RuntimeError('Compiled artifact/source SHA differs')
        launch=read_json(attempt/'launch.json')
        images=[x for x in launch['argv'] if isinstance(x,str) and x.startswith('sha256:')]
        if launch.get('gpu') is not False or len(images)!=1:raise RuntimeError('CPU-only pinned-image audit differs')
        atomic_json(execution/'tests'/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(attempt/'worker.log'),
            'source_sha256':before,'image_digest':images[0],
            'build_receipt':str(build_path),'build_receipt_sha256':sha_file(build_path),
            'compiled_artifact_sha256':build['library_sha256']})


if __name__=='__main__':main()
