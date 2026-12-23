"""Opt-in blocking completion Event for the existing native input D2H path.

The actor and CPU-ready wait are retained. This changes the successful native
wait from dedicated-stream synchronization to record + blocking Event wait.
It does not establish why an observed GPU gap occurs or promise lower latency.
The scope must be inside the existing borrowed-input scope and between fully
drained requests. One Event is retained by the input pool across installations
and temporarily occupies copied[0]; no payload grows.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util
import os

NAME='moe_prefetch_input_event_v1'
SOURCE=Path(__file__).with_suffix('.cpp')
BASE_SOURCE=Path(__file__).with_name('prefetch_direct_inputs.cpp')
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_prefetch_input_event_v1/native')


def _replace_once(source,old,new):
    if source.count(old)!=1:raise ValueError('Direct-input source rewrite boundary differs: '+old[:80])
    return source.replace(old,new,1)


def expected_source():
    from .common import sha_file
    # This extension derives only from the frozen direct-input code. No source
    # change is made to its library, actor, data movement or arena implementation.
    if sha_file(BASE_SOURCE)!='1e2e1627934b7e67f20a5030ace7619ad5e842a47b7ee985f57c055cdf2b26f8':
        raise ValueError('Frozen direct-input Copier source changed')
    result=BASE_SOURCE.read_text().replace('namespace direct_input','namespace event_input')
    result=_replace_once(result,'// No CUDA compiler/headers, new kernels, streams, events, or buffers required.',
        '// No CUDA compiler/headers, new kernels, streams, or buffers. One replacement blocking Event.')
    result=_replace_once(result,'using StreamSync = int (*)(void*);',
        'using StreamSync = int (*)(void*);\nusing RecordEvent = int (*)(void*, void*);\n'
        'using EventSync = int (*)(void*);')
    result=_replace_once(result,'    void* stream_ = nullptr;',
        '    void* stream_ = nullptr;\n    void* completion_ = nullptr;')
    result=_replace_once(result,'    StreamSync synchronize_ = nullptr;',
        '    StreamSync synchronize_ = nullptr;\n    RecordEvent record_ = nullptr;\n'
        '    EventSync event_sync_ = nullptr;')
    result=_replace_once(result,'Copier(Tensor storage, const std::string& path, uint64_t stream, int device)',
        'Copier(Tensor storage, const std::string& path, uint64_t stream, int device, uint64_t completion)')
    result=_replace_once(result,'stream_(reinterpret_cast<void*>(static_cast<uintptr_t>(stream))), device_(device) {',
        'stream_(reinterpret_cast<void*>(static_cast<uintptr_t>(stream))),\n'
        '          completion_(reinterpret_cast<void*>(static_cast<uintptr_t>(completion))), device_(device) {')
    result=_replace_once(result,'        if (!stream_ || device_ != 0)',
        '        if (!stream_ || !completion_ || device_ != 0)')
    result=_replace_once(result,'            synchronize_ = resolve<StreamSync>("cudaStreamSynchronize");',
        '            synchronize_ = resolve<StreamSync>("cudaStreamSynchronize");\n'
        '            record_ = resolve<RecordEvent>("cudaEventRecord");\n'
        '            event_sync_ = resolve<EventSync>("cudaEventSynchronize");')
    result=_replace_once(result,'                    sources[i].const_data_ptr(), VectorBytes, 2, stream_));',
        '                    sources[i].const_data_ptr(), VectorBytes, 2, stream_));\n'
        '            checked("cudaEventRecord(DtoH completion)", record_(completion_, stream_));')
    result=_replace_once(result,'        checked("cudaStreamSynchronize(DtoH span)", synchronize_(stream_));',
        '        try {\n'
        '            checked("cudaEventSynchronize(DtoH completion)", event_sync_(completion_));\n'
        '        } catch (const std::exception& original) {\n'
        '            std::string message = original.what();\n'
        '            const int code = synchronize_(stream_);\n'
        '            if (code) message += "; "+error("Native input Event-wait error drain", code);\n'
        '            throw std::runtime_error(message);\n'
        '        }')
    result=_replace_once(result,'.def(py::init<Tensor, const std::string&, uint64_t, int>())',
        '.def(py::init<Tensor, const std::string&, uint64_t, int, uint64_t>())')
    return result


def verify_source():
    if SOURCE.read_text()!=expected_source():
        raise ValueError('Event-wait Copier differs from its exact declared source transformation')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,sha_file,now
    from .cpu_native_d2h import _abi_headers
    verify_source()
    if torch.cuda.is_initialized():raise RuntimeError('Input Event build must remain CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1 or torch.cuda.is_initialized():raise RuntimeError('Invalid CPU-built Event input extension')
    value=dict(passed=True,torch=torch.__version__,source_sha256=sha_file(SOURCE),
        base_source_sha256=sha_file(BASE_SOURCE),extension=str(files[0]),extension_sha256=sha_file(files[0]),
        abi=_abi_headers(),cuda_initialized=False,at=now())
    atomic_json(directory/'build.json',value);return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_source();directory=Path(directory).resolve();value=read_json(directory/'build.json')
    artifact=Path(value['extension']).resolve()
    if (not value.get('passed') or value['torch']!=torch.__version__ or value['cuda_initialized'] is not False
            or value['source_sha256']!=sha_file(SOURCE) or value['base_source_sha256']!=sha_file(BASE_SOURCE)
            or artifact.parent!=directory or value['extension_sha256']!=sha_file(artifact)):
        raise ValueError('Input Event compiled source identity differs')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def _drained(ctx,pool):
    arena=ctx.arena
    actor=getattr(ctx,'last_gpu_actor',None)
    actor_done=(actor is None or (actor.closed and actor.error is None and not actor.worker.is_alive()))
    return (actor_done and not ctx.active and not pool.active and arena.request_id is None
            and not arena._live and pool.stream.query())


@contextmanager
def installed(ctx,enabled=True,*,module=None,directory=DEFAULT_BUILD):
    """Nest inside prefetch_direct_inputs.installed(), never inside a request.

    The one existing CPU actor calls prepare and consumes each CPU result before
    it calls prepare for its next packet. This is why one completion Event is
    safe to rerecord. Concurrent copier use still fails in the native mutex.
    On an unknown drain state the Event remains owned by copied[0] and the
    worker must exit; it is not destroyed/restored while it may still be live.
    """
    if not enabled:yield None;return
    from .cpu_background_actor import InputSlots
    from . import prefetch_direct_inputs as direct
    pool=ctx.background_pool
    if not isinstance(ctx.arena,direct.BorrowedArena) or not _drained(ctx,pool):
        raise RuntimeError('Install Event wait inside borrowed inputs between drained requests')
    if not pool.copied:raise ValueError('Existing copied Event capacity is empty')
    original_event=pool.copied[0]
    original_copier=getattr(pool,'_direct_input_copier',None)
    original_prepare,original_stats=InputSlots.prepare,InputSlots.stats
    native=module if module is not None else load(directory)
    completion=getattr(pool,'_input_event_completion',None)
    if completion is None:
        completion=ctx.torch.cuda.Event(blocking=True,enable_timing=False)
        # Retain pool ownership even if initial record/wait raises; a failed
        # initialization must terminate the worker rather than lose its Event.
        pool._input_event_completion=completion
        pool._input_event_completion_stream=pool.stream
        completion.record(pool.stream)
        completion.synchronize()  # One-time initialization outside request timing.
    elif getattr(pool,'_input_event_completion_stream',None) is not pool.stream:
        raise RuntimeError('Persistent input completion Event belongs to another P stream')
    handle=int(completion.cuda_event)
    if not handle:raise RuntimeError('Blocking completion Event has no initialized CUDA handle')
    pool.copied[0]=completion
    if hasattr(pool,'_direct_input_copier'):del pool._direct_input_copier
    borrowed=ctx.arena
    def factory(storage,path,stream,device):
        return native.Copier(storage,path,stream,device,handle)
    def prepare(current,packet):
        if current is not pool:raise RuntimeError('Foreign input pool in Event-wait scope')
        if current.copied[0] is not completion:raise RuntimeError('Input completion Event was replaced while installed')
        return direct.prepare(current,packet,arena=borrowed,factory=factory)
    def stats(current):
        result=original_stats(current)
        result.update(d2h_completion_wait='blocking_event',d2h_completion_events=1,
            d2h_new_tensor_payload_bytes=0,d2h_new_streams=0,d2h_real_cpu_ready_wait=True)
        return result
    InputSlots.prepare,InputSlots.stats=prepare,stats
    try:
        yield completion
    finally:
        # Restoring an uncompleted Event could drop its last owner while native
        # copy code still uses its handle. Keep pool ownership on this failure.
        if not _drained(ctx,pool):
            InputSlots.prepare,InputSlots.stats=original_prepare,original_stats
            raise RuntimeError('Input Event completion not fully drained; terminate worker')
        completion.synchronize()
        if pool.copied[0] is not completion:
            InputSlots.prepare,InputSlots.stats=original_prepare,original_stats
            raise RuntimeError('Input completion Event ownership changed; terminate worker')
        if hasattr(pool,'_direct_input_copier'):del pool._direct_input_copier
        if original_copier is not None:pool._direct_input_copier=original_copier
        pool.copied[0]=original_event
        InputSlots.prepare,InputSlots.stats=original_prepare,original_stats


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('build','verify'))
    parser.add_argument('--build-dir',type=Path,default=DEFAULT_BUILD);args=parser.parse_args()
    print(json.dumps(build(args.build_dir) if args.command=='build' else verify_source()))
