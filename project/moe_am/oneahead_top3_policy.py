"""Score-ranked Top3 prefetch; keep all six forecast IDs and native routing.

Only the submission subset changes. Within that subset the existing expert-ID
order, demand priority, deadline and resident/inflight deduplication stay intact.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util, os
from .common import atomic_json, read_json, sha_file

NAME='moe_cpu_top3_v1'
BUILD=Path('/opt/moe/data/execution/deepseek_oneahead_top3_v1/native_build')
SOURCE=Path(__file__).with_name('oneahead_top3_kernel.cpp')


def build():
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    if torch.cuda.is_initialized():raise RuntimeError('CPU-only build required')
    BUILD.mkdir(parents=True,exist_ok=True);before=Path.cwd()
    try:
        os.chdir(BUILD)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(BUILD),'--build-temp',str(BUILD/'objects')])
    finally:os.chdir(before)
    paths=list(BUILD.glob(NAME+'*.so'))
    if len(paths)!=1:raise RuntimeError('Expected one CPU extension')
    atomic_json(BUILD/'build.json',dict(source=sha_file(SOURCE),artifact=str(paths[0]),sha256=sha_file(paths[0]),torch=torch.__version__))


def load():
    import torch
    r=read_json(BUILD/'build.json')
    if r['source']!=sha_file(SOURCE) or r['sha256']!=sha_file(r['artifact']) or r['torch']!=torch.__version__:
        raise RuntimeError('Ranked matcher identity changed')
    spec=importlib.util.spec_from_file_location(NAME,r['artifact'])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def ranked_history(ctx):
    # Same single history/key/value representation, only the final Top6 order
    # is score-ranked. The existing reference compares the unchanged Top6 set.
    from .cpu_klook_core import _ConfiguredModule
    ctx.cpu_history.native_module=_ConfiguredModule(load(),6)


@contextmanager
def limit_top3(enabled):
    from . import cpu_background_runtime as runtime
    base=runtime.BackgroundArbiter
    class Arbiter(base):
        def submit(self,metadata,ids):
            if len(ids)!=6 or len(set(ids))!=6:raise ValueError('Expected full ranked Top6')
            # The parent notifies the copy worker while holding this same RLock.
            # Keep it locked until the selection is fixed, eliminating a race.
            with self.condition:
                super().submit(metadata,ids)
                key=metadata['decode_step'],metadata['target_layer'];record=self.events[key]
                record['ranked_prediction_ids']=tuple(ids)
                record['prefetch_top_k']=3 if enabled else 6
                if enabled:
                    for expert in ids[3:]:
                        self.pending.pop((*key,expert),None)
                        record['actions'][expert]='not_top3'
    runtime.BackgroundArbiter=Arbiter
    try:yield
    finally:runtime.BackgroundArbiter=base
