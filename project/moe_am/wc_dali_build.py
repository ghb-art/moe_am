"""Rebuild the two upstream DALI extensions without a GPU, in the pinned image."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import shutil

from .aligned_dali_source import COMMIT, HASHES
from .aligned_dali import CUDA, WORK
from .common import atomic_json, read_json, sha_file
from .spec import BASE_IMAGE

ROOT = Path('/opt/moe/data/execution/wc_author_v2/native') / COMMIT
SRC = 'ktransformers/ktransformers_ext/cuda/'
FILES = {
    'greedy_cuda/greedy.cpp': HASHES['greedy_cuda/greedy.cpp'],
    'greedy_cuda/greedy_kernel.cu': '467baecdcbf175d9acfc2942e410f84a9b283650fc074e54b0bf15eb7cabae18',
    SRC+'binding.cpp': '87a89da84c8960753a851fe2559b10ebfde224826eb2dd055795056cdcee6f15',
    SRC+'custom_gguf/dequant.cu': '2e7d0ccebe9ef042244bb580dea4591e6a280dcdf79b45b113813aecedd7250e',
    SRC+'custom_gguf/ops.h': 'abd111689af06a38919806812ea64919351635cbc073bb937c7cca6cfd1ebe51',
    SRC+'gptq_marlin/gptq_marlin.cu': '38ed776de79f0a1661d0fd35bcf743388102b19fb529427bbb39cfc986441520',
    SRC+'gptq_marlin/gptq_marlin.cuh': '0ce1b95bf71adc86c6d9d91d6c5f1f7f0e277f8c59c95a3882313259a85720fa',
    SRC+'gptq_marlin/gptq_marlin_dtypes.cuh': 'e45773cbd5c6cd87fa746f39febeaa5f5a649ef7444fdb3a20bf2f643c7af97e',
    SRC+'gptq_marlin/ops.h': 'ca57b47cdd9dad69dad061b6873c863101457fc71195dcfadec87dbdf534b22b',
}
EXTENSIONS = ('greedy_cuda', 'KTransformersOps')
GGML_SHA = '319bc6744f72483bce1a30a735af8d6aa1959f3aeb974de700ca371cf0b56db2'


CALIBRATION_SHA = 'c71985792d1791a6999fbb0e29922bbf1839898bba1368a19fabda190fa53674'


ATTENTION_SHA = '26fded4d46b27ce4ba27adc128de26b3712ffd331bc261fae736c1ca3d44aa30'


def calibration_source(*, prepare=False):
    return _source('dali/util/calibrate_res.py', CALIBRATION_SHA, prepare)


def attention_source(*, prepare=False):
    return _source('operators/attention.py', ATTENTION_SHA, prepare)


def _source(name, expected, prepare):
    path = ROOT.parents[1]/Path(name).name
    if not path.exists() and prepare:
        from urllib.request import urlopen
        url = f'https://raw.githubusercontent.com/weihai-98/DALI/{COMMIT}/ktransformers/{name}'
        with urlopen(url, timeout=30) as src:
            blob = src.read(1 << 20)
        from hashlib import sha256
        if sha256(blob).hexdigest() != expected:
            raise ValueError(f'Unexpected DALI source: {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as target:
            target.write(blob)
    if sha_file(path) != expected:
        raise ValueError(f'Changed DALI source: {name}')
    return path


def verify(root=ROOT):
    manifest = read_json(root/'build.json')
    expected = dict(commit=COMMIT, image=BASE_IMAGE, cuda_arch='8.9', sources=FILES,
                    binaries={m: sha_file(root/(m+'.so')) for m in EXTENSIONS})
    if manifest != expected:
        raise ValueError('DALI native extensions or toolchain changed')
    return expected


def install(work):
    for name, sha in FILES.items():
        if sha_file(work/'source'/name) != sha:
            raise ValueError('DALI build input mismatch: '+name)
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    if ROOT.exists():
        return verify()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        target = Path(tmp)/'native'
        target.mkdir()
        for name in EXTENSIONS:
            shutil.copyfile(work/'kernel'/name/(name+'.so'),target/(name+'.so'))
        atomic_json(target/'build.json',dict(commit=COMMIT, image=BASE_IMAGE, cuda_arch='8.9', sources=FILES,
                                               binaries={m:sha_file(target/(m+'.so')) for m in EXTENSIONS}))
        verify(target)
        target.rename(ROOT)
    return verify()


def build():
    from urllib.request import urlopen
    calibration_source(prepare=True)
    attention_source(prepare=True)
    if ROOT.is_dir():
        return verify()
    compiler = Path('/dev/shm/moe_inf_a306c25_1127/compiler/nvidia/cu13')
    with TemporaryDirectory(dir='/dev/shm') as tmp:
        root = Path(tmp)
        for name, sha in FILES.items():
            path = root/'source'/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with urlopen('https://raw.githubusercontent.com/weihai-98/DALI/'+COMMIT+'/'+name,timeout=30) as r:
                path.write_bytes(r.read(1<<20))
            if sha_file(path)!=sha:
                raise ValueError('DALI download mismatch: '+name)
        (root/'lib').mkdir()
        (root/'lib/libcudart.so').symlink_to(CUDA+'/lib/libcudart.so.13')
        # Keep the build outside the immutable legacy kernel directory.
        shutil.copyfile(WORK/'build-cuda.py',root/'build.py')
        if sha_file(root/'build.py') != '6f91ab31bc3afb5b30245c8e2741800bed5c24187435b261d46eaee48c402cce':
            raise ValueError('Unexpected DALI build recipe')
        cmd=['docker','run','--rm','--network','none','--cpus','2','--memory','5g','--memory-swap','5g',
             '--read-only','--tmpfs','/tmp:rw,exec,nosuid,nodev,size=1100m','-e','HOME=/tmp',
             '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1',
             '-e','MAX_JOBS=1','-e','TORCH_CUDA_ARCH_LIST=8.9','-e','PYTHONDONTWRITEBYTECODE=1',
             '-e','CUDA_HOME='+CUDA,'-e','LD_LIBRARY_PATH='+CUDA+'/lib:/usr/local/lib/python3.12/site-packages/torch/lib']
        for sub in ('bin','nvvm','include/crt','include/cccl'):
            cmd+=['-v',f'{compiler/sub}:{CUDA}/{sub}:ro']
        subprocess.run([*cmd,'-v',str(root)+':/prep','-w','/prep',BASE_IMAGE,
                        'nice','-n','15','python','/prep/build.py'],check=True)
        return install(root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('build','verify'))
    print(build() if parser.parse_args().action=='build' else verify())
