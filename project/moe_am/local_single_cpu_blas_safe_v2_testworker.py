"""Build and test the cached native prototype inside the guarded CPU image."""
import os
from pathlib import Path
import subprocess
import sys
from .common import atomic_json,sha_file

ROOT=Path('/opt/moe/data/execution/local_single_cpu_blas_safe_v2/tests/build')
SOURCE=Path('/opt/moe/project/moe_am/native/local_single_cpu_blas_cached.cpp')
DEPENDENCY=Path('/opt/moe/project/moe_am/native/local_single_cpu_blas_search.cpp')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    output=ROOT/'libmoe_cpu_blas_cached.so'
    if output.exists() or output.is_symlink():raise ValueError('Build output already exists')
    before={str(p):sha_file(p) for p in (SOURCE,DEPENDENCY)}
    flags=['-std=c++17','-O2','-fPIC','-shared','-fno-fast-math','-ffp-contract=off']
    compiler=os.environ.get('CXX','c++')
    subprocess.run([compiler,*flags,str(SOURCE),'-o',str(output),'-ldl'],check=True)
    if before!={str(p):sha_file(p) for p in (SOURCE,DEPENDENCY)}:raise ValueError('Sources changed during build')
    atomic_json(ROOT/'build.json',{'source_sha256':before,'library':str(output),
        'library_sha256':sha_file(output),'flags':flags,
        'compiler':subprocess.run([compiler,'--version'],check=True,capture_output=True,text=True).stdout.splitlines()[0]})
    env=dict(os.environ,MOE_AM_CACHED_LIBRARY=str(output))
    sys.exit(subprocess.call([sys.executable,'-m','unittest','tests.test_local_single_cpu_blas_safe_v2','-v'],env=env))


if __name__=='__main__':main()
