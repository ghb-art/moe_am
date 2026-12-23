"""Resume this study with prefix serialization and shared-observer control fixes."""
from pathlib import Path
import shutil


def main():
    from . import fifo_capacity as entry
    from .fifo_capacity_recovery import installed as prefix
    from .fifo_capacity_gpu_control import installed as shared_observer
    from .common import atomic_json,sha_file
    folder=entry.EXECUTION/'gpu_launch_recovery'
    names=('fifo_capacity_resume.py','fifo_capacity_gpu_control.py')
    sources={str(Path(__file__).with_name(n)):sha_file(Path(__file__).with_name(n)) for n in names}
    for name,s in sources.items():
        dest=folder/'source'/s/Path(name).name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copyfile(name,dest)
        assert sha_file(dest)==s
    atomic_json(folder/'operation.json',dict(sources=sources,
        scope='Use existing shared GPU observer during execution; track exact owned cgroup/PID identities without duplicate NVML polling. Final NVML release remains required.',
        numerical_sources_changed=False,platform_guard_unchanged=True))
    with shared_observer(evidence_path=folder/'control_observations.json'),prefix():
        entry.main()


if __name__=='__main__':main()
