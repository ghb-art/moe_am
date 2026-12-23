"""Read the existing fresh platform GPU lease without another NVML command."""
import time

from .common import BusinessBusy,read_json


def gpu_snapshot(path,*,clock=time.time,max_age=6.0):
    state=read_json(path);now=clock()
    if (not state.get('idle') or state.get('error') or now>state.get('expires_at',0)
            or not isinstance(state.get('time'),(int,float)) or now-state['time']>max_age
            or now<state['time']-1):
        raise BusinessBusy('Shared platform GPU observation is unavailable or stale')
    gpu=state.get('gpu');visibility=state.get('platform_gpu_visibility')
    if (not isinstance(gpu,dict) or type(gpu.get('total_bytes')) is not int
            or type(gpu.get('free_bytes')) is not int or not 0<=gpu['free_bytes']<=gpu['total_bytes']
            or not isinstance(visibility,dict) or visibility.get('passed') is not True
            or not isinstance(visibility.get('host_gpu_uuid'),str)
            or not visibility['host_gpu_uuid'].startswith('GPU-')
            or type(visibility.get('age_seconds')) not in (int,float)
            or visibility['age_seconds']>visibility.get('max_age_seconds',45)):
        raise RuntimeError('Shared GPU memory or device identity is unknown')
    return {'uuid':visibility['host_gpu_uuid'],'total_bytes':gpu['total_bytes'],
            'free_bytes':gpu['free_bytes'],'used_bytes':gpu['total_bytes']-gpu['free_bytes'],
            'memory_granularity_bytes':1<<20,'source':'platform_gpu_lease',
            'source_observed_at':state['time']}


class NoExtraProcessPoll:
    """Compatibility callable; per-process memory is explicitly unmeasured."""
    def __init__(self,*_args,**_kwargs):self.samples=[]
    def __call__(self):return []
