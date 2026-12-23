"""Rolling cache arbiter with immutable native-Gate deadline snapshots."""
import time
from .rolling_arbiter import RollingArbiter


class LiveRollingArbiter(RollingArbiter):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.at_gate_events={}
        self.stale_watermarks={}
        self.gate_ns={}
        self.expected_cache_gate=set()

    def invalidate(self,step,target,version):
        if (self.closed or type(step) is not int or not 0<=step<self.max_steps
                or target not in self.targets or type(version) is not int or version<0):
            raise ValueError('Invalid rolling invalidation')
        key=(step,target)
        with self._producer_lock:
            self.invalidations[key]=max(version,self.invalidations.get(key,-1))
            self.stale_watermarks[key]=max(version,self.stale_watermarks.get(key,-1))

    def _ingest(self):
        super()._ingest()
        with self._producer_lock: watermarks=dict(self.stale_watermarks)
        for key,version in watermarks.items():
            record=self.events.get(key)
            if record is not None:
                record['invalidated']=record['version']<version
                if record['invalidated']:
                    for intent in tuple(self.pending):
                        if intent[:2]==key:
                            del self.pending[intent];self.cancelled+=1

    def pump(self,*,protected=()):
        """Linearize version invalidation with H2D submission on the owner."""
        self._check_owner();self._ingest()
        if self.inflight is not None:
            if not self.inflight.query():return
            self.inflight=None
        while self.pending:
            intent=min(self.pending,key=lambda x:(x[0],x[1],x[2]))
            step,target,expert=intent;key=(step,target);record=self.events.get(key)
            if key in self.closed_gates or record is None or self.pending[intent]!=record['version']:
                del self.pending[intent];self.cancelled+=1;continue
            cache_key=(target,expert);state=self._resident(self.cache,cache_key)
            if state!='missing':
                record['actions'][expert]='merged_'+state;del self.pending[intent];continue
            protected_keys=set(protected)
            protected_keys.update((target,value) for value in record['predicted_ids'])
            # Once this lock admits a copy, a concurrent invalidation observes
            # it as in-flight; only not-yet-submitted intents are cancelled.
            with self._producer_lock:
                if self.stale_watermarks.get(key,-1)>record['version']:
                    del self.pending[intent];self.cancelled+=1;continue
                started=self.cache.prefetch(cache_key,protected=tuple(sorted(protected_keys)))
            if not started:return
            slot=self.cache._by_key.get(cache_key)
            token=None if slot is None else getattr(slot,'transfer',None)
            if token is None or not callable(getattr(token,'query',None)):
                raise RuntimeError('Started prefetch lacks a transfer token')
            record['actions'][expert]='started';generation=getattr(slot,'generation',None)
            record.setdefault('started_generations',{})[expert]=generation
            self.origins[(cache_key,generation)]=(step,target,record['version'])
            del self.pending[intent];self.inflight=token;return

    def close_gate(self,step,layer):
        key=(step,layer)
        if key in self.expected_cache_gate:
            self._check_owner();self.expected_cache_gate.remove(key);return
        if layer in self.targets:self.gate_ns[(step,layer)]=time.perf_counter_ns()
        super().close_gate(step,layer)
        if layer not in self.targets:return
        value=self.events.get(key)
        if value is None or value.get('invalidated',False):
            self.at_gate_events[key]=None
        else:
            self.at_gate_events[key]={'predicted_ids':tuple(value['predicted_ids']),
                'version':value['version'],'cpu_ready_ns':value['cpu_ready_ns'],
                'native_gate_cpu_ns':value['native_gate_cpu_ns'],
                'states_at_gate':dict(value['at_gate'])}

    def close_early(self,step,layer):
        """Record the earliest Gate prehook; the cache hook acknowledges it."""
        key=(step,layer)
        if layer not in self.targets or key in self.expected_cache_gate:
            raise ValueError('Invalid early native Gate boundary')
        self.close_gate(step,layer)
        self.expected_cache_gate.add(key)

    def finish(self,*,expected_predictions=None):
        if self.expected_cache_gate:
            raise RuntimeError('A native Gate did not reach its cache hook')
        return super().finish(expected_predictions=expected_predictions)


class FixedLiveArbiter(LiveRollingArbiter):
    """Give the unchanged one-shot callback the same cache arbitration."""
    def submit(self,metadata,ids):
        return super().submit(dict(metadata,version=0),ids)
