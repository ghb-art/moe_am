"""Bounded, conservative native-lease footprints for causal cache holding.

No copy-opportunity value is inferred. A layer is eligible only after two
completed Tokens use the same native six experts in the same slots and slot
generations. Changed-but-cached native routes remain active. Runtime must
certify layer-scoped LRU/no cross-layer eviction, publish at the model root
before its begin packet, and drain the CPU consumer before request retirement.

Only primitive lease metadata and immutable HoldSnapshots are retained; no
cache, lease, Tensor, event, callback or model is kept. No event is queried.
"""
import sys
import threading

from .cpu_cache_hold import HoldSnapshot,TARGETS,_ids


class HoldBoard:
    def __init__(self,request_id,*,cache=None,layer_scoped_lru=False,
                 no_cross_layer_eviction=False,max_tokens=64):
        if not isinstance(request_id,str) or not request_id:
            raise ValueError('A board requires its actual request ID')
        if type(max_tokens) is not int or not 1<=max_tokens<=64:
            raise ValueError('Hold boards support at most64 real decode Tokens')
        self.request_id=request_id;self.max_tokens=max_tokens
        self._cache_identity=None if cache is None else id(cache)
        self.contract=(layer_scoped_lru is True and no_cross_layer_eviction is True
                       and self._cache_identity is not None)
        self._owner=threading.get_ident();self.retired=False
        self._step=-1;self._completed=False;self._previous_step=-1
        self._current={};self._previous={};self._stable=frozenset()
        self._snapshots=[None]*max_tokens;self._signature_slots=[None]*max_tokens
        self.completed_tokens=self.observed_batches=self.published_snapshots=0

    def _main(self):
        if self.retired or threading.get_ident()!=self._owner:
            raise RuntimeError('Native footprint updates belong to the active model owner')

    @staticmethod
    def _signature(target,fields):
        rows=[]
        for field in fields:
            if len(rows)>=6 or type(field) is not tuple or len(field)!=3:
                raise ValueError('Expected exactly six native lease metadata triples')
            key,index,generation=field
            if (type(key) is not tuple or len(key)!=2 or type(key[0]) is not int or key[0]!=target
                    or type(key[1]) is not int or not 0<=key[1]<64
                    or type(index) is not int or not 0<=index<1<<63
                    or type(generation) is not int or not 0<=generation<1<<63):
                raise ValueError('Invalid native lease key, physical slot or generation')
            rows.append((key,index,generation))
        if (len(rows)!=6 or len({row[0] for row in rows})!=6
                or len({row[1] for row in rows})!=6):
            raise ValueError('Native six experts must own six distinct physical leases')
        return tuple(sorted(rows,key=lambda row:row[0]))

    def observe(self,step,target,fields):
        """Observe one real batch; fields=(lease.key,_index,_generation).

        Caller filters the dense/first-MoE layer. Observation happens once per
        physical target2..26, never once per expert or speculative copy.
        """
        self._main()
        if (type(step) is not int or step!=self._step or self._completed
                or type(target) is not int or target not in TARGETS or target in self._current):
            raise ValueError('Duplicate, foreign or out-of-order native layer batch')
        signature=self._signature(target,fields)
        self._current[target]=signature;self.observed_batches+=1

    def complete_token(self,step):
        """Close a logically completed real forward, not a CUDA readiness probe."""
        self._main()
        if (type(step) is not int or step!=self._step or self._completed
                or set(self._current)!=set(TARGETS)):
            raise ValueError('All25 native target batches must be observed before completion')
        self._stable=frozenset(target for target in TARGETS
            if self._previous_step==step-1 and self._previous.get(target)==self._current[target])
        self._previous=self._current;self._previous_step=step
        self._current={};self._completed=True;self.completed_tokens+=1

    def begin_token(self,step):
        """Publish exactly once from prior completed truth, before begin packet."""
        self._main()
        if type(step) is not int or not 0<=step<self.max_tokens or step!=self._step+1:
            raise ValueError('Expected the next bounded real decode step')
        if step:
            if not self._completed:self.complete_token(self._step)
            if self._previous_step!=step-1:raise RuntimeError('Immediate prior native Token is missing')
            held=tuple((target,self._previous[target]) for target in sorted(self._stable)) if self.contract else ()
            snapshot=HoldSnapshot(self.request_id,step-1,
                tuple((target,tuple(row[0][1] for row in signature)) for target,signature in held))
            self._signature_slots[step]=held;self._snapshots[step]=snapshot
            self.published_snapshots+=1
        else:snapshot=None
        self._step=step;self._completed=False;self._current={}
        return snapshot

    def snapshot(self,step):
        """Read the fixed publication for this exact step, even if CPU lags."""
        if self.retired or type(step) is not int or not 0<=step<=self._step:
            raise ValueError('Hold snapshot is retired, unpublished or outside this request')
        value=self._snapshots[step]
        if step==0:
            if value is not None:raise RuntimeError('Decode0 cannot have prior native hold IDs')
        elif (not isinstance(value,HoldSnapshot) or value.request_id!=self.request_id or value.source_step!=step-1):
            raise ValueError('Foreign, future or stale native hold snapshot')
        return value

    def verify(self,step,target,ids,cache):
        """Fail closed on mapping changes under one existing metadata lock.

        This certifies unchanged mapped slot generations, not zero copy
        opportunity or a future true route. No Event.query, wait, GPU or cache
        mutation occurs. False delegates to the exact full CPU predictor.
        """
        if not self.contract or self.retired or id(cache)!=self._cache_identity:return False
        try:
            if type(target) is not int or target not in TARGETS:return False
            snapshot=self.snapshot(step)
            if snapshot is None:return False
            requested=_ids(ids);recorded=dict(snapshot.ids_by_layer).get(target)
            if requested!=recorded:return False
            signature=dict(self._signature_slots[step] or ()).get(target)
            if signature is None:return False
        except (IndexError,TypeError,ValueError,RuntimeError):return False
        lock=getattr(cache,'_metadata_lock',None)
        if lock is None:return False
        try:acquired=lock.acquire(False)
        except (AttributeError,TypeError):return False
        if acquired is not True:return False
        try:
            policy=getattr(cache,'cache_policy',None)
            if (type(policy) is not str or policy!='layer'
                    or getattr(cache,'closed',None) is not False
                    or getattr(cache,'poisoned',None) is not False
                    or getattr(cache,'_closing',None) is not False):return False
            by_key=getattr(cache,'_by_key',None);slots=getattr(cache,'_slots',None)
            busy=getattr(cache,'_busy_slots',None);starting=getattr(cache,'_starting',None)
            layers=getattr(cache,'_layer_slots',None)
            if (not isinstance(by_key,dict) or not isinstance(slots,(list,tuple))
                    or not isinstance(busy,dict) or not isinstance(starting,dict) or not isinstance(layers,dict)):
                return False
            partition=layers.get(target)
            if not isinstance(partition,(tuple,list)):return False
            for key,index,generation in signature:
                if not 0<=index<len(slots):return False
                slot=slots[index]
                slot_key=getattr(slot,'key',None)
                if (type(slot_key) is not tuple or len(slot_key)!=2
                        or any(type(value) is not int for value in slot_key)):
                    return False
                if (by_key.get(key) is not slot or slot_key!=key
                        or type(getattr(slot,'generation',None)) is not int or slot.generation!=generation
                        or id(slot) in busy or key in starting
                        or not any(member is slot for member in partition)):
                    return False
            return True
        finally:lock.release()

    def end_request(self):
        """Runtime must drain CPU users before dropping request-owned metadata."""
        self._main()
        if self._step>=0 and not self._completed:self.complete_token(self._step)
        self._retire()

    def abort(self):
        """Metadata-only cleanup after failed worker consumers have stopped."""
        self._main();self._retire()

    def _retire(self):
        self.retired=True;self._current={};self._previous={};self._stable=frozenset()
        self._snapshots=[];self._signature_slots=[];self._cache_identity=None

    def metadata(self):
        """Bounded owned-Python-object byte estimate; not RSS or a peak probe."""
        seen=set()
        def size(value):
            identity=id(value)
            if identity in seen:return 0
            seen.add(identity);total=sys.getsizeof(value)
            if isinstance(value,dict):total+=sum(size(k)+size(v) for k,v in value.items())
            elif isinstance(value,(list,tuple,frozenset)):total+=sum(size(v) for v in value)
            elif isinstance(value,HoldSnapshot):total+=size(vars(value))
            return total
        return dict(owned_python_bytes=sys.getsizeof(self)+size(vars(self)),
            max_tokens=self.max_tokens,monitored_layers=len(TARGETS),max_snapshot_layer_records=self.max_tokens*len(TARGETS),
            completed_tokens=self.completed_tokens,observed_batches=self.observed_batches,
            published_snapshots=self.published_snapshots,contract_asserted=self.contract,retired=self.retired,
            scope='Unique reachable request-owned Python metadata estimate; no cache/model/Tensor/Event references, not RSS/peak',
            rule='Same native6 set and identical slot generations in two completed Tokens; conservative subset, not O=0 equivalence')
