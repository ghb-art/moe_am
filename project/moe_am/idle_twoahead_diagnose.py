"""Independent real-demand observations for the WildChat idle two-layer diagnostic.

Only the diagnostic workers install these nonblocking probes. Copy IDs count all
physical submissions, including prefill and demand, just like the transport.
The CPU consumer's readiness check is immediately after protecting the native
batch and before requesting its first lease. Priorities and leases are untouched.
"""
from collections import defaultdict
from bisect import bisect_left
from contextlib import contextmanager, ExitStack
from time import perf_counter_ns
from unittest.mock import patch


def _require(ok, why):
    if not ok:
        raise ValueError(why)


class DemandObserver:
    def __init__(self, ctx, rid, labels, arm):
        _require(arm in ('B', 'D'), 'Detailed observations require a B or D request')
        self.ctx, self.rid, self.labels, self.arm = ctx, rid, labels, arm
        self.rows = {}
        self.submissions = []
        self.latest = {}
        self.prefetch_by_target = defaultdict(list)
        self.last_prefetch = None
        self.ordinary_arrivals = []
        self.gate_scans = self.waits = None

    def _register(self, token):
        # TimedTransferToken construction is serialized by the request's shared
        # submission lock. A slot becomes visible under the cache metadata lock
        # after the transfer has been registered.
        record = token.record
        i = len(self.submissions)
        self.submissions.append((record, token.end, None))
        key = record['layer'], record['expert']
        self.latest[key] = i
        if record['kind'] == 'prefetch' and record['phase'] == 'decode':
            req = self.ctx.sink._bound()
            origin = req.arbiter._admitted
            _require(origin is not None and tuple(origin[1:])==key, 'Missing immutable physical prefetch origin')
            with req.cache._metadata_lock:
                reservation = req.cache._starting.get(key)
                _require(reservation is not None, 'Physical transfer has no reserved destination')
                victim = reservation.slot.key
            # Only the borrowed CUDA end event survives to request drain. None of
            # the source tensors, leases or physical slot objects is retained.
            self.submissions[i] = (record, token.end, victim)
            self.prefetch_by_target[origin[:2]].append(i)
            self.last_prefetch = i

    def native(self, cache, keys, step):
        from paper80_gate_readiness import inspect_expert
        from .top4_readiness_probe import _query
        layer = keys[0][0]
        native = {e for l,e in keys if l == layer}
        _require(len(native)==6 and len(keys)==6 and
                 native=={int(e) for e in self.labels[step][layer-1]} and
                 (step,layer) not in self.rows, 'Native checkpoint differs from reference labels')
        with cache._metadata_lock:
            begin = perf_counter_ns()
            states = {e: inspect_expert(cache,layer,e,_query) for e in native}
            copied = {}
            for i in tuple(self.prefetch_by_target.get((step,layer), ())):
                record, end_event, _ = self.submissions[i]
                e = record['expert']
                slot = cache._by_key.get((layer,e))
                stable = (slot is not None and (layer,e) not in cache._starting and
                          id(slot) not in cache._busy_slots)
                copied[i] = (_query(end_event)[0], bool(stable), self.latest.get((layer,e)),
                             slot.generation if stable else None,
                             (layer,e) in cache._starting or (slot is not None and id(slot) in cache._busy_slots))
            pending = self.last_prefetch
            pending_state = _query(self.submissions[pending][1])[0] if pending is not None else True
            end = perf_counter_ns()
        self.rows[step,layer] = (states,copied,pending,pending_state,begin,end)

    @staticmethod
    def status(snapshot, generation, i):
        if snapshot is None:
            return 'unknown'
        done, stable, latest, current_generation, changing = snapshot
        if done is False:
            return 'inflight'
        if done is None or changing:
            return 'unknown'
        if stable and latest==i and current_generation==generation:
            return 'ready'
        return 'lost'

    def resolve(self,result,hints_summary=None):
        from .cache_followup_live import summarize_diagnostic
        steps=result['decode_steps']
        _require(set(self.rows)=={(t,l) for t in range(steps) for l in range(1,27)},
                 'Incomplete native-ID checkpoint coverage')
        transfers=result['transfers']
        _require(len(self.submissions)==len(transfers) and
                 all(item[0]==record for item,record in zip(self.submissions,transfers)),
                 'Diagnostic transfer IDs differ from the physical stream')
        issued = (hints_summary or {}).get('hints',[])
        events = {int(h['copy_id']):h for h in issued if h.get('action')=='started'}
        extra_count=(hints_summary or {}).get('counts',{}).get('started',0)
        _require(len(events)==extra_count and (self.arm=='D' or not events),
                 'Missing or repeated physical two-layer copy')
        _require(len(self.ordinary_arrivals)==steps*25 and
                 len({(s,l) for s,l,_,_ in self.ordinary_arrivals})==steps*25,
                 'Missing scored ordinary forecast publication at diagnostic checkpoint')
        results=summarize_diagnostic(self.gate_scans,self.waits,steps)
        native_times=defaultdict(list)
        for (_,layer),(states,_,_,_,begin,_) in self.rows.items():
            for expert,state in states.items():
                native_times[layer,expert].append((begin,state))
        columns=('id_checks','id_ready','id_copy_pending','id_missing_or_reserved','id_unknown','id_all6_ready',
                 'two_issued','two_ready','two_inflight','two_lost','two_unknown','two_selected',
                 'two_selected_ready','two_not_selected','missing_native_batches_while_two_pending',
                 'missing_native_batches_with_unknown_two_completion','two_displaced',
                 'two_displaced_key_demand_later','two_displaced_key_missing_at_next_demand',
                 'two_no_destination_victim','two_late_at_checkpoint',
                 'normal_offers_while_two_pending','normal_offers_with_unknown_two_completion',
                 'native_batches_while_two_pending')
        for row in results.values():
            row.update(dict.fromkeys(columns,0))
        for _,layer,pending,done in self.ordinary_arrivals:
            if pending in events:
                if done is False:
                    results[layer]['normal_offers_while_two_pending']+=1
                elif done is None:
                    results[layer]['normal_offers_with_unknown_two_completion']+=1
        for (step,layer),(states,_,pending,done,_,_) in self.rows.items():
            row=results[layer]
            row['id_checks']+=1
            for state in states.values():
                row['id_'+state]+=1
            row['id_all6_ready']+=all(v=='ready' for v in states.values())
            if done is False and pending in events:
                row['native_batches_while_two_pending']+=1
            if 'missing_or_reserved' in states.values() and pending in events:
                if done is False:
                    row['missing_native_batches_while_two_pending']+=1
                elif done is None:
                    row['missing_native_batches_with_unknown_two_completion']+=1
        for i,hint in events.items():
            step,layer,e=hint['step'],hint['target'],hint['expert']
            _require(0<=i<len(transfers) and (step,layer) in self.rows, 'Foreign two-layer transfer')
            record=transfers[i]
            _require((record['phase'],record['kind'],record['layer'],record['expert'])==
                     ('decode','prefetch',layer,e) and record['submit_ns']==hint['submit_ns'],
                     'Two-layer issue physical identity mismatch')
            states,copies,_,_,_,check_end=self.rows[step,layer]
            status=self.status(copies.get(i),hint['generation'],i)
            if i not in copies and record['submit_ns']>=check_end:
                status='late_at_checkpoint'
            row=results[layer]
            victim=self.submissions[i][2]
            if victim is None:
                row['two_no_destination_victim']+=1
            else:
                row['two_displaced']+=1
                accesses=native_times[victim]
                idx=bisect_left(accesses,(hint['submitted_ns'],''))
                if idx<len(accesses):
                    row['two_displaced_key_demand_later']+=1
                    row['two_displaced_key_missing_at_next_demand']+=accesses[idx][1]=='missing_or_reserved'
            row['two_issued']+=1
            row['two_'+status]+=1
            row['two_selected' if e in states else 'two_not_selected']+=1
            row['two_selected_ready']+=e in states and status=='ready'
        # Follow displaced keys only through this request's remaining native
        # demands. A later request can still use an evicted key in this warm stream.
        for row in results.values():
            row['attributable_demand_wait_ms']=None
        return results


@contextmanager
def capture(ctx, rid, labels, *, arm):
    from . import cpu_background_runtime
    from .cache_followup_live import gate_diagnostic
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .top4_readiness_probe import _query
    from .local_prefetch_13g_pinned import TimedTransferToken
    from .local_prefetch_13g_runtime import _step

    obs=DemandObserver(ctx,rid,labels,arm)
    with ExitStack() as stack:
        obs.gate_scans,obs.waits=stack.enter_context(gate_diagnostic(ctx,labels,local=True))
        arbiter_class=cpu_background_runtime.BackgroundArbiter
        original_submit=arbiter_class.submit

        def ordinary(arbiter,metadata,ids):
            copy=obs.last_prefetch
            done=_query(obs.submissions[copy][1])[0] if copy is not None else True
            obs.ordinary_arrivals.append((metadata['decode_step'],metadata['target_layer'],copy,done))
            return original_submit(arbiter,metadata,ids)

        stack.enter_context(patch.object(arbiter_class,'submit',ordinary))
        init=TimedTransferToken.__init__
        begin=ConcurrentExpertSlotCache.begin_demand

        def token_init(token,*args,**kw):
            init(token,*args,**kw)
            obs._register(token)

        def protected(cache,keys):
            begin(cache,keys)
            step=_step(ctx.sink._bound().observer)
            if step is not None:
                obs.native(cache,keys,step)

        stack.enter_context(patch.object(TimedTransferToken,'__init__',token_init))
        stack.enter_context(patch.object(ConcurrentExpertSlotCache,'begin_demand',protected))
        yield obs
