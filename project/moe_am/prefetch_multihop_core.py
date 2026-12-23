"""CPU-only local retrieval chains with genuine one-to-four-layer sources.

The existing Resident/FirstLayer histories, matching, values, BF16 additions
and final gamma router are reused. Only real source queries publish online
keys. Pure forecast helpers never publish keys or reveal later true branches.
No model, extension, Tensor store or experiment is constructed on import.
"""
from .twoahead_resident_core import ResidentHistory, ResidentRequest, first_hop


def source_for(target, max_lead):
    if type(target) is not int or not 2 <= target <= 26:
        raise ValueError('Expected physical target2..26')
    if type(max_lead) is not int or not 1 <= max_lead <= 4:
        raise ValueError('Expected maximum lookahead1..4')
    return max(0, target-max_lead)


def targets_at_source(source, max_lead):
    source_for(2, max_lead)
    if type(source) is not int or not 0 <= source <= 25:
        raise ValueError('Expected a real source0..25')
    if source == 0:
        return tuple(range(2, max_lead+1))
    target = source+max_lead
    return (target,) if target <= 26 else ()


def _first_pair(request, z, query_a, query_e):
    """Pure source0 counterpart of frozen first_hop (same matcher/math/ties)."""
    import torch
    first = request.first_layer
    matched = first.native.match(1, query_a, query_e, first.step)
    reason = next(('zero_query' if matched.zero[i] else 'nonfinite_query'
                   for i in (0,1) if not matched.valid[i]), None)
    best = None
    if reason is None:
        for area, winner in zip(('offline','online'), matched.winners):
            if winner.index < 0:
                continue
            coordinate = (first.history.base.coordinates[winner.index] if area == 'offline'
                          else (first.ref['id'],winner.index))
            row = float(winner.score), coordinate, area
            if best is None or row[0] > best[0] or (row[0] == best[0] and row[1] < best[1]):
                best = row
    raw = int(first.allowed.sum())+max(0,first.step-1)
    if reason is None and best is None:
        reason = 'no_history' if not raw else 'no_valid_candidate'
    candidate = m = a = None
    state = z
    if best is not None:
        rid,u = best[1]
        candidate = dict(request_id=rid,decode_step=u)
        if best[2] == 'offline':
            record = first.history.base.records[rid]
            m,a = record['ffn'][u,0],record['a'][u,1]
        else:
            m,a = first.completed[u]['m0'],first.completed[u]['a1']
        state = (z+m)+a
        if not bool(torch.isfinite(state).all()):
            state = z
            reason,candidate,best,m,a = 'nonfinite_composed_state',None,None,None,None
    return dict(state=state,candidate=candidate,fallback_reason=reason,
                raw_candidates=raw,valid_candidates=matched.valid_candidates,
                score=None if best is None else best[0]),m,a


def _row(layer, result, *, matched=True):
    return dict(layer=layer,candidate=result['candidate'],
                fallback_reason=result['fallback_reason'],
                raw_candidates=result['raw_candidates'],
                valid_candidates=result['valid_candidates'],score=result['score'],
                matched=matched)


def _decorate(result, target, source, path, *, audit, states, failed_hop=None):
    middle = path[-2] if len(path) >= 2 else None
    result.update(target_layer=target,source_layer=source,distance=target-source,
                  intermediate_candidate=None if middle is None else middle['candidate'],
                  intermediate_fallback_reason=None if middle is None else middle['fallback_reason'],
                  hop_records=tuple(dict(row) for row in path),failed_hop=failed_hop)
    if audit:
        result['intermediate_states'] = tuple(states[:-1])
        if target-source == 2 and states:
            result['intermediate_state'] = states[0]
    return result


def forecast_chain(request, source, z, query_a, query_m, targets, *,
                   audit=False, publish_real=False):
    """Yield requested targets along one deterministic prefix, in layer order.

    With ``publish_real=False`` this is a stateless lookup/composition API:
    current true history, predicted masks and online rows are not changed.
    ``publish_real=True`` is reserved for advance(), whose first query is the
    actual newly revealed source. No estimated query is ever published.
    Only delivered target layers call Gate; source0 never calls Gate1.
    """
    targets = tuple(targets)
    if (type(source) is not int or source < 0 or not targets
            or targets != tuple(sorted(set(targets)))
            or any(type(t) is not int or not 2 <= t <= 26 or not source < t <= source+4
                   for t in targets)
            or request.inner.step is None):
        raise ValueError('Invalid causal local-retrieval chain')
    if source == 0 and request.first_layer.step != request.inner.step:
        raise ValueError('First-layer and normal queries crossed token epochs')
    for value in (z,query_a,query_m):
        request.inner._cpu_vector(value)
    if publish_real:
        if source == 0:
            current = request.first_layer.current
            if query_a is not current.get('a0') or query_m is not current.get('e'):
                raise ValueError('Only real source0 queries may publish keys')
        elif (query_a is not request.inner.current.get(('a',source))
              or query_m is not request.inner.current.get(('ffn',source-1))):
            raise ValueError('Only real source queries may publish keys')
    last = targets[-1]
    path,states = [],[]
    current,qa,qm = z,query_a,query_m
    failed = None
    for layer in range(source+1,last+1):
        if failed is None:
            if layer == 1:
                value,m,a = (first_hop(request.first_layer,current) if publish_real
                             else _first_pair(request,current,qa,qm))
            else:
                value,m,a = request.inner.match_pair(layer,current,qa,qm,
                    route=layer in targets,
                    publish_real=publish_real and layer == source+1)
            path.append(_row(layer,value))
            states.append(value['state'])
            current = value['state']
            if m is None or a is None:
                failed = layer
            else:
                qa,qm = a,m
            if layer in targets:
                # A failing final match already routes its own unchanged
                # prefix, exactly as the original one/two-layer implementation.
                yield _decorate(value,layer,source,path,audit=audit,states=states,
                                failed_hop=None if failed is None else failed-source)
                continue
        if failed is not None and layer in targets:
            state,ids,_ = request.inner.native.route(layer,current,current,current,False)
            # Preserve frozen D2's public fallback reason exactly. Deeper
            # chains explicitly identify the failing intermediate hop.
            why = path[-1]['fallback_reason']
            reason = ('first_hop_'+str(why) if layer-source == 2 and failed == source+1
                      else 'hop_'+str(failed-source)+'_'+str(why))
            value = dict(state=state,ids=ids.tolist(),candidate=None,
                         fallback_reason=reason,raw_candidates=path[-1]['raw_candidates'],
                         valid_candidates=0,score=None)
            fallback_path = path+[_row(layer,value,matched=False)]
            yield _decorate(value,layer,source,fallback_path,audit=audit,
                            states=states+[state],failed_hop=failed-source)


def forecast(request, target, source, z, query_a, query_m, *, audit=False):
    """One target with no history publication or future true-state access."""
    return next(forecast_chain(request,source,z,query_a,query_m,(target,),audit=audit))


class MultiHopHistory(ResidentHistory):
    def __init__(self, base, first, *, max_lead=3):
        source_for(2,max_lead)
        if first.base is not base:
            raise ValueError('First-layer and normal histories must share one base')
        super().__init__(base,first)
        self.max_lead = max_lead

    def for_request(self, record, **kwargs):
        # D1 retains the existing KLookOneAheadRequest interface and semantics.
        if self.max_lead == 1:
            return self.base.for_request(record,**kwargs)
        return MultiHopRequest(self,record,**kwargs)


class MultiHopRequest(ResidentRequest):
    def __init__(self, history, record, *, audit=False):
        super().__init__(history,record,audit=audit)
        self.max_lead = history.max_lead
        self.delivered = set()
        self._chain_open = self._chain_incomplete = False

    def begin_token(self, step):
        if self._chain_open or self._chain_incomplete:
            raise ValueError('Previous prediction chain did not drain')
        super().begin_token(step)
        self.delivered.clear()

    def advance(self, packet, z):
        """Consume one real source packet; exhaust before the next packet.

        Packet1/source0 yields target2..D from one prefix. Other packets yield
        source+D if in range, or only maintain their actual query keys.
        """
        if (self._chain_open or self._chain_incomplete or packet != self.next_packet
                or type(packet) is not int or not 1 <= packet <= 26):
            raise ValueError('Missing, incomplete or out-of-order real source packet')
        source = packet-1
        self.inner._cpu_vector(z)
        if source == 0:
            current = self.first_layer.current
            if not {'a0','e'} <= current.keys():
                raise ValueError('Source0 requires real a0 and embedding')
            qa,qm = current['a0'],current['e']
        else:
            current = self.inner.current
            if not {('a',source),('ffn',source-1)} <= current.keys():
                raise ValueError('Missing actual source query')
            qa,qm = current['a',source],current['ffn',source-1]
        targets = targets_at_source(source,self.max_lead)
        self.next_packet += 1
        self._chain_open = True
        completed = False
        try:
            if targets:
                for value in forecast_chain(self,source,z,qa,qm,targets,
                                            audit=self.audit,publish_real=True):
                    target = value['target_layer']
                    if target in self.delivered:
                        raise ValueError('Duplicate target forecast')
                    self.delivered.add(target)
                    value['max_lead'] = self.max_lead
                    yield value
            else:
                matched = self.inner.native.match(packet,qa,qm,self.inner.step)
                self.inner._publish_real_keys(packet,matched)
            completed = True
        finally:
            self._chain_open = False
            if not completed:
                self._chain_incomplete = True

    def finish_token(self):
        if (self._chain_open or self._chain_incomplete
                or self.delivered != set(range(2,27))):
            raise ValueError('Cannot commit an incomplete local forecast token')
        return super().finish_token()
