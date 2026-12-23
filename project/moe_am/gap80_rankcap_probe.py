"""Audit physical sixth-ranked copies and the immediately preceding layer's demand.

Only invoked on the separate instrumented runs. CUDA start/end are the original
transport's stream brackets; GPU/host comparisons use the old probe's bounds.
"""
from collections import Counter, defaultdict

from .gap80_stall_probe import capture as host_probe
from .gap80_windows import union_duration

EVENT_FIELDS = ('step', 'layer', 'rank6_expert', 'rank6_selected', 'rank6_missing_at_inspect',
                'rank6_prefetch_copy', 'rank6_demand_copy', 'prefetch_rank_mask', 'id_ready_ns',
                'deadline_ns', 'first_prefetch_copy', 'first_prefetch_submit_entry_ns',
                'first_prefetch_submit_return_ns', 'first_start_lo_ns', 'first_start_hi_ns',
                'prev_demand_count', 'prev_outstanding_min', 'prev_outstanding_max',
                'prev_host_batch_start_ns', 'prev_host_batch_end_ns',
                'prev_demand_rejected_before_first', 'prev_fifo_overlap_lo_ns',
                'prev_fifo_overlap_hi_ns', 'prev_rank6_fifo_overlap_lo_ns',
                'prev_rank6_fifo_overlap_hi_ns')


def _need(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def _bounded(copy):
    return all(type(copy[k]) is int for k in ('start_lo_ns', 'start_hi_ns', 'end_lo_ns', 'end_hi_ns'))


def outstanding(copies, when):
    """Lower and upper counts for copies already enqueued but unfinished at a CPU timestamp."""
    low = high = 0
    for c in copies:
        if not _bounded(c):
            high += int(c['submit_ns'] <= when)
            continue
        earliest = min(c['start_lo_ns'], c['submit_ns'])
        latest = min(c['start_hi_ns'], c['submitted_ns'])
        low += int(latest <= when < c['end_lo_ns'])
        high += int(earliest <= when < c['end_hi_ns'])
    return low, high


def fifo_overlap(first, previous):
    """Outstanding predecessor demand actually on the stream after this enqueue returns.

    Count only earlier physical sequence numbers. An occupied stream event interval
    can include enqueue/launch overhead. No possible overlap with a later-enqueued
    demand is credited and an unavailable clock remains unknown.
    """
    if first is None:
        return None, None
    before = [c for c in previous if c['copy_id'] < first['copy_id']]
    if not before:
        return 0, 0
    if not _bounded(first) or any(not _bounded(c) for c in before):
        return None, None
    submitted = first['submitted_ns']
    lower = union_duration([(max(submitted,c['start_hi_ns']),min(first['start_lo_ns'],c['end_lo_ns']))
                            for c in before])
    upper = union_duration([(max(submitted,c['start_lo_ns']),min(first['start_hi_ns'],c['end_hi_ns']))
                            for c in before])
    _need(0<=lower<=upper<=max(0,first['start_hi_ns']-submitted), 'Invalid calibrated overlap')
    return lower, upper


def analyze(trace, rank_cap, reasons=None):
    """Return JSON-safe per-request summary plus compact rows, organized by (decode, layer)."""
    _need(rank_cap in (5,6),'Only the fixed Top-5 and Top-6 policies are compared')
    copies = trace['copies']
    _need(all(c['copy_id']==i for i,c in enumerate(copies)),'Physical copy IDs out of FIFO order')
    demands, prefs = defaultdict(list), defaultdict(list)
    for c in copies:
        if c['kind']=='prefetch':
            prefs[c['origin_step'],c['origin_layer']].append(c)
        elif c['phase']=='decode':
            _need(c['kind']=='demand','Unexpected expert copy kind')
            demands[c['step'],c['layer']].append(c)
    batches = {(d['step'],d['layer']):d for d in trace['demands']}
    forecasts = {(p['step'],p['layer']):p for p in trace['forecasts']}
    _need(len(forecasts)==trace['decode_steps']*25 and len(batches)==trace['decode_steps']*26,
          'Incomplete target coordinates')
    reasons_for = defaultdict(list)
    reason_counts = Counter()
    observed = reasons is not None
    if observed:
        _need(reasons['scheduler_complete'] and not reasons['scheduler_dropped'],
              'Incomplete host scheduler observations')
        for event in reasons['events']:
            start,end,_,kind,step,layer,expert,detail,_ = event
            if kind=='cache_admission':
                _need((step,layer) in forecasts, 'Host admission has no corresponding prediction')
                reason_counts[detail]+=1
                reasons_for[step,layer].append((start,end,expert,detail))
        _need(reason_counts['issued']==sum(map(len,prefs.values())),
              'Successful host admissions differ from actual experts transferred')

    levels = defaultdict(Counter)
    rows = []
    for (step,layer), forecast in sorted(forecasts.items()):
        out = levels[layer]
        out['target_events'] += 1
        ranked = forecast['ranked_ids']
        _need(len(ranked)==len(set(ranked))==6, 'Original scored Top-6 missing')
        sixth = ranked[5]
        ids_ready, cutoff = forecast['ready_ns'],forecast['cutoff_ns']
        _need(type(ids_ready) is int and type(cutoff) is int,'Required host timestamp unavailable')
        selected = sixth in batches[step,layer]['ids']
        missing = forecast['missing_ids']
        missing6 = None if missing is None else int(sixth in missing)
        local = prefs[step,layer]
        physical_by_expert = {c['expert']:c for c in local}
        _need(len(physical_by_expert)==len(local) and set(physical_by_expert)<=set(ranked[:rank_cap]),
              'Repeated, excluded, or ineligible speculative expert transfer')
        ranks = [ranked.index(c['expert'])+1 for c in local]
        rankmask = sum(1<<(r-1) for r in ranks)
        for rank in ranks:
            out[f'prefetch_rank{rank}_copies'] += 1
        out['targets_five_or_more_physical_prefetches'] += len(local)>=5
        out['targets_six_physical_prefetches'] += len(local)==6
        first = local[0] if local else None
        pref6 = physical_by_expert.get(sixth)
        demand_lookup = {c['expert']:c for c in demands[step,layer]}
        _need(len(demand_lookup)==len(demands[step,layer]) and set(demand_lookup)<=set(batches[step,layer]['ids']),
              'Duplicate or non-native physical demand')
        d6 = demand_lookup.get(sixth)
        out['rank6_selected'] += selected
        out['rank6_ingest_unknown'] += missing6 is None
        out['rank6_missing_at_inspect'] += missing6==1
        out['rank6_prefetch_selected'] += selected and pref6 is not None
        out['rank6_demand'] += d6 is not None
        out['rank6_selected_no_physical_demand'] += selected and d6 is None
        out['prediction_before_cutoff'] += ids_ready<cutoff
        out['first_prefetch_issued'] += first is not None

        prev = demands[step,layer-1]
        prev_batch = batches[step,layer-1]
        lo, hi = outstanding(prev, ids_ready)
        out['previous_demand_copies'] += len(prev)
        out['previous_outstanding_at_ready_yes'] += lo>0
        out['previous_outstanding_at_ready_unknown'] += lo==0 and hi>0
        out['previous_outstanding_at_ready_no'] += hi==0
        out['previous_outstanding_copies_min_sum'] += lo
        out['previous_outstanding_copies_max_sum'] += hi
        end_host = min(cutoff, first['submit_ns']) if first else cutoff
        bstart, bend = prev_batch['ready_ns'], prev_batch['submitted_ns']
        host_lo, host_hi = max(ids_ready,bstart), min(end_host,bend)
        host_overlap=max(0,host_hi-host_lo)
        out['previous_submit_phase_overlaps_before_issue'] += host_overlap>0
        out['previous_submit_phase_overlap_ns_sum'] += host_overlap
        admissions = reasons_for[step,layer]
        # The timestamp of the predicate evaluation is bracketed by this call.
        # Require the whole rejected call to lie in the previous layer's batch
        # interval before naming that batch as the co-occurring demand.
        attributed = sum(detail in ('demand_waiter','demand_unsubmitted') and
                         host_lo<=start<=end<=host_hi for start,end,_,detail in admissions)
        out['host_probe_observed_targets'] += observed
        out['previous_demand_priority_refused_calls'] += attributed
        out['previous_demand_priority_refused_targets'] += attributed>0
        if first:
            before = [c for c in prev if c['copy_id']<first['copy_id']]
            out['first_with_earlier_prev_demand_enqueued'] += bool(before)
            out['prev_demand_copies_enqueued_before_first'] += len(before)
            out['prev_demand_copies_enqueued_after_first'] += len(prev)-len(before)
        p0,p1 = fifo_overlap(first,prev)
        if first:
            if p0 is None:
                out['fifo_wait_unknown'] += 1
            else:
                out['fifo_wait_definite'] += p0>0
                out['fifo_wait_possible_only'] += p0==0 and p1>0
                out['fifo_wait_no'] += p1==0
                out['fifo_wait_lo_ns_sum'] += p0
                out['fifo_wait_hi_ns_sum'] += p1
            if _bounded(first):
                out['first_postsubmit_clock_known'] += 1
                out['first_postsubmit_queue_lo_ns_sum'] += max(0,first['start_lo_ns']-first['submitted_ns'])
                out['first_postsubmit_queue_hi_ns_sum'] += max(0,first['start_hi_ns']-first['submitted_ns'])
        prev6 = forecasts[step,layer-1]['ranked_ids'][-1] if layer>2 else None
        prev6copies = [c for c in prev if c['expert']==prev6]
        r0,r1 = fifo_overlap(first,prev6copies) if prev6 is not None else (None,None)
        if r0 is not None:
            out['prev_rank6_fifo_wait_definite'] += r0>0
            out['prev_rank6_fifo_wait_lo_ns_sum'] += r0
            out['prev_rank6_fifo_wait_hi_ns_sum'] += r1
        rows.append([step,layer,sixth,int(selected),missing6,
                     pref6['copy_id'] if pref6 else None,d6['copy_id'] if d6 else None,
                     rankmask,ids_ready,cutoff,first['copy_id'] if first else None,
                     first['submit_ns'] if first else None,first['submitted_ns'] if first else None,
                     first['start_lo_ns'] if first else None,first['start_hi_ns'] if first else None,
                     len(prev),lo,hi,bstart,bend,attributed if observed else None,p0,p1,r0,r1])
    counts = Counter()
    for l in levels.values():
        counts.update(l)
    return dict(request_id=trace['request_id'], rank_cap=rank_cap, clock_valid=trace['clock']['valid'],
                clock_reason=trace['clock'].get('reason'), counts=dict(counts), host_reasons=dict(reason_counts),
                by_layer={str(l):dict(c) for l,c in sorted(levels.items())}, event_fields=list(EVENT_FIELDS), events=rows)


def paired_rank6(top6, top5):
    """Compare actual physical transitions rather than interpreting misses as caused by capping."""
    _need((top6['rank_cap'],top5['rank_cap'])==(6,5) and top6['request_id']==top5['request_id'],
          'Incorrect arm pairing')
    _need(tuple(top6['event_fields'])==tuple(top5['event_fields'])==EVENT_FIELDS and
          len(top6['events'])==len(top5['events']), 'Unpaired rank diagnostics')
    result = Counter()
    for i,(a,b) in enumerate(zip(top6['events'],top5['events'])):
        x,y=(dict(zip(EVENT_FIELDS,r)) for r in (a,b))
        _need(a[:4]==b[:4], 'Different request coordinates, original sixth candidate or true selection')
        _need(y['rank6_prefetch_copy'] is None,'Capped arm physically prefetched rank six')
        result['events']+=1
        result['rank6_true']+= x['rank6_selected']
        pd,qd = x['rank6_demand_copy'] is not None,y['rank6_demand_copy'] is not None
        p6=x['rank6_prefetch_copy'] is not None
        result['top6_rank6_prefetched']+=p6
        result['top6_rank6_prefetched_and_true']+=p6 and x['rank6_selected']==1
        result['top5_rank6_demand']+=qd
        result['rank6_demand_both']+=pd and qd
        result['rank6_demand_only_top5']+=not pd and qd
        result['rank6_demand_only_top6']+=pd and not qd
        result['top6_prefetch_to_top5_demand']+=p6 and qd
        result['top6_prefetch_to_new_top5_demand']+=p6 and qd and not pd
        if p6 and qd and not pd and x['layer']<26:
            nx,ny=top6['events'][i+1],top5['events'][i+1]
            _need(nx[:2]==ny[:2]==[x['step'],x['layer']+1], 'Next target layer missing')
            lo,hi=ny[-2:]
            result['newly_demanded_sixth_in_next_first_fifo_definite'] += lo is not None and lo>0
            result['newly_demanded_sixth_in_next_first_fifo_unknown_or_no_issue'] += hi is None
    return dict(result)
