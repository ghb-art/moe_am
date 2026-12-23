"""Metadata-only reconstruction for retrospective fine-bank differences.

This module does not load a model, keys, vectors or the frozen predictor.  It
replays the recorded update transactions and explains whether another method's
preferred *real record* was available in this bank.  These are state-history
categories, not causal interventions or recomputed score-margin proofs.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from copy import deepcopy
import math

MODES = ('coarse_only', 'coarse_recent', 'coarse_sim_lru')
INVALID_REASONS = {'first_decode_not_candidate','missing_fields','invalid_flags','invalid_keys','nonfinite_value'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def coordinate(value):
    _require(isinstance(value, dict), 'Expected a coordinate object')
    _require(all(k in value for k in ('request_id','decode_step','document_group','category')),
             'Incomplete source coordinate')
    result = {k:value[k] for k in ('request_id','decode_step','document_group','category')}
    _require(isinstance(result['request_id'],str) and bool(result['request_id'])
             and type(result['decode_step']) is int and result['decode_step'] >= 0,
             'Invalid request/token coordinate')
    _require(isinstance(result['document_group'],str) and isinstance(result['category'],str),
             'Invalid document-group/category metadata')
    return result


def coordinate_key(value):
    c = coordinate(value)
    return c['request_id'], c['decode_step']


def _reference(value):
    if value is None:
        return None
    _require(isinstance(value,dict) and all(isinstance(k,str) and
             (v is None or isinstance(v,(str,int,float,bool))) for k,v in value.items()),
             'An update reference may contain only compact scalar metadata')
    return dict(value)


class DifferenceState:
    """One method/order, from empty fine state, with complete admission history.

    Call begin_token, then observe for every physical target in order.  After
    observing both methods' event at a layer, classify the other event without
    changing this state.  Commit exactly once after all targets were observed.
    Prediction observations and classifications never refresh the LRU.
    """
    def __init__(self, mode, coarse_coordinates, *, capacity=1024, tau=None,
                 targets=tuple(range(2,27))):
        _require(mode in MODES,'Unknown fine-bank policy')
        _require(type(capacity) is int and capacity > 0,'Capacity must be positive')
        if mode == 'coarse_sim_lru':
            _require(tau is not None and math.isfinite(float(tau)),'SIM-LRU needs its frozen finite threshold')
        self.mode, self.capacity, self.tau = mode, capacity, tau
        self.targets = tuple(targets)
        _require(bool(self.targets) and len(set(self.targets))==len(self.targets)
                 and list(self.targets)==sorted(self.targets),'Targets must be distinct and ordered')
        self.coarse = [coordinate(c) for c in coarse_coordinates]
        self.coarse_index = {coordinate_key(c):i for i,c in enumerate(self.coarse)}
        _require(len(self.coarse_index)==len(self.coarse),'Duplicate coarse source coordinate')
        _require(all(c['decode_step']>=1 for c in self.coarse),'Historical endpoints must have u>=1')
        self.active, self.by_coordinate, self.history = {}, {}, {}
        self._lru, self._generations, self.counters = OrderedDict(), Counter(), Counter()
        self.sequence, self.last_seen = 0, {}
        self._token, self._observed, self._last_event = None, 0, None
        self._prediction_usage_complete = True

    @property
    def size(self):
        return len(self.active)

    @property
    def lru_slots(self):
        return tuple(self._lru)

    def begin_token(self, request_id, document_group, step, *, cutoff=None, category=None):
        _require(self._token is None,'Previous token was not fully committed')
        _require(isinstance(request_id,str) and bool(request_id) and isinstance(document_group,str)
                 and type(step) is int and step>=0,'Invalid token identity')
        _require(step==self.last_seen.get(request_id,-1)+1,'Missing, repeated or backward true Token')
        _require(cutoff is None or cutoff==self.sequence,'Foreign/future publication cutoff')
        self._token = dict(request_id=request_id,document_group=document_group,
                           decode_step=step,category=category)
        self._observed, self._last_event = 0, None
        return self.sequence

    def _legal(self, c, source):
        _require(self._token is not None,'No open token')
        t=self._token
        _require(c['decode_step']>=1,'Decode0 is not a historical output endpoint')
        if source=='coarse':
            _require(c['request_id']!=t['request_id'] and c['document_group']!=t['document_group'],
                     'Excluded coarse request/document group')
        elif c['request_id']==t['request_id']:
            _require(c['decode_step']<t['decode_step'],'Current/future Token cannot match itself')
        else:
            _require(c['document_group']!=t['document_group'],'Excluded other request in the same document group')

    def _coarse_ref(self, c, row=None):
        c=coordinate(c); key=coordinate_key(c)
        _require(key in self.coarse_index,'Selected coordinate is outside the fixed coarse bank')
        slot=self.coarse_index[key]
        _require(c==self.coarse[slot] and (row is None or row==slot),'Wrong coarse metadata/row')
        self._legal(c,'coarse')
        return dict(source='coarse',coordinate=c,slot=slot,generation=0,publish_seq=0)

    def _fine_ref(self, c, row=None):
        c=coordinate(c); key=coordinate_key(c)
        _require(key in self.by_coordinate,'Selected fine coordinate is not active')
        slot=self.by_coordinate[key]; record=self.active[slot]
        _require(record['coordinate']==c and (row is None or row==slot),'Wrong fine metadata/slot')
        self._legal(c,'fine')
        _require(record['publish_seq']<=self.sequence,'Fine record was not published before use')
        return dict(source='fine',coordinate=c,slot=slot,generation=record['generation'],
                    publish_seq=record['publish_seq'])

    def _event_identity(self, event):
        _require(self._token is not None,'No open token')
        _require(event.get('request_id')==self._token['request_id'] and
                 event.get('decode_step')==self._token['decode_step'] and
                 event.get('legal_publish_cutoff')==self.sequence,'Event crosses token/publication identity')
        _require(event.get('target_layer') in self.targets,'Unknown target layer')

    def observe(self, event):
        """Validate this method's actual selection, with no LRU access refresh."""
        self._event_identity(event)
        _require(self._observed<len(self.targets) and event['target_layer']==self.targets[self._observed],
                 'Missing, duplicate or reordered target prediction')
        _require(event.get('paired_values_same_record') is True,'Missing paired-value source contract')
        source, reason = event.get('candidate_source'), event.get('fallback_reason')
        selected=None
        if reason is None:
            _require(source in ('coarse','fine'),'Prediction lacks one legal bank source')
            _require(type(event.get('candidate_row')) is int,'Selected history row must be an integer')
            _require(event.get('score') is not None and math.isfinite(float(event['score'])),
                     'Selected history has no finite recorded score')
            selected=(self._coarse_ref if source=='coarse' else self._fine_ref)(event['candidate'],event.get('candidate_row'))
            _require(event.get('candidate_generation')==selected['generation'] and
                     event.get('candidate_publish_seq')==selected['publish_seq'],'Stale slot generation/publication')
            self.counters['prediction_'+source]+=1
            if source=='fine': self.active[selected['slot']]['prediction_uses']+=1
        else:
            _require(source is None and event.get('candidate') is None,'Fallback falsely adopts a history record')
            # The frozen log omits the pre-route match on this exceptional
            # fallback. We keep it unattributable rather than inventing usage.
            if reason=='nonfinite_composed_state': self._prediction_usage_complete=False
        self._observed+=1
        self._last_event=dict(target_layer=event['target_layer'],selected=selected,
                              fallback_reason=reason,score=event.get('score'))
        return deepcopy(selected)

    def classify(self, preferred_event):
        """Explain a different method's candidate in this pre-commit state.

        Candidate row/generation in preferred_event belongs to its originating
        method. It is NOT compared to this bank's potentially different slot;
        source coordinates identify the same immutable real paired payload.
        ``admission.publish_seq`` labels the completed-record decision, even
        for a rejection. Only insertion/current_ref publish_seq establishes
        publication of an actual fine-bank payload.
        """
        self._event_identity(preferred_event)
        _require(self._last_event is not None and preferred_event['target_layer']==self._last_event['target_layer'],
                 'Classify after observing both methods at the same target')
        result=dict(reason='unattributable',subreason=None,available=None,bank_mode=self.mode,
            publish_cutoff=self.sequence,preferred_coordinate=None,current_ref=None,
            admission=None,insertion=None,eviction=None,blocking=None,
            observed_selected=deepcopy(self._last_event['selected']),
            observed_fallback_reason=self._last_event['fallback_reason'])
        if preferred_event.get('fallback_reason') is not None:
            result['subreason']='preferred_fallback'; return result
        source=preferred_event.get('candidate_source')
        _require(source in ('coarse','fine'),'Preferred candidate has no valid source')
        c=coordinate(preferred_event['candidate']); key=coordinate_key(c)
        result['preferred_coordinate']=c
        if source=='coarse':
            result.update(available=True,current_ref=self._coarse_ref(c,preferred_event.get('candidate_row')),
                          reason='retained_competition',subreason='present_coarse_competition')
        else:
            self._legal(c,'fine')
            _require(key in self.history,'Preferred fine record was never fully published in this stream')
            old=self.history[key]
            _require(old['coordinate']==c and old['admission']['publish_seq']<=self.sequence,
                     'Preferred record has a foreign identity or future admission')
            result.update(admission=deepcopy(old['admission']),insertion=deepcopy(old.get('insertion')),
                          eviction=deepcopy(old.get('eviction')),blocking=deepcopy(old.get('blocking')))
            if key in self.by_coordinate:
                result.update(available=True,current_ref=self._fine_ref(c),
                              reason='retained_competition',subreason='present_fine')
            elif old['admission']['action'] in ('coarse_hit','fine_hit'):
                result.update(available=False,reason='not_admitted',
                    subreason='never_admitted_coarse' if old['admission']['action']=='coarse_hit' else 'never_admitted_fine')
            elif old.get('insertion') is not None and old.get('eviction') is not None:
                result.update(available=False,reason='evicted',subreason='admitted_then_evicted')
            else:
                result.update(available=False,subreason='ineligible' if old['admission']['action']=='ineligible'
                              else 'mode_has_no_fine')
        if self._last_event['fallback_reason'] is not None:
            result.update(reason='unattributable',state_subreason=result['subreason'],subreason='observed_fallback')
        elif self._last_event['selected'] is not None and key==coordinate_key(self._last_event['selected']['coordinate']):
            result.update(reason='unattributable',state_subreason=result['subreason'],subreason='same_candidate')
        return result

    def commit(self, outer, *, reference=None):
        """Apply one logged completed-Token transaction, only after every read."""
        _require(self._token is not None and self._observed==len(self.targets),
                 'All target predictions must finish before publishing a Token')
        row=outer['update'] if 'update' in outer else outer
        c=coordinate(row['coordinate']); key=coordinate_key(c); token=self._token
        _require((c['request_id'],c['decode_step'],c['document_group'])==
                 (token['request_id'],token['decode_step'],token['document_group'])
                 and (token['category'] is None or c['category']==token['category']), 'Update has a foreign token identity')
        _require(key not in self.history and row.get('request_id',c['request_id'])==c['request_id']
                 and row.get('decode_step',c['decode_step'])==c['decode_step'], 'Duplicate/foreign update')
        seq=self.sequence+1; _require(row.get('sequence')==seq,'Publication sequence skips/repeats')
        action=row.get('action'); valid=row.get('valid'); update_ref=_reference(reference)
        if c['decode_step']==0:
            _require(valid is False and action=='ineligible' and row.get('reason')=='first_decode_not_candidate',
                     'Decode0 may not enter or refresh a fine bank')
        else:
            _require(row.get('reason')!='first_decode_not_candidate','A later Token was incorrectly marked decode0')
        if action=='ineligible':
            _require(valid is False and row.get('reason') in INVALID_REASONS,'Unknown invalid-record transaction')
        else:
            _require(valid is True and row.get('reason') is None,'Eligible update has an invalid reason')
            allowed={'coarse_only'} if self.mode=='coarse_only' else (
                {'insert'} if self.mode=='coarse_recent' else {'insert','coarse_hit','fine_hit'})
            _require(action in allowed,'Update action does not belong to this method')
        if action in ('ineligible','coarse_only'):
            _require(all(row.get(k) is None for k in ('best_source','best_coordinate','similarity','slot')),
                     'An ineligible/coarse-only update must not touch a fine record')
        if action=='coarse_hit': _require(row.get('slot') is None,'Coarse hit must not identify a fine slot')
        blocking=None
        if self.mode=='coarse_sim_lru' and valid:
            _require(row.get('best_source') in ('coarse','fine') and math.isfinite(float(row.get('similarity'))),
                     'SIM admission lacks a finite recorded maximum/source')
            blocking=(self._coarse_ref if row['best_source']=='coarse' else self._fine_ref)(row['best_coordinate'])
            _require((float(row['similarity'])>=float(self.tau))==(action!='insert'), 'Recorded threshold decision differs')
            if action=='coarse_hit': _require(blocking['source']=='coarse','Wrong coarse blocking source')
            if action=='fine_hit': _require(blocking['source']=='fine' and row.get('slot')==blocking['slot'],'Wrong fine hit slot')
        elif valid and self.mode=='coarse_recent':
            _require(all(row.get(k) is None for k in ('best_source','best_coordinate','similarity')),
                     'FIFO must not perform similarity admission')
        victim=None; slot=None
        if action=='insert':
            slot=next((i for i in range(self.capacity) if i not in self.active),None)
            if slot is None:
                slot=next(iter(self._lru)); victim=self.active[slot]
                _require(coordinate(row['evicted'])==victim['coordinate'],'Eviction was not the FIFO/LRU oldest record')
                expected={k:victim[k] for k in ('prediction_uses','similarity_refreshes','publish_seq','generation')}
                if not self._prediction_usage_complete: expected.pop('prediction_uses')
                _require(isinstance(row.get('evicted_statistics'),dict) and
                         all(row['evicted_statistics'].get(k)==v for k,v in expected.items()),'Stale eviction version/statistics')
            else:
                _require(row.get('evicted') is None and row.get('evicted_statistics') is None,'Unfilled bank falsely evicts')
            _require(row.get('slot')==slot,'Insert does not use expected bounded slot')
        else:
            _require(row.get('evicted') is None and row.get('evicted_statistics') is None,'Non-insertion evicted a record')
        expected_size=len(self.active)+int(action=='insert' and victim is None)
        _require(row.get('size')==expected_size<=self.capacity,'Fine size/capacity differs')
        future_counts=self.counters.copy(); future_counts['tokens_submitted']+=1
        if action=='ineligible':
            future_counts['ineligible']+=1;future_counts['ineligible_'+row['reason']]+=1
        else:
            future_counts['eligible']+=1
            for label in ({'coarse_hit':('coarse_admission_hits',),'fine_hit':('fine_similarity_hits','lru_refreshes'),
                           'insert':('insertions',)}.get(action,())):future_counts[label]+=1
            if victim is not None:future_counts['evictions']+=1
        if isinstance(row.get('counters'),dict):
            actual={k:v for k,v in row['counters'].items() if v};expected={k:v for k,v in future_counts.items() if v}
            if not self._prediction_usage_complete:
                actual={k:v for k,v in actual.items() if not k.startswith('prediction_')}
                expected={k:v for k,v in expected.items() if not k.startswith('prediction_')}
            _require(actual==expected,'Update cumulative counters differ from observed history')
        # All incoming metadata checks finish before mutating update state.
        self.sequence=seq; self.last_seen[c['request_id']]=c['decode_step']; self.counters['tokens_submitted']+=1
        history=dict(coordinate=c,admission=dict(action=action,reason=row.get('reason'),publish_seq=seq,
            similarity=row.get('similarity'),nearest_record=deepcopy(blocking),update_reference=update_ref),
            insertion=None,eviction=None,blocking=None)
        if action in ('coarse_hit','fine_hit'):
            history['blocking']=dict(record=deepcopy(blocking),decision_publish_seq=seq,update_reference=update_ref)
        if action=='ineligible':
            self.counters['ineligible']+=1; self.counters['ineligible_'+row['reason']]+=1
        else:
            self.counters['eligible']+=1
            if action=='coarse_hit': self.counters['coarse_admission_hits']+=1
            elif action=='fine_hit':
                slot=blocking['slot']; self._lru.move_to_end(slot)
                self.active[slot]['similarity_refreshes']+=1
                self.counters['fine_similarity_hits']+=1; self.counters['lru_refreshes']+=1
            elif action=='insert':
                if victim is not None:
                    oldkey=coordinate_key(victim['coordinate'])
                    self.history[oldkey]['eviction']=dict(publish_seq=seq,old_ref=dict(source='fine',slot=slot,
                        coordinate=deepcopy(victim['coordinate']),generation=victim['generation'],publish_seq=victim['publish_seq']),
                        replacing_coordinate=c,replacing_generation=self._generations[slot]+1,update_reference=update_ref)
                    del self.by_coordinate[oldkey]; del self.active[slot]; del self._lru[slot]
                    self.counters['evictions']+=1
                self._generations[slot]+=1
                self.active[slot]=dict(coordinate=c,publish_seq=seq,generation=self._generations[slot],
                                       prediction_uses=0,similarity_refreshes=0)
                self.by_coordinate[key]=slot; self._lru[slot]=None; self.counters['insertions']+=1
                history['insertion']=dict(slot=slot,generation=self._generations[slot],publish_seq=seq,
                                          update_reference=update_ref)
        self.history[key]=history
        _require(row.get('size')==len(self.active)<=self.capacity,'Fine size/capacity differs')
        if isinstance(row.get('counters'),dict):
            actual={k:v for k,v in row['counters'].items() if v}
            expected={k:v for k,v in self.counters.items() if v}
            if not self._prediction_usage_complete:
                actual={k:v for k,v in actual.items() if not k.startswith('prediction_')}
                expected={k:v for k,v in expected.items() if not k.startswith('prediction_')}
            _require(actual==expected,'Update cumulative counters differ from observed history')
        self._token=None; self._last_event=None; self._observed=0
        return deepcopy(history)

    def summary(self):
        return dict(mode=self.mode,sequence=self.sequence,fine_records=len(self.active),
            lru_slots=list(self._lru),counters=dict(self.counters),history_records=len(self.history),
            prediction_usage_checks_complete=self._prediction_usage_complete,
            pending_token=deepcopy(self._token))
