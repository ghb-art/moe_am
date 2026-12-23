"""CPU screen of prespecified expert eviction policies on both sealed 200-request orders."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

from .followup_policy import LAYOUT, NAMES, Policy

DEFAULT = Path('/opt/moe/data/results/deepseek_wildchat_cache_followup_v1')
PRIOR = Path('/opt/moe/data/results/deepseek_wildchat_expert_cache_policy_v1')
RANK_SCOPE = PRIOR/'priority/scope.json'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


class Slot:
    __slots__ = ('index','key','generation','pins','touched','unused_prefetch')
    def __init__(self,index):
        self.index=index
        self.key=None
        self.generation=self.pins=self.touched=0
        self.unused_prefetch=False


class Replay:
    def __init__(self, name):
        self.policy=Policy(name)
        self._layer_slots={l:[Slot(i) for i in range(LAYOUT[l])] for l in range(2,27)}
        self.resident={}
        self.clock=0

    @staticmethod
    def _ready_slot(slot):
        return True

    def event(self, layer, actual, predicted=()):
        # Optional sensitivity test: up to two rank-ordered missing experts copied
        # immediately before demand without inter-layer contention. This is simulated.
        known_predicted={(layer,e) for e in predicted}
        misses=started=early_used=wrong=unused_evictions=0
        def fetch(e,blocked,speculative):
            nonlocal unused_evictions
            key=(layer,e)
            s=self.resident.get(key)
            if s is None:
                s,_=self.policy.victims(self,layer,blocked,())
                if s is None:
                    raise RuntimeError('No legal victim for the protected demand')
                if s.key is not None:
                    unused_evictions+=s.unused_prefetch
                    del self.resident[s.key]
                self.resident[key]=s
                s.key=key; s.generation+=1; s.unused_prefetch=speculative
            self.clock+=1
            s.touched=self.clock
            return s
        for e in predicted:
            if started==2:
                break
            if (layer,e) not in self.resident:
                fetch(e,known_predicted,True)
                started+=1
                wrong+=e not in actual  # outcome only; never changes scheduling
        demand={(layer,e) for e in actual}
        refs=[]
        for e in sorted(actual):
            misses+=(layer,e) not in self.resident
            s=fetch(e,demand,False)
            early_used+=s.unused_prefetch
            s.unused_prefetch=False
            if self.policy.name=='slru':
                refs.append((s.index,s.generation))
        self.policy.update(layer,actual,refs,self._layer_slots[layer])
        return 1, misses, int(misses==0),started,early_used,wrong,unused_evictions


METRICS=('events','misses','all6_hits','prefetch_copies','first_native_uses_of_prefetch','prefetched_outside_current_top6','never_used_prefetch_evicted')


def total_rows(scope, replays, events):
    totals={p:[0]*len(METRICS) for p in replays}
    for layer,actual,predicted in events:
        for name,r in replays.items():
            obs=r.event(layer,actual,predicted)
            totals[name]=[a+b for a,b in zip(totals[name],obs)]
    for name, values in totals.items():
        yield dict(scope=scope,policy=name,**dict(zip(METRICS,values)))


def select(rows):
    # Equal denominator within each order. Compare lower bounds with exact integer
    # counts: both orders use the same cohorts but can have different baseline misses.
    from fractions import Fraction
    rows={(str(r['scope']),r['policy']):r for r in rows}
    scores={}
    for method in ('decay8','slru'):
        rel=[]
        for order in ('17','23'):
            r=rows[order,method]; lru=rows[order,'lru']; ref=rows[order,'recent16']
            if not r['misses'] < min(lru['misses'],ref['misses']) or r['all6_hits'] < lru['all6_hits']:
                break
            rel.append(Fraction(ref['misses']-r['misses'],ref['misses']))
        if len(rel)==2:
            scores[method]=min(rel)
    base=['lru','recent16']
    return base+[max(scores,key=lambda n:(scores[n],n=='decay8'))] if scores else base


def requests_in_order(ordered):
    for req in ordered:
        for token in req.ids:
            for layer,group in enumerate(token[1:],2):
                yield layer, tuple(int(e) for e in group), ()


def prediction_stress():
    audit=json.loads(RANK_SCOPE.read_text())
    root=PRIOR.parent
    path=root/'deepseek_wildchat_sparse_history_probe_v1/fifo_gate_ranked.csv.gz'
    source=root/'deepseek_wildchat_oneahead_v1/inputs/evaluation.jsonl'
    if any(sha(f)!=audit['hashes'][str(f)] for f in (path,source)):
        raise ValueError('Score-ranked development input changed')
    requests=[json.loads(row) for row in source.read_text().splitlines()]
    selected={}; known=[]
    for row in requests:
        if row['category'] not in selected:
            selected[row['category']]=row['id']
            known.append(row['id'])
    if len(known)!=8:
        raise ValueError('Expected one fixed request in each category')
    request_set=set(known)
    data={r:{} for r in known}
    with gzip.open(path,'rt') as f:
        for row in csv.DictReader(f):
            rid=row['request_id']; target=int(row['target_layer'])
            if rid in request_set and 2<=target<=26:
                index=(int(row['decode_step']),target)
                if index in data[rid]: raise ValueError('Duplicate archived route')
                a=tuple(json.loads(row['native_selected_experts']))
                p=tuple(json.loads(row['ranked_experts']))
                if len(set(a))!=6 or len(set(p))!=6: raise ValueError('Invalid expert group')
                data[rid][index]=(target,a,p)
    for rid in known:
        events=data[rid]
        if len(events)%25: raise ValueError('Incomplete layer coverage')
        for step in range(len(events)//25):
            for layer in range(2,27): yield events[step,layer]


def frozen_baselines():
    file=PRIOR/'metrics.csv'
    if sha(file)!=json.loads((PRIOR/'manifest.json').read_text())['files']['metrics.csv']:
        raise ValueError('Reference residency report changed')
    with file.open() as f:
        return {(r['scope'],r['policy']):r for r in csv.DictReader(f)}


def run(root):
    from .trace import cohorts, read_request
    from .run import save_csv
    from moe_am.paper_wildchat_supervisor import budget
    out=root/'screen'; out.mkdir(parents=True,exist_ok=True)
    budget(1<<20,root=root,execution=Path('/opt/moe/data/execution')/root.name)
    old=frozen_baselines(); rows=cohorts()
    data={r['id']:read_request(r) for r in rows['17']}
    all_rows=[]
    for order in ('17','23'):
        sims={p:Replay(p) for p in NAMES}
        new=list(total_rows(order,sims,requests_in_order(data[r['id']] for r in rows[order])))
        for r in new:
            if r['policy'] in ('lru','recent16'):
                prev=old[order,r['policy']]
                if any(r[k]!=int(prev[k]) for k in ('events','misses','all6_hits')):
                    raise ValueError('Replayed native reference policy changed')
        all_rows.extend(new)
        print('screen order complete',order,flush=True)
    chosen=select(all_rows)
    stress=list(total_rows('prefetch_stress', {p:Replay(p) for p in NAMES},prediction_stress()))
    save_csv(out/'confirmation.csv',all_rows); save_csv(out/'prefetch_stress.csv',stress)
    files={p.name:sha(p) for p in (out/'confirmation.csv',out/'prefetch_stress.csv')}
    proof={'passed':True,'selected_policies':chosen,'files':files,
           'selection':'Both 200-request orders: strictly fewer misses than LRU and recent16, all6_hits >= LRU; at most one by best worst-order relative miss reduction versus recent16, then decay8.',
           'scope':'Demand-only native decode; no prefill, asynchronous copies or GPU time modeled. Fixed baseline reproduction required.',
           'stress':'First sample per class in older WildChat 1024+FIFO64 score archive. Up to two missing predictions per layer, instant copies before gate. Wrong and unused measured; not timely-prefetch evidence or promotion criterion.',
           'source_sha256':{p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('followup_policy.py'))}}
    temp=out/'complete.json.tmp';temp.write_text(json.dumps(proof,indent=2)+'\n');os.replace(temp,out/'complete.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    run(p.parse_args().root)
