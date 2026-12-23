"""Frozen-history controls for the residual increment predictor."""
from collections import defaultdict
import csv
import gzip
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from coarse1000_lru64_v1.policy import make_state
from coarse1000_lru64_v1.runner import inputs
from coarse1000_lru256_v1.runner import request_rows
from . import coarse1000_layer1_eval as core, coarse1000_layer1_worker as source
from .coarse1000_layer1_eval_worker import validation_supplement
from .coarse_replay import context
from .common import atomic_json, check_lease, read_json, sha_file
from .fine_sim_lru_state import _flags_valid, coordinate_key
from .paper1600_sealed_bank import load_banks
from .residual_increment_capture import sidecar, test_rows, test_trace
from .residual_increment_study import PREVIOUS, ROOT, TEST, budget

NEW = (35,45,55)
ARMS = ('anchor','only_m','only_a','paired','old_state','hidden_cosine','z_cosine',
        'uncentered_cosine','centered_dot','uncentered_dot','reprojected','shuffle')
REF = ROOT.parent/'deepseek_coarse1000_lru64_v1/quality/requests'
AUDIT = ROOT.parent/'deepseek_paper_wildchat1600_v1/old80_equivalence.json'


def bits(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def unit(values):
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=(norm>0)&np.isfinite(norm))


def center(values):
    return values-values.mean(axis=-1,keepdims=True,dtype=np.float32)


def array(bf16):
    return torch.from_numpy(bf16.copy()).view(torch.bfloat16)


def mask(ids):
    return sum(1<<int(i) for i in ids)


class Records:
    """Derived lookup arrays for immutable coarse rows and completed fine rows."""
    def __init__(self, arrays, coords, rows, embedding, gate):
        self.state_rows = np.empty((len(coords),27,2048),dtype=np.uint16)
        self.records = {}
        self.transforms = {l:(g.float().numpy(),w.numpy().T) for l,(g,w) in gate.layers.items()}
        group = defaultdict(list)
        for i,c in enumerate(coords):
            group[c['request_id']].append((c['decode_step'],i))
        a = array(arrays['values_a'])
        m = array(arrays['values_m'])
        e = torch.empty((len(coords),2048),dtype=torch.bfloat16)
        for rid, locations in group.items():
            steps,index = zip(*sorted(locations))
            data = sidecar('build',rows[rid],list(steps))
            if data is None:
                raise ValueError('Missing coarse residual supplement')
            coord = list(index)
            a[coord,0] = data['attention_a0']
            e[coord] = embedding[data['input_token_ids']]
            if not torch.equal(((e[coord]+a[coord,0])+m[coord,0])+a[coord,1],data['residual_z1']):
                raise ValueError('Coarse reconstructed z1 differs from native short forward')
        z = e+a[:,0]
        self.state_rows[:,0] = z.view(torch.uint16).numpy()
        for l in range(1,27):
            z = (z+m[:,l-1])+a[:,l]
            self.state_rows[:,l] = z.view(torch.uint16).numpy()
        self.coarse = self.features(a,m,e,array(self.state_rows))

    def project(self,l,raw):
        gamma,weight = self.transforms[l]
        return (raw*gamma)@weight

    def features(self, a, m, e, z):
        result = []
        for l in core.TARGETS:
            qa = a[:,l-1].float().numpy()
            qm = (e if l==1 else m[:,l-2]).float().numpy()
            result.append((unit(qa),unit(qm),self.project(l,qa),self.project(l,qm),
                           unit(center(self.project(l,z[:,l-1].float().numpy()))),
                           center(self.project(l,m[:,l-1].float().numpy())),
                           center(self.project(l,a[:,l].float().numpy()))))
        return result

    def request(self,row,trace,supp,state):
        # Only coordinates still resident from earlier completed requests can be selected.
        active = {c['request_id'] for c in state.coordinates if c is not None}
        self.records = {k:v for k,v in self.records.items() if k in active}
        z = torch.cat((supp['residual_z0'][:,None],trace['router_residual']),dim=1)
        a = torch.cat((supp['attention_a0'][:,None],trace['a']),dim=1)
        m = torch.cat((trace['dense_m0'][:,None],trace['ffn']),dim=1)
        derived = (z[:,:26]+m[:,:26])+a[:,1:]
        if not torch.equal(derived.view(torch.uint16),z[:,1:].contiguous().view(torch.uint16)):
            raise ValueError('Stored native residual does not match full BF16 recurrence')

        keys = self.features(a,m,supp['embedding'],z)
        self.records[row['id']] = (keys,z)
        # Only the immutable coarse bank is scored in a batch. Each row is
        # accessed at its own trigger and still passes the event's causal mask.
        self.hidden_scores = [q[0] @ bank[0].T + q[1] @ bank[1].T
                              for q,bank in zip(keys,self.coarse,strict=True)]

    def get(self,state,bank,rows,l):
        if bank=='coarse':
            return self.coarse[l-1],None
        coords = [state.coordinates[i] for i in rows]
        items = [self.records[c['request_id']][0][l-1] for c in coords]
        return tuple(np.stack([item[k][c['decode_step']] for item,c in zip(items,coords,strict=True)])
                     for k in range(5)),coords

    def contributions(self,bank,i,l,state):
        if bank=='coarse':
            fields = self.coarse[l-1]
        else:
            c = state.coordinates[i]
            fields = self.records[c['request_id']][0][l-1]
            i = c['decode_step']
        return fields[5][i],fields[6][i]

    def z(self,bank,i,l,state):
        if bank=='coarse':
            return array(self.state_rows[i,l])
        c = state.coordinates[i]
        return self.records[c['request_id']][1][c['decode_step'],l]


def rank(state,bank,indices,score,winners,arm):
    best = np.max(score, initial=-np.inf)
    if not np.isfinite(best):
        return
    tied = indices[score==best]
    i = int(tied[0]) if len(tied)==1 else min(map(int,tied),
        key=lambda j:coordinate_key(state._row_coordinate(bank,j)))
    cp = coordinate_key(state._row_coordinate(bank,i))
    old = winners.get(arm)
    if old is None or best>old[0] or (best==old[0] and cp<old[1]):
        winners[arm] = (float(best),cp,bank,i)


class Controls:
    def __init__(self,base,gate,records,development):
        self.base,self.gate,self.records = base,gate,records
        self.development = development
        self.events = []
        self.perms = {bank:[np.argsort(np.random.default_rng(seed).permutation(n))
                           for seed in range(17,22)] for bank,n in (('coarse',1000),('fine',64))}

    def chosen(self, target, z, query_a, query_m, rid, group, step, cutoff, valid):
        state = self.base.state
        scores, available = {},{}
        za,zm = query_a.float().numpy(),query_m.float().numpy()
        qa,qm = self.records.project(target,np.stack((za,zm)))
        qa_c,qm_c = center(qa),center(qm)
        for bank in ('coarse','fine'):
            legal = state._legal(bank,rid,group,step,cutoff)
            legal &= state._coarse_valid[target-1] if bank=='coarse' else _flags_valid(state.fine['flags'][target-1])
            indices = np.flatnonzero(legal)
            if not len(indices) or not valid:
                continue
            available[bank] = indices
            work = state._work[bank]
            if self.development:
                for alpha in NEW:
                    score = np.float32(alpha/100)*work['a']+np.float32((100-alpha)/100)*work['m']
                    rank(state,bank,indices,score[indices],scores,f'w{alpha}')
            features,fine = self.records.get(state,bank,indices,target)
            ha,hm,pa,pm,zkey = features[:5]
            zq = unit(center(self.records.project(target,z.float().numpy())))
            z_scores = zkey@zq
            z_scores[(~np.any(zkey,axis=-1)) | (not np.any(zq))] = -np.inf
            out = {'hidden_cosine': (self.records.hidden_scores[target-1][step] if fine is None
                                     else ha@unit(za)+hm@unit(zm)),
                   'z_cosine': z_scores,
                   'uncentered_cosine': unit(pa)@unit(qa)+unit(pm)@unit(qm),
                   'centered_dot': center(pa)@qa_c+center(pm)@qm_c,
                   'uncentered_dot': pa@qa+pm@qm,
                   'reprojected': unit(center(pa))@unit(qa_c)+unit(center(pm))@unit(qm_c)}
            for arm,score in out.items():
                rank(state,bank,indices,score[indices] if fine is None else score,scores,arm)
        return scores,available

    def values(self,bank,i,target):
        state = self.base.state
        m,a = state.values(dict(source=bank,row=i,coordinate=state._row_coordinate(bank,i),
                                 generation=int(state._generation[i]) if bank=='fine' else 0),target)
        return array(m),array(a)

    def predict(self,target,z,query_a,query_m,*,request_id,group,step,cutoff):
        value = self.base.predict(target,z,query_a,query_m,request_id=request_id,group=group,step=step,cutoff=cutoff)
        scores,available = self.chosen(target,z,query_a,query_m,request_id,group,step,cutoff,all(value['query_valid']))
        state = self.base.state
        logits,_,zero_ids = self.gate.native_details(target,z)
        zero = mask(zero_ids.reshape(-1))
        logits_both,_,both_ids = self.gate.native_details(target,value['state'])
        both = mask(value['ids'])
        if mask(both_ids.reshape(-1))!=both:
            raise ValueError('Score diagnostics do not reproduce native gamma-only expert set')
        pre = dict(anchor=zero,paired=both)
        routes = {None:zero}
        actual_key = None if value['candidate'] is None else coordinate_key(value['candidate'])
        same = {}
        estimates = {}
        negative = False
        finite_events = {'paired':value['fallback_reason'] is None}
        if actual_key is not None:
            bank = value['source']
            candidates = available[bank]
            i = next(int(r) for r in candidates if coordinate_key(state._row_coordinate(bank,r))==actual_key)
            mh,ah = self.values(bank,i,target)
            estimates['paired'] = self.records.contributions(bank,i,target,state)
            pre['only_m'] = mask(self.gate.route(target,z+mh,'native'))
            pre['only_a'] = mask(self.gate.route(target,z+ah,'native'))
            pre['old_state'] = mask(self.gate.route(target,self.records.z(bank,i,target,state),'native'))
            routes[(bank,i)] = both
            if bank=='fine':
                candidates = np.asarray([k for k in candidates if
                    (state.coordinates[k]['request_id']==request_id)==(actual_key[0]==request_id)],dtype=np.int64)
            if len(candidates)>1:
                negative = True
                for j,order in enumerate(self.perms[bank]):
                    ordered = candidates[np.argsort(order[candidates])]
                    row = int(ordered[(int(np.flatnonzero(ordered==i)[0])+1)%len(ordered)])
                    scores[f'shuffle{j}']=(0,None,bank,row)
        for arm in ('only_m','only_a','old_state'):
            pre.setdefault(arm,zero)
        for arm in (*ARMS[5:-1],*(f'w{k}' for k in NEW if self.development),*(f'shuffle{j}' for j in range(5))):
            pick = scores.get(arm)
            coord = None if pick is None else (pick[2],pick[3])
            if coord not in routes:
                mm,aa = self.values(*coord,target)
                _, ids, finite = self.base.native.route(target,z,mm,aa,True)
                routes[coord] = mask(ids) if finite else None
            pre[arm] = zero if routes[coord] is None else routes[coord]
            finite_events[arm] = coord is not None and routes[coord] is not None
            if finite_events[arm]:
                estimates[arm] = self.records.contributions(*coord,target,state)
            same[arm] = bool(pick is not None and pick[2]==value['source'] and pick[1]==actual_key) or pick is None and actual_key is None
        self.events.append((pre,same,finite_events,negative,logits.numpy().ravel(),logits_both.numpy().ravel(),
                            estimates,bits(value['state']) if self.development else None))
        return value


def native_fit(ctl, row, trace, result, reference):
    """Score only after the replay has returned predictions."""
    seen = defaultdict(lambda:np.zeros((2,26,5),dtype=np.int64))
    contrib = defaultdict(lambda:np.zeros((2,26,3,2),dtype=np.float64))
    no_contribution = np.zeros(64,dtype=np.float64)
    diagnostic = []
    for n,(event,info) in enumerate(zip(result['events'],ctl.events,strict=True)):
        pred,same,valid,negative,s0,sp,estimates,state_sha = info
        if reference is not None:
            ref = reference[n]
            for key in ('candidate','fallback_reason','predicted_experts','native_selected_experts',
                        'candidate_source','legal_publish_cutoff','candidate_publish_seq','score'):
                if event[key]!=ref[key]:
                    raise ValueError(f'Baseline event differs for {row["id"]}: {n}, {key}')
            if state_sha!=ref['state_sha256']:
                raise ValueError(f'Baseline state SHA differs for {row["id"]}: {n}')
        t,l = event['decode_step'],event['target_layer']
        scope = int(t==0)
        true = mask(event['native_selected_experts'])
        if negative:
            pred['paired_shuffle_subset'] = pred['paired']
        counts = []
        for arm,estimate in pred.items():
            if arm.startswith('shuffle') and not negative:
                continue
            hit = (estimate&true).bit_count()
            seen[arm][scope,l-1] += (1,hit,hit==6,same.get(arm,False),not valid.get(arm,True))
        s,_,ids = ctl.gate.native_details(l,trace['router_residual'][t,l-1])
        logits = s.numpy().ravel()
        order = np.sort(logits)
        gap = float(order[-6])-float(order[-7])
        p = s.softmax(dim=-1).numpy().ravel()
        porder = np.sort(p)
        error = sp.astype(np.float64)-logits
        error -= error.mean()
        err = np.max(np.abs(error))
        sorted_pred = np.sort(sp)
        pred_probs = torch.from_numpy(sp).softmax(dim=-1).numpy()
        prob_order = np.sort(pred_probs)
        same_head_equal = mask(ids.reshape(-1))==pred['paired']
        if 2*err < gap and porder[-6]>porder[-7] and prob_order[-6]>prob_order[-7] and not same_head_equal:
            raise ValueError('Strict certified logit ordering disagrees with untied softmax')
        h0,h1 = (pred['anchor']&true).bit_count(),(pred['paired']&true).bit_count()
        real_m = trace['dense_m0'][t] if l==1 else trace['ffn'][t,l-2]
        real_a = trace['a'][t,l-1]
        rm,ra = center(ctl.records.project(l,torch.stack((real_m,real_a)).float().numpy())).astype(np.float64)
        truth = np.stack((rm,ra,rm+ra))
        denom = np.linalg.norm(truth,axis=1)
        pm,pa = estimates.get('paired',(no_contribution,no_contribution))
        estimates.update(anchor=(no_contribution,no_contribution),only_m=(pm,no_contribution),
                         only_a=(no_contribution,pa))
        for arm in pred:
            if arm in ('old_state','paired_shuffle_subset') or (arm.startswith('shuffle') and not negative):
                continue
            x,y = estimates.get(arm,(no_contribution,no_contribution))
            error = np.linalg.norm(np.stack((x,y,x.astype(np.float64)+y))-truth,axis=1)
            ratios = np.divide(error,denom,out=np.zeros(3),where=denom>0)
            contrib[arm][scope,l-1,:,0] += ratios
            contrib[arm][scope,l-1,:,1] += denom>0
            if arm=='paired':
                counts = np.where(denom>0,ratios,np.nan).tolist()
        diagnostic.append((t,l,gap,np.nan if event['score'] is None else event['score'],err,
            h0,h1,mask(ids.reshape(-1))==true,same_head_equal,gap==0,
            porder[-6]==porder[-7],sorted_pred[-6]==sorted_pred[-7],prob_order[-6]==prob_order[-7],
            event['fallback_reason'] is not None,negative,*counts))
    return seen,contrib,np.asarray(diagnostic,dtype=np.float64).reshape(-1,18)


def request_input(phase,row,embedding,guard):
    if phase=='development':
        return inputs(row,embedding,guard)
    trace,_ = test_trace(row,guard)
    data = sidecar('test',row,list(range(row['n_decode'])))
    if data is None or not torch.equal(data['input_token_ids'],trace['input_token_ids']):
        raise ValueError('Confirmation a0 coordinate differs')
    return trace, validation_supplement(row,trace,embedding,attention_a0=data['attention_a0'],
        proof=dict(request_id=row['id'],source_trace_sha256=row['trace_sha256'],
                   model_revision=source.REVISION,native_checks_passed=True))


def natural_prediction(state, gate, module, provider, weight):
    native_score = state._score_layer
    def score(bank,layer,a,m):
        result = native_score(bank,layer,a,m)
        part = state._work[bank]
        result[:] = np.float32(weight/100)*part['a']+np.float32((100-weight)/100)*part['m']
        return result
    state._score_layer = score
    return core.Predictor26(state,gate,module,provider)


def write_weights(rows,stats):
    from statistics import fmean
    from collections import Counter
    old = read_json(PREVIOUS/'run_receipt.json')
    name = 'request_layer.csv.gz'
    if sha_file(PREVIOUS/name)!=old['files_sha256'][name]:
        raise ValueError('Previous weight receipt differs')
    split = read_json(PREVIOUS/'dev_split.json')
    half = set(split['selection_ids'])
    current = {r['id']:i for i,r in enumerate(rows)}
    for weight in (40,50):
        stats[f'w{weight}'] = [np.zeros_like(a) for a in stats['paired']]
    with gzip.open(PREVIOUS/name,'rt') as handle:
        for r in csv.DictReader(handle):
            w = round(float(r['alpha'])*100)
            if w not in (40,50):
                continue
            s = int(r['scope']!='main')
            i = current[r['request_id']]
            stats[f'w{w}'][i][s,int(r['layer'])-1] = tuple(
                int(r[k]) for k in ('events','hits','exact','same_row','fallback'))
    if any(not np.array_equal(original[...,:3],reused[...,:3]) for original,reused in
           zip(stats['paired'],stats['w50'],strict=True)):
        raise ValueError('Reused 50:50 aggregate differs from replay')
    expected = Counter({r['category']:5 for r in rows})
    if Counter(r['category'] for r in rows if r['id'] in half)!=expected:
        raise ValueError('Original development split differs')
    def quality(w):
        q = np.array([a[0,1:].sum(axis=0) for a,r in zip(stats[f'w{w}'],rows,strict=True) if r['id'] in half])
        return fmean(q[:,1]/(6*q[:,0])),fmean(q[:,2]/q[:,0])
    winner = max((35,40,45,50,55), key=lambda k:(*quality(k),-abs(k-50),-k))
    return winner


def run(phase,lease):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or torch.cuda.is_initialized():
        raise RuntimeError('CPU-only replay required')
    torch.set_num_threads(1)
    guard = lambda:check_lease(lease)
    development = phase=='development'
    guard()
    rows = request_rows() if development else test_rows()
    if development:
        refs = read_json(AUDIT)
        reference = {r['id']:r['reference_sha256'] for r in refs['references']}
        if not refs['passed'] or list(reference)!=[r['id'] for r in rows]:
            raise ValueError('Frozen 80 reference differs')
    else:
        lock = read_json(ROOT/'development.json')
        if (sha_file(ROOT/'development.npz')!=lock['data_sha256']
                or sha_file(TEST)!=lock['confirmation_manifest_sha256']
                or sha_file(ROOT/'bins.json')!=lock['bins_sha256']
                or sha_file(Path(__file__))!=lock['source_sha256']):
            raise ValueError('Confirmation protocol identity changed')
        selected = lock['selected_attention_percent']
    names = (*ARMS[:-1],'paired_shuffle_subset',*(f'shuffle{i}' for i in range(5)),
             *(f'w{k}' for k in NEW if development),*(['natural'] if not development else []))
    stats = {arm:[] for arm in names}
    errors = defaultdict(list)
    probe = []
    with torch.inference_mode(), load_banks(guard=guard,budget=budget) as (banks,build,_,_,embedding):
        arrays,coords,_ = banks['candidate']
        gate,module,provider = context(str(source.MODEL))
        state = make_state(arrays,coords,'lru64')
        records = Records(arrays,coords,{r['id']:r for r in build['traces']},embedding,gate)
        ctl = Controls(core.Predictor26(state,gate,module,provider),gate,records,development)
        if not development and selected!=50:
            natural = make_state(arrays,coords,'lru64')
            weighted = natural_prediction(natural,gate,module,provider,selected)
        for i,row in enumerate(rows,1):
            guard()
            trace,supp = request_input(phase,row,embedding,guard)
            refs = None
            if development:
                p = REF/(hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz')
                if sha_file(p)!=reference[row['id']]:
                    raise ValueError('Original development request file changed')
                with gzip.open(p,'rt') as handle:
                    import json
                    refs = json.load(handle)['lru64']['events']
            ctl.events.clear()
            records.request(row,trace,supp,state)
            data = core.replay_request(state,ctl,row,trace,supp,guard=guard)
            counts,contrib,details = native_fit(ctl,row,trace,data,refs)
            probe.append(details)
            if not development:
                if selected==50:
                    counts['natural'] = counts['paired'].copy()
                else:
                    new = core.replay_request(natural,weighted,row,trace,supp,guard=guard)
                    for old,event in zip(data['events'],new['events'],strict=True):
                        if any(old[k]!=event[k] for k in ('decode_step','target_layer','native_selected_experts')):
                            raise ValueError('Natural LRU event labels differ')
                        hit = (mask(event['predicted_experts'])&mask(event['native_selected_experts'])).bit_count()
                        same_row = (old['candidate'],old['candidate_source'])==(event['candidate'],event['candidate_source'])
                        counts['natural'][int(event['decode_step']==0), event['target_layer']-1] += (1,hit,hit==6,same_row,event['fallback_reason'] is not None)
            for name in names:
                stats[name].append(counts[name])
            for name in (*ARMS[:4],*ARMS[5:-1],*(f'shuffle{i}' for i in range(5))):
                errors[name].append(contrib[name])
            if i%4==0 or i==len(rows):
                atomic_json(ROOT/(phase+'.progress.json'),dict(requests=i,total=len(rows)))
                print(phase,i,len(rows),flush=True)
    if development:
        selected = write_weights(rows,stats)
    count = int(sum(a[0,1:,0].sum() for a in stats['paired']))
    if count != (126000 if development else 313325) or torch.cuda.is_initialized():
        raise ValueError('The frozen main population or replay device differs')
    out = ROOT/(phase+'.npz')
    probe_idx = np.repeat(np.arange(len(rows),dtype=np.int32),[len(a) for a in probe])
    budget(48<<20)
    np.savez_compressed(out, **{name:np.stack(rows) for name,rows in stats.items()},
                        **{'error_'+name:np.stack(rows) for name,rows in errors.items()},
                        diagnostic=np.concatenate(probe), diagnostic_request=probe_idx)
    if development:
        diagnostics = np.concatenate(probe)
        bins = {}
        for l in core.TARGETS:
            part = diagnostics[(diagnostics[:,0]>0)&(diagnostics[:,1]==l)]
            bins[str(l)] = [np.quantile(part[np.isfinite(part[:,c]),c],(.25,.5,.75)).tolist()
                            for c in (2,3)]
        atomic_json(ROOT/'bins.json',bins)
    atomic_json(ROOT/(phase+'.json'),{'phase':phase,'requests':[r['id'] for r in rows],
                'categories':[r['category'] for r in rows], 'data_sha256':sha_file(out),
                'cuda_initialized':torch.cuda.is_initialized(),'selected_attention_percent':selected,
                'confirmation_manifest_sha256':sha_file(TEST),'bins_sha256':sha_file(ROOT/'bins.json'),
                'main_events_l2_26':count,
                'source_sha256':sha_file(Path(__file__))})
