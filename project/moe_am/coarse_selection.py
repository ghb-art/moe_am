"""Exact, deterministic facility-location selection over real Token records.

Only historical query keys are read here. Each selected index identifies one
unaltered, paired source record; no values are averaged or synthesized. Scores
are tiled and discarded, so no request/Token-pair similarity matrix persists.
"""
from __future__ import annotations

import heapq
import numpy as np


def _key_views(keys):
    if isinstance(keys, dict):
        if set(keys) != {'a','m'}:
            raise ValueError('Expected precisely the two a/m key arrays')
        a,m = keys['a'],keys['m']
    elif isinstance(keys, tuple) and len(keys)==2:
        a,m = keys
    else:
        combined = np.asarray(keys)
        if combined.ndim!=4 or combined.shape[2]!=2:
            raise ValueError('Combined keys must have shape[layer,row,2,expert]')
        a,m = combined[:,:,0,:],combined[:,:,1,:]
    a,m = np.asarray(a),np.asarray(m)
    if a.dtype!=np.float32 or m.dtype!=np.float32 or a.ndim!=3 or m.shape!=a.shape:
        raise ValueError('Both key arrays must be original FP32[layer,row,expert]')
    if a.shape[0]<1 or a.shape[2]<1:
        raise ValueError('At least one target layer and expert coordinate is required')
    return a,m


class _Selection:
    def __init__(self,keys,valid,coords,request_ids,domains,*,document_groups=None,
                 layers=None,query_block=256,candidate_block=64,guard=None):
        self.a,self.m = _key_views(keys)
        self.l,self.n,self.e = self.a.shape
        self.valid = np.asarray(valid)
        if self.valid.shape!=(self.l,self.n) or self.valid.dtype!=np.bool_:
            raise ValueError('Validity must be a Boolean[layer,row] array')
        self.request_ids = [str(x) for x in request_ids]
        self.domains = [str(x) for x in domains]
        if len(self.request_ids)!=self.n or len(self.domains)!=self.n:
            raise ValueError('Request/domain labels must identify every source row')
        if any(not x for x in self.request_ids+self.domains):
            raise ValueError('Request/domain labels cannot be empty')
        self.domain_names = sorted(set(self.domains))
        if len(self.domain_names)!=3:
            raise ValueError('This study requires exactly three source domains')
        mapping = {}
        for rid,domain in zip(self.request_ids,self.domains):
            if rid in mapping and mapping[rid]!=domain:
                raise ValueError('A request cannot belong to multiple domains')
            mapping[rid] = domain
        if len(coords)!=self.n:
            raise ValueError('Coordinates must identify every source row')
        self.coords = []
        for i,coord in enumerate(coords):
            if isinstance(coord,dict):
                coord = (coord.get('request_id'),coord.get('decode_step'))
            if (not isinstance(coord,(tuple,list)) or len(coord)!=2
                    or str(coord[0])!=self.request_ids[i]
                    or not isinstance(coord[1],(int,np.integer)) or isinstance(coord[1],bool)
                    or not 1<=int(coord[1])<=63):
                raise ValueError('Expected original (request_id,decode_step1..63) coordinates')
            self.coords.append((str(coord[0]),int(coord[1])))
        if any(x>=y for x,y in zip(self.coords,self.coords[1:])):
            raise ValueError('Source coordinates must be unique and already canonical-sorted')
        if document_groups is None:
            self.groups = None
        else:
            self.groups = [str(x) for x in document_groups]
            if len(self.groups)!=self.n or any(not x for x in self.groups):
                raise ValueError('Document groups must identify every row')
            per_request = {}
            for rid,group in zip(self.request_ids,self.groups):
                if rid in per_request and per_request[rid]!=group:
                    raise ValueError('A request cannot change its document group')
                per_request[rid] = group
        self.layers = tuple(range(2,27)) if layers is None and self.l==25 else (
            tuple(range(self.l)) if layers is None else tuple(layers))
        if len(self.layers)!=self.l or len(set(self.layers))!=self.l:
            raise ValueError('Each physical target layer must have one unique label')
        if (type(query_block) is not int or query_block<1
                or type(candidate_block) is not int or candidate_block<1):
            raise ValueError('Positive fixed tile dimensions are required')
        self.qblock,self.cblock = query_block,candidate_block
        self.guard = guard if guard is not None else lambda:None
        self.weights = np.zeros((self.l,self.n),np.float64)
        self.best = np.zeros((self.l,self.n),np.float64)
        self.layer_population = []
        self._make_weights()
        self._check_valid_keys()
        self.eligible = np.flatnonzero(self.valid.any(axis=0))
        self.candidate_evaluations = 0

    def _make_weights(self):
        # An empty request/layer is absent, never a zero observation. Within
        # each layer/domain, all requests having valid rows receive equal mass.
        # A wholly missing domain/layer leaves its 1/(3*L) mass unobserved.
        for layer in range(self.l):
            self.guard()
            buckets = {domain:{} for domain in self.domain_names}
            for row in np.flatnonzero(self.valid[layer]):
                buckets[self.domains[row]].setdefault(self.request_ids[row],[]).append(int(row))
            counts = {}
            for domain,requests in buckets.items():
                counts[domain] = len(requests)
                for rows in requests.values():
                    self.weights[layer,rows] = 1./(self.l*3*len(requests)*len(rows))
            self.layer_population.append({'layer':self.layers[layer],
                'valid_queries':int(self.valid[layer].sum()),'valid_requests_by_domain':counts,
                'unobserved_domains':[d for d in self.domain_names if not counts[d]]})

    def _check_valid_keys(self):
        # Invalid rows may carry zeros/NaNs, but cannot enter a dot product.
        for layer in range(self.l):
            for start in range(0,self.n,self.qblock):
                self.guard()
                rows = np.flatnonzero(self.valid[layer,start:start+self.qblock])+start
                if not len(rows):continue
                for keys in (self.a,self.m):
                    x = np.asarray(keys[layer,rows],np.float64)
                    norm2 = np.einsum('ij,ij->i',x,x,dtype=np.float64,optimize=False)
                    if (not np.isfinite(x).all() or not np.isfinite(norm2).all()
                            or (norm2<=0).any() or (np.abs(np.sqrt(norm2)-1)>1e-4).any()):
                        raise ValueError('A valid key must be finite, nonzero and already L2-normalized')

    def _similarity(self,layer,queries,candidates):
        # Keep this exact path for both full and lazy gains. Input FP32 keys
        # are neither reprojected nor renormalized. FP64 arithmetic is confined
        # to construction; runtime lookup remains the existing numeric path.
        qa = np.asarray(self.a[layer,queries],np.float64)
        ca = np.asarray(self.a[layer,candidates],np.float64)
        score = np.einsum('ie,je->ij',qa,ca,dtype=np.float64,optimize=False)
        del qa,ca
        qm = np.asarray(self.m[layer,queries],np.float64)
        cm = np.asarray(self.m[layer,candidates],np.float64)
        score += np.einsum('ie,je->ij',qm,cm,dtype=np.float64,optimize=False)
        score *= .5
        if not np.isfinite(score).all():
            raise ValueError('Finite valid keys produced a nonfinite joint score')
        return score

    def gains(self,candidates):
        candidates = np.asarray(candidates,np.int64)
        result = np.zeros(len(candidates),np.float64)
        self.candidate_evaluations += len(candidates)
        for layer in range(self.l):
            self.guard()
            for qstart in range(0,self.n,self.qblock):
                queries = np.flatnonzero(self.valid[layer,qstart:qstart+self.qblock])+qstart
                if not len(queries):continue
                for cstart in range(0,len(candidates),self.cblock):
                    self.guard()
                    local = np.flatnonzero(self.valid[layer,candidates[cstart:cstart+self.cblock]])+cstart
                    if not len(local):continue
                    selected = candidates[local]
                    score = self._similarity(layer,queries,selected)
                    score += 1.;score *= .5
                    score -= self.best[layer,queries,None]
                    np.maximum(score,0.,out=score)
                    score *= self.weights[layer,queries,None]
                    # A fixed sequential row reduction avoids changing the
                    # reduction tree when lazy mode evaluates one column.
                    np.add.accumulate(score,axis=0,out=score)
                    result[local] += score[-1]
        return result

    def apply(self,candidate):
        for layer in range(self.l):
            if not self.valid[layer,candidate]:continue
            self.guard()
            for start in range(0,self.n,self.qblock):
                queries = np.flatnonzero(self.valid[layer,start:start+self.qblock])+start
                if not len(queries):continue
                score = self._similarity(layer,queries,[candidate])[:,0]
                score += 1.;score *= .5
                self.best[layer,queries] = np.maximum(self.best[layer,queries],score)

    def coverage(self,selected_indices):
        """Reassign by raw nearest cosine, including negative similarities.

        Reusing the existing best buffer keeps this O(L*N), not O(N*N). The
        empty objective baseline is intentionally different from missing
        coverage: an opposite-direction valid representative still owns a row.
        """
        selected = sorted(int(i) for i in selected_indices)
        rank = {int(i):n for n,i in enumerate(selected_indices)}
        self.best.fill(-np.inf)
        owner = np.full((self.l,self.n),-1,np.int32)
        rows = []
        layer_summary = []
        for layer in range(self.l):
            self.guard()
            candidates = np.asarray([i for i in selected if self.valid[layer,i]],np.int64)
            for qstart in range(0,self.n,self.qblock):
                queries = np.flatnonzero(self.valid[layer,qstart:qstart+self.qblock])+qstart
                if not len(queries):continue
                for cstart in range(0,len(candidates),self.cblock):
                    self.guard()
                    candidates_part = candidates[cstart:cstart+self.cblock]
                    score = self._similarity(layer,queries,candidates_part)
                    pos = np.argmax(score,axis=1)
                    best = score[np.arange(len(queries)),pos]
                    proposed = candidates_part[pos]
                    current = self.best[layer,queries]
                    old_owner = owner[layer,queries]
                    use = (best>current)|((best==current)&((old_owner<0)|(proposed<old_owner)))
                    self.best[layer,queries[use]] = best[use]
                    owner[layer,queries[use]] = proposed[use]
            for candidate in selected_indices:
                candidate = int(candidate)
                assigned = np.flatnonzero(owner[layer]==candidate)
                similarities = self.best[layer,assigned]
                weights = self.weights[layer,assigned]
                mass = float(weights.sum(dtype=np.float64))
                quantiles = np.quantile(similarities,[.05,.5,.95],method='linear') if len(assigned) else (None,None,None)
                rows.append({'layer':self.layers[layer],'source_row':candidate,'selection_rank':rank[candidate],
                    'coverage_count':int(len(assigned)),
                    'unique_requests':len({self.request_ids[i] for i in assigned}),
                    'unique_groups':None if self.groups is None else len({self.groups[i] for i in assigned}),
                    'cos_mean':float(similarities.mean(dtype=np.float64)) if len(assigned) else None,
                    'cos_min':float(similarities.min()) if len(assigned) else None,
                    'cos_max':float(similarities.max()) if len(assigned) else None,
                    'cos_p05':None if not len(assigned) else float(quantiles[0]),
                    'cos_median':None if not len(assigned) else float(quantiles[1]),
                    'cos_p95':None if not len(assigned) else float(quantiles[2]),
                    'weighted_coverage_mass':mass,
                    'weighted_cos_mean':float(np.sum(weights*similarities,dtype=np.float64)/mass) if mass else None})
            valid = self.valid[layer]
            layer_summary.append({**self.layer_population[layer],
                'assigned_queries':int(((owner[layer]>=0)&valid).sum()),
                'uncovered_queries':int(((owner[layer]<0)&valid).sum()),
                'invalid_source_rows':int((~valid).sum())})
        return {'coverage_rows':rows,'coverage_summary':{
            'layers':layer_summary,'assignment':'Nearest raw per-layer joint cosine; exact ties use canonical source coordinate',
            'frequency_usage':'Descriptive metadata only; never added to runtime query scores',
            'similarity_summary':'Unweighted raw cosine mean and linear p05/median/p95, plus explicit population-weighted mean',
            'self_coverage_allowed':True}}


def select_representatives(keys,valid,coords,request_ids,domains,capacity,*,
                           document_groups=None,layers=None,query_block=256,
                           candidate_block=64,guard=None,method='lazy'):
    """Select a deterministic greedy prefix; capacity counts whole source rows.

    ``keys`` accepts {'a':FP32[L,N,E], 'm':FP32[L,N,E]}, a two-array
    tuple, or a compatible FP32[L,N,2,E] array/view. No full key copy is made.
    Source coordinates must already be sorted (request_id,decode_step), u>=1;
    coordinate dictionaries with these two fields are also accepted.
    The caller enforces original source identity and held-out evaluation rules.

    ``method='full'`` is a small-data exact reference. Lazy mode uses only
    previous marginal gains as diminishing-return upper bounds; it does not
    prune candidates, approximate neighbors or stop at a zero marginal gain.
    This construction allows source records to cover themselves/same request.
    """
    if type(capacity) is not int or capacity<0:raise ValueError('Nonnegative row capacity required')
    if method not in ('lazy','full'):raise ValueError('Only exact lazy/full greedy are supported')
    engine = _Selection(keys,valid,coords,request_ids,domains,document_groups=document_groups,
        layers=layers,query_block=query_block,candidate_block=candidate_block,guard=guard)
    limit = min(capacity,len(engine.eligible))
    chosen = [];steps = [];objective = 0.;heap = []
    remaining = np.zeros(engine.n,np.bool_);remaining[engine.eligible] = True
    if limit and method=='lazy':
        gains = engine.gains(engine.eligible)
        heap = [(-float(gain),int(row),0) for row,gain in zip(engine.eligible,gains)]
        heapq.heapify(heap)
    for iteration in range(limit):
        engine.guard()
        if method=='full':
            candidates = np.flatnonzero(remaining)
            gains = engine.gains(candidates)
            position = int(np.argmax(gains))
            candidate,gain = int(candidates[position]),float(gains[position])
        else:
            while True:
                negative_upper,candidate,version = heapq.heappop(heap)
                if version==iteration:
                    gain = -negative_upper
                    break
                gain = float(engine.gains([candidate])[0])
                if gain>-negative_upper:
                    raise ArithmeticError('Marginal bound increased; exact lazy numeric contract is not satisfied')
                heapq.heappush(heap,(-gain,candidate,iteration))
        chosen.append(candidate);remaining[candidate] = False
        engine.apply(candidate);objective += gain
        steps.append({'selection_rank':iteration,'source_row':candidate,
            'coordinate':[engine.coords[candidate][0],engine.coords[candidate][1]],
            'gain':gain,'cumulative_gain':objective,'valid_layers':int(engine.valid[:,candidate].sum())})
    coverage = engine.coverage(chosen)
    return {'selected_indices':chosen,'selection_steps':steps,**coverage,
        'selection_summary':{'method':method,'requested_capacity':capacity,'selected_records':len(chosen),
            'eligible_candidates':int(len(engine.eligible)),'all_invalid_records':int(engine.n-len(engine.eligible)),
            'source_records':engine.n,'target_layers':list(engine.layers),'domains':engine.domain_names,
            'population_weight_mass':float(engine.weights.sum(dtype=np.float64)),
            'objective':objective,'candidate_gain_evaluations':engine.candidate_evaluations,
            'objective_definition':'Sum w*max(0,max_selected((joint_cosine+1)/2)); empty baseline0',
            'weighting':'Domain1/3, layer1/L, valid requests equal within domain/layer, valid Tokens equal within request/layer',
            'key_math':'Stored L2-normalized FP32 keys; separate FP64 dot products and equal branch mean; no re-normalization or clipping',
            'gain_math':'FP64, fixed source-row order and fixed query-block sequential reductions',
            'ties':'Canonical source coordinate, not selection frequency or selection order',
            'storage':'No NxN matrix; only tiled similarities and O(L*N+N) auxiliary arrays',
            'query_block':query_block,'candidate_block':candidate_block,
            'auxiliary_numeric_array_bytes':int(engine.weights.nbytes+engine.best.nbytes+engine.l*engine.n*4),
            'tile_shape_upper_bound':[min(query_block,engine.n),min(candidate_block,engine.n)],
            'stop_reason':'capacity_reached' if len(chosen)==capacity else 'eligible_candidates_exhausted'}}


def coverage_statistics(keys,valid,coords,request_ids,domains,selected_indices,*,
                        document_groups=None,layers=None,query_block=256,
                        candidate_block=64,guard=None):
    """Reassign an externally retained greedy prefix without selecting again."""
    engine = _Selection(keys,valid,coords,request_ids,domains,document_groups=document_groups,
        layers=layers,query_block=query_block,candidate_block=candidate_block,guard=guard)
    selected = list(selected_indices)
    if (len(set(selected))!=len(selected) or any(type(x) is not int or not 0<=x<engine.n
            or not engine.valid[:,x].any() for x in selected)):
        raise ValueError('Selected indices must be unique eligible original rows')
    return engine.coverage(selected)
