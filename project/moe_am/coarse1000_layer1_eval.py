"""Causal 26-layer CPU history adapter for the first-layer coarse study.

The persistent value axes are different: attention is physical 1..26 and
FFN/MoE is physical 0..25.  The old FineState uses a *shared* physical value
axis, so this adapter materializes a 0..26 in-memory view with explicitly
unused zero padding.  Those padding rows are never indexed by a target.
Importing this module performs no model loading, GPU work, or disk writes.
"""
from __future__ import annotations

TARGETS = tuple(range(1, 27))
ATTENTION_VALUES = tuple(range(1, 27))
FFN_VALUES = tuple(range(0, 26))
INTERNAL_VALUES = tuple(range(0, 27))
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCE_MANIFEST = '/opt/moe/data/results/deepseek_wildchat_coarse_v1/collection/build/trace_manifest_0800.json'


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def validate_disjoint(build, validation, *, expected_counts=(800,80)):
    """Reject all build/validation ID or document-group leakage, before replay."""
    for data,kind,count in ((build,'build',expected_counts[0]),
                            (validation,'validation',expected_counts[1])):
        _need(data.get('passed') is True and data.get('kind')==kind
              and data.get('model_revision')==REVISION and data.get('request_count')==count
              and len(data.get('traces',[]))==count,'Source split or model identity mismatch')
        ids=[r.get('id') for r in data['traces']]
        groups=[r.get('document_group') for r in data['traces']]
        _need(all(isinstance(x,str) and x for x in ids+groups) and len(set(ids))==count,
              'Invalid request or document group identity')
    ids=lambda d:{r['id'] for r in d['traces']}
    groups=lambda d:{r['document_group'] for r in d['traces']}
    _need(not ids(build)&ids(validation) and not groups(build)&groups(validation),
          'Build and validation IDs or document groups overlap')
    return {'build_requests':expected_counts[0], 'validation_requests':expected_counts[1],
            'request_overlap':0, 'document_group_overlap':0}


def _load_legacy_rows(coordinates, *, guard=lambda:None):
    """Load original paired values and preserve each native two-bit flag.

    The old exporter accepts only 0x55 and replaces flags with that constant.
    This loader permits canonical finite ZERO value states while requiring both
    keys VALID, checks actual source bits, and never mutates old archives.
    """
    from collections import defaultdict
    from pathlib import Path
    import numpy as np
    from .common import sha_file
    from .fine_sim_lru_state import _flags_valid, _key_valid, _raw_finite
    from .history_bitwidth_codec import raw_bf16
    from .wildchat_bank import _trace_keys

    ordered=sorted(coordinates,key=lambda c:(c['request_id'],c['decode_step']))
    pairs=[(r['request_id'],r['decode_step']) for r in ordered]
    _need(ordered and len(set(pairs))==len(ordered), 'Empty or duplicate original coordinates')
    n=len(ordered)
    a=np.empty((n,26,2048),np.uint16);m=np.empty_like(a)
    ka=np.empty((25,n,64),np.float32);km=np.empty_like(ka);flags=np.empty((25,n),np.uint8)
    paths=defaultdict(list)
    for i,row in enumerate(ordered):
        _need(type(row.get('decode_step')) is int and row['decode_step']>=1,
              'Original source must use a real decode position u>=1')
        paths[row['trace_path']].append((i,row))
    for raw_path,entries in paths.items():
        guard();path=Path(raw_path)
        expected=entries[0][1]['trace_sha256']
        _need(all(row['trace_sha256']==expected for _,row in entries),
              'One source path has conflicting SHA identities')
        _need(not path.is_symlink() and path.is_file() and sha_file(path)==expected,
              'Selected source trace SHA or path differs')
        av,mv=raw_bf16(path,'a'),raw_bf16(path,'ffn')
        _need(av.dtype==np.uint16 and mv.dtype==np.uint16 and av.ndim==3
              and av.shape[1:]==(26,2048) and mv.shape==av.shape,
              'Selected source BF16 physical axes differ')
        ak,mk,status=_trace_keys(path,len(av))
        for out,row in entries:
            u=row['decode_step'];_need(u<len(av),'Selected decode position is absent from source')
            _need(_flags_valid(status[u]).all(), 'Selected source contains invalid key/value flag')
            _need(_key_valid(ak[u]).all() and _key_valid(mk[u]).all(),
                  'Selected source contains nonfinite or zero key')
            _need(_raw_finite(av[u]).all() and _raw_finite(mv[u,:25]).all(),
                  'Selected source contains nonfinite required value')
            a[out]=av[u];m[out]=mv[u];ka[:,out]=ak[u];km[:,out]=mk[u]
            flags[:,out]=status[u]
        del av,mv,ak,mk,status
    return ordered,dict(keys_a=ka,keys_m=km,values_a=a,values_m=m,flags=flags)


def load_reference_bank(selection_path, supplement, *, source_manifest=SOURCE_MANIFEST,
                        old_prefix=False, guard=lambda:None):
    """Load only verified original trace rows, binding sidecar to coordinates.

    ``old_prefix`` selects the sealed old 2500-bank's first 1000 ranks before
    canonical ordering. The default accepts a completed new selection of no
    more than 1000 records. No source file or selection is modified.
    """
    from pathlib import Path
    from .common import read_json, sha_file
    from .coarse_frequency_eval import validate_selection
    guard()
    source_path=Path(source_manifest)
    _need(not source_path.is_symlink() and source_path.resolve(strict=True)==Path(SOURCE_MANIFEST).resolve(strict=True),
          'Expected the sealed 800-request WildChat build manifest')
    selection_path=Path(selection_path)
    _need(not selection_path.is_symlink() and selection_path.is_file(), 'Expected a regular selection index')
    source_sha=sha_file(source_path);selection_sha=sha_file(selection_path)
    selection=read_json(selection_path);source=read_json(source_path)
    rows=selection.get('representatives')
    _need(isinstance(rows,list) and selection.get('selected_count')==len(rows), 'Invalid selection count')
    if old_prefix:
        _need(len(rows)==2500 and all(type(r.get('selection_rank')) is int for r in rows),
              'Old baseline must be the full 2500-record ranked selection')
        ranked=sorted(rows,key=lambda r:r['selection_rank'])
        _need([r['selection_rank'] for r in ranked]==list(range(2500)), 'Old baseline rank sequence differs')
        selection=dict(selection,representatives=ranked[:1000],selected_count=1000)
    else:
        _need(1<=len(rows)<=1000, 'New coarse bank must contain 1..1000 records')
    ordered=validate_selection(selection,source,source_sha=source_sha)
    tensors_rows,legacy=_load_legacy_rows(ordered,guard=guard)
    _need(tensors_rows==ordered, 'Source tensors do not match canonical coordinates')
    arrays,meta=assemble_bank(legacy,supplement,ordered)
    guard()
    _need(source_sha==sha_file(source_path) and selection_sha==sha_file(selection_path),
          'Source identity changed during bank loading')
    meta.update(model_revision=REVISION, source_manifest_sha256=source_sha,
                selection_sha256=selection_sha, old_prefix=bool(old_prefix),self_contained=False)
    return arrays,ordered,meta


def assemble_bank(legacy, supplement, coordinates):
    """Merge source fields in canonical coordinate order; do not mutate them.

    legacy is the existing 2..26 bank: keys [25,N,E], a/m raw BF16 uint16
    [N,26,H] with physical value axis 1..26. supplement is already aligned
    to those *same* coordinates: a0/e keys [N,E], dense m0 raw BF16 [N,H],
    flags1 [N].  Metadata must explicitly name the source and destination axes.
    """
    import numpy as np
    from .fine_sim_lru_state import coordinate_key
    coords = tuple(coordinates)
    n = len(coords)
    _need(1 <= n <= 1000, 'Expected 1..1000 physical coarse records')
    ordered = [coordinate_key(x) for x in coords]
    _need(ordered == sorted(set(ordered)), 'Coordinates must be unique and canonical')
    _need(all(c.get('document_group') and c.get('request_id') and
              type(c.get('decode_step')) is int and c['decode_step'] >= 1
              for c in coords), 'All offline rows must be complete real decode positions u>=1')
    _need(tuple(supplement.get('coordinates', ())) == coords,
          'Layer1 supplement is not aligned with coarse coordinates')
    _need(tuple(supplement.get('attention_values_axis', ())) == ATTENTION_VALUES
          and tuple(supplement.get('legacy_ffn_values_axis', ())) == tuple(range(1, 27))
          and tuple(supplement.get('target_key_axis', ())) == TARGETS,
          'Explicit physical layer axis metadata differs')
    old = {k: np.asarray(legacy[k]) for k in ('keys_a', 'keys_m', 'values_a', 'values_m', 'flags')}
    _need(old['keys_a'].ndim == 3 and old['keys_a'].shape[:2] == (25, n), 'Invalid legacy a keys')
    experts = old['keys_a'].shape[2]
    _need(old['values_a'].ndim == 3 and old['values_a'].shape[:2] == (n, 26), 'Invalid legacy attention values')
    hidden = old['values_a'].shape[2]
    specs = {'keys_a': ((25,n,experts),np.dtype('float32')), 'keys_m': ((25,n,experts),np.dtype('float32')),
             'values_a': ((n,26,hidden),np.dtype('uint16')), 'values_m': ((n,26,hidden),np.dtype('uint16')),
             'flags': ((25,n),np.dtype('uint8'))}
    for name,(shape,dtype) in specs.items():
        _need(old[name].shape == shape and old[name].dtype == dtype, 'Legacy bank differs: '+name)
    extra = {k: np.asarray(supplement[k]) for k in ('keys_a1','keys_e1','dense_m0','flags_1')}
    for name,shape,dtype in (('keys_a1',(n,experts),np.float32),('keys_e1',(n,experts),np.float32),
                             ('dense_m0',(n,hidden),np.uint16),('flags_1',(n,),np.uint8)):
        _need(extra[name].shape == shape and extra[name].dtype == np.dtype(dtype), 'Invalid layer1 '+name)
    a = np.zeros((n,27,hidden),dtype=np.uint16)
    m = np.zeros((n,27,hidden),dtype=np.uint16)
    a[:,1:27] = old['values_a']       # physical 1..26
    m[:,0] = extra['dense_m0']       # physical 0 dense FFN
    m[:,1:26] = old['values_m'][:,:25]  # physical 1..25; m26 not needed
    keys_a = np.concatenate((extra['keys_a1'][None],old['keys_a']),axis=0)
    keys_m = np.concatenate((extra['keys_e1'][None],old['keys_m']),axis=0)
    flags = np.concatenate((extra['flags_1'][None],old['flags']),axis=0)
    arrays = dict(keys_a=keys_a,keys_m=keys_m,values_a=a,values_m=m,flags=flags)
    meta = dict(records=n, target_axis=TARGETS, stored_attention_axis=ATTENTION_VALUES,
                stored_ffn_axis=FFN_VALUES, internal_value_axis=INTERNAL_VALUES,
                padding_attention_layer0=True, padding_ffn_layer26=True,
                numeric_payload_bytes=sum(x.nbytes for x in arrays.values()),
                padding_bytes=int(a[:,0].nbytes + m[:,26].nbytes))
    return arrays, meta


def make_state(arrays, coordinates, *, mode='coarse_only', capacity=64):
    from .fine_sim_lru_state import FineState
    _need(mode in ('coarse_only','coarse_recent') and capacity == 64, 'Only coarse or FIFO64')
    return FineState(arrays, coordinates, mode=mode, capacity=capacity,
                     target_layers=TARGETS, value_layers=INTERNAL_VALUES)


class Predictor26:
    """Same native CPU query projection and gamma-only routing, now l=1..26."""
    def __init__(self, state, gate, module, provider):
        import numpy as np
        self.state = state
        self.native = module.Matcher(*provider, 32)
        key = np.empty((0,state.experts),np.float32)
        factor = np.empty(0,np.float32); flag = np.empty(0,np.uint8)
        empty = (key,key,factor,factor,flag,flag)
        for target in TARGETS:
            gamma, weight = gate.layers[target]
            self.native.add_layer(target,gamma,weight,empty,empty)

    def predict(self, target, z, query_a, query_m, *, request_id, group, step, cutoff):
        import torch
        _need(target in TARGETS, 'Invalid target')
        if any(not isinstance(v,torch.Tensor) or v.device.type != 'cpu'
               or v.dtype != torch.bfloat16 or v.numel() != self.state.hidden
               for v in (z,query_a,query_m)):
            raise ValueError('Only currently revealed native CPU BF16 vectors are legal')
        features = self.native.match(target,query_a,query_m,0)
        keys = features.keys.numpy()
        match = self.state.match(target-1,keys[0],keys[1],request_id=request_id,
                                 group=group,step=step,cutoff=cutoff)
        reason = next(('zero_query' if features.zero[i] else 'nonfinite_query'
                       for i in range(2) if not features.valid[i]),None)
        reason = reason or match['fallback_reason']
        selected = match if reason is None and match['coordinate'] is not None else None
        if selected is None:
            predicted,ids,finite = self.native.route(target,z,z,z,False)
        else:
            mv,av = self.state.values(selected,target)
            m = torch.from_numpy(mv).view(torch.bfloat16)
            a = torch.from_numpy(av).view(torch.bfloat16)
            predicted,ids,finite = self.native.route(target,z,m,a,True)
        if not finite:
            reason,selected = 'nonfinite_composed_state',None
        return {'ids':ids.tolist(),'state':predicted,
                'candidate':None if selected is None else selected['coordinate'],
                'source':None if selected is None else selected['source'],
                'publish_seq':None if selected is None else selected.get('publish_seq',0),
                'score':None if selected is None else selected['score'],
                'fallback_reason':reason,'raw_candidates':match['raw_candidates'],
                'valid_candidates':match['valid_candidates'],'query_keys':features.keys,
                'query_valid':tuple(bool(x) for x in features.valid),
                'query_zero':tuple(bool(x) for x in features.zero)}


class Request26:
    """Expose only revealed real branches and publish once per completed token."""
    def __init__(self,state,predictor,record,*,guard=lambda:None):
        import numpy as np
        import torch
        self.state,self.predictor,self.guard=state,predictor,guard
        self.id,self.group=str(record['id']),str(record['document_group'])
        self.category=str(record.get('category','unknown'))
        _need(self.id and self.group, 'Request ID and document group required')
        self.a=torch.zeros((27,state.hidden),dtype=torch.bfloat16)
        self.m=torch.zeros_like(self.a)
        self.ka=np.empty((26,state.experts),np.float32); self.km=np.empty_like(self.ka)
        self.valid=np.zeros((26,2),bool);self.zero=np.zeros_like(self.valid)
        self.step=None;self.last=-1;self.current={};self.predicted=set();self.closed=False

    def begin_token(self,step):
        self.guard()
        _need(not self.closed and self.step is None and type(step) is int and step==self.last+1 and step<64,
              'Token must begin consecutively and at most once')
        self.step=step;self.current={};self.predicted=set()
        self.valid.fill(False);self.zero.fill(False)

    def reveal(self,branch,layer,value):
        import torch
        self.guard(); branch='m' if branch=='ffn' else branch
        _need(self.step is not None and branch in ('e','a','m') and type(layer) is int,
              'Invalid branch reveal')
        key=(branch,layer)
        _need(key not in self.current and isinstance(value,torch.Tensor) and value.device.type=='cpu'
              and value.dtype==torch.bfloat16 and value.numel()==self.state.hidden,
              'Expected one unique CPU BF16 real branch')
        next_target=len(self.predicted)+1
        if branch == 'e':
            _need(layer == 0 and next_target == 1, 'Embedding is current input and available at start')
            self.current[key]=value.detach().reshape(-1).clone();return
        maximum = (next_target-1 if branch=='a' else next_target-2) if next_target<=26 else (26 if branch=='a' else 25)
        _need(0<=layer<=maximum and not (branch=='m' and layer==26), 'Future or unavailable branch')
        dst=(self.a if branch=='a' else self.m)[layer]
        dst.copy_(value.detach().reshape(-1));self.current[key]=dst

    def first(self,target,z):
        import torch
        self.guard()
        _need(self.step is not None and target==len(self.predicted)+1 and target in TARGETS,
              'Targets must be predicted exactly once in physical order')
        needed=(('a',target-1),('e',0) if target==1 else ('m',target-2))
        _need(all(x in self.current for x in needed), 'Query input has not been revealed')
        _need(('a',target) not in self.current and ('m',target-1) not in self.current,
              'Target outputs may not be revealed before prediction')
        if target == 1:
            _need(isinstance(z,torch.Tensor) and z.dtype==torch.bfloat16 and z.device.type=='cpu'
                  and z.numel()==self.state.hidden, 'Expected native CPU BF16 z0')
            real_z0=self.current['e',0]+self.current['a',0]
            _need(torch.equal(real_z0.view(torch.uint16),z.reshape(-1).view(torch.uint16)),
                  'z0 must be the BF16 sum of current embedding and a0')
        value=self.predictor.predict(target,z,*(self.current[x] for x in needed),
            request_id=self.id,group=self.group,step=self.step,cutoff=self.state.sequence)
        q=value['query_keys'];_need(tuple(q.shape)==(2,self.state.experts), 'Invalid query key shape')
        self.ka[target-1]=q[0].numpy();self.km[target-1]=q[1].numpy()
        self.valid[target-1]=value.pop('query_valid');self.zero[target-1]=value.pop('query_zero')
        self.predicted.add(target)
        return value

    def finish_token(self):
        import numpy as np
        import torch
        from .fine_sim_lru_state import _raw_finite
        from .history_bitwidth_codec import row_states
        self.guard()
        required={('e',0),('a',0)}|{('a',i) for i in range(1,27)}|{('m',i) for i in range(26)}
        _need(self.step is not None and self.predicted==set(TARGETS) and required.issubset(self.current),
              'Commit requires every true branch and every prediction')
        aa=self.a.view(torch.uint16).numpy();mm=self.m.view(torch.uint16).numpy()
        flags=row_states(self.valid[:,0],self.zero[:,0],self.valid[:,1],self.zero[:,1],
                         _raw_finite(aa[1:27]),_raw_finite(mm[0:26]))
        record=dict(a=aa,m=mm,keys_a=self.ka,keys_m=self.km,flags=flags)
        coordinate=dict(request_id=self.id,document_group=self.group,category=self.category,decode_step=self.step)
        result=self.state.commit(record,coordinate)
        self.last=self.step;self.step=None;self.current={};self.predicted=set()
        return result

    def end_request(self):
        _need(self.step is None,'Cannot finish a partial Token')
        self.closed=True


def score_event(predicted_ids, truth_ids):
    """Evaluator calls this only after predictor returns the sealed CPU IDs."""
    p=list(map(int,predicted_ids)); t=list(map(int,truth_ids))
    _need(len(p)==len(t)==6 and len(set(p))==len(set(t))==6 and
          all(0<=i<64 for i in p+t),'Expected two valid native Top-6 sets')
    overlap=len(set(p)&set(t))
    return {'recall_at_6':overlap/6,'exact_match':int(overlap==6)}


def replay_request(state, predictor, row, trace, supplement, *, source_schema='wildchat_validation',
                   guard=lambda:None):
    """Score one original decode request, publishing only complete true Tokens.

    Original WildChat validation uses a=1..26, ffn=1..26 and a separate
    dense_m0, plus router_residual=1..26 and native expert_ids=1..26. The
    optional oneahead schema is explicit; callers must not mix datasets.
    The independently produced supplement must
    be for exactly the same consumed IDs and provide true e/a0 and native m0,
    a1, z0, z1. Only this evaluator can see future arrays or true expert IDs.
    """
    import torch
    guard()
    _need(isinstance(trace,dict) and isinstance(supplement,dict), 'Expected original and supplemental traces')
    _need(source_schema in ('wildchat_validation','oneahead'), 'Unknown original trace schema')
    a,m,truth=trace['a'],trace['ffn'],trace['expert_ids']
    _need(isinstance(a,torch.Tensor) and a.ndim==3, 'Missing attention trace')
    count=int(a.shape[0]);h=state.hidden
    _need(0<=count<=64, 'At most 64 real decode steps')
    expected={'a':((count,26,h),torch.bfloat16),'ffn':((count,26,h),torch.bfloat16),
              'expert_ids':((count,26,6),torch.int64),
              'decode_steps':((count,),torch.int64),'input_token_ids':((count,),torch.int64)}
    if source_schema=='wildchat_validation':
        expected.update(dense_m0=((count,h),torch.bfloat16),router_residual=((count,26,h),torch.bfloat16))
        m0=trace['dense_m0'];z1=trace['router_residual'][:,0]
        def physical_m(step,layer):return m0[step] if layer==0 else m[step,layer-1]
    else:
        expected['source_z1']=((count,h),torch.bfloat16)
        m0=m[:,0];z1=trace['source_z1']
        def physical_m(step,layer):return m[step,layer]
    for k,(shape,dtype) in expected.items():
        x=trace[k];_need(isinstance(x,torch.Tensor) and x.device.type=='cpu' and x.dtype==dtype
                         and tuple(x.shape)==shape,'Invalid original trace field '+k)
    for k in ('embedding','attention_a0','dense_m0','residual_z0','attention_a1','residual_z1'):
        x=supplement[k];_need(isinstance(x,torch.Tensor) and x.device.type=='cpu'
                              and x.dtype==torch.bfloat16 and tuple(x.shape)==(count,h),
                              'Invalid supplemental field '+k)
    for k in ('decode_steps','input_token_ids'):
        x=supplement[k];_need(isinstance(x,torch.Tensor) and x.device.type=='cpu'
                              and x.dtype==torch.int64 and tuple(x.shape)==(count,)
                              and torch.equal(x,trace[k]),'Supplement coordinate mismatch '+k)
    _need(trace['decode_steps'].tolist()==list(range(count)), 'Original decode steps must be consecutive')
    for left,right in ((supplement['dense_m0'],m0),(supplement['attention_a1'],a[:,0]),
                       (supplement['residual_z1'],z1)):
        _need(torch.equal(left.contiguous().view(torch.uint16),right.contiguous().view(torch.uint16)),
              'Supplement differs bitwise from original real trace')
    request=Request26(state,predictor,row,guard=guard);events=[];updates=[]
    with torch.inference_mode():
        for step in range(count):
            guard();request.begin_token(step)
            e=supplement['embedding'][step];a0=supplement['attention_a0'][step]
            request.reveal('e',0,e);request.reveal('a',0,a0)
            z=e+a0
            _need(torch.equal(z.view(torch.uint16),supplement['residual_z0'][step].view(torch.uint16)),
                  'Rebuilt z0 differs from native replay')
            for target in TARGETS:
                if target>=2:
                    real_m=physical_m(step,target-2);real_a=a[step,target-2]
                    z=(z+real_m)+real_a
                    expected_z=(trace['router_residual'][step,target-2] if source_schema=='wildchat_validation'
                                else z1[step] if target==2 else None)
                    if expected_z is not None:
                        _need(torch.equal(z.view(torch.uint16),expected_z.view(torch.uint16)),
                              'Rebuilt residual differs from saved native residual')
                    request.reveal('m',target-2,real_m);request.reveal('a',target-1,real_a)
                value=request.first(target,z)
                # Native selected experts become visible to this evaluator only
                # after the prediction is sealed and expert IDs have returned.
                measured=score_event(value['ids'],truth[step,target-1].tolist())
                events.append(dict(request_id=request.id,category=request.category,decode_step=step,
                    target_layer=target,scope='first_decode' if step==0 else 'main',
                    predicted_experts=value['ids'],native_selected_experts=truth[step,target-1].tolist(),
                    recall_at_6=measured['recall_at_6'],exact_match=measured['exact_match'],
                    fallback_reason=value.get('fallback_reason'),score=value.get('score'),
                    candidate=value.get('candidate'),candidate_source=value.get('source'),
                    candidate_publish_seq=value.get('publish_seq'),legal_publish_cutoff=state.sequence))
            request.reveal('m',25,physical_m(step,25));request.reveal('a',26,a[step,25])
            updates.append(request.finish_token())
    request.end_request()
    _need(len(events)==26*count,'Incomplete prediction event set')
    return {'passed':True,'request_id':request.id,'decode_steps':count,
            'events':events,'updates':updates,'empty':count==0}


def summarize_request(row, events):
    """Layer means first; empty first/main scopes stay missing, never zero."""
    import statistics
    spans={'layer1':(1,), 'layers2_26':tuple(range(2,27)), 'layers1_26':TARGETS}
    by_layer=[];by_span=[]
    for scope in ('main','first_decode'):
        valid=[e for e in events if e['scope']==scope]
        for layer in TARGETS:
            part=[e for e in valid if e['target_layer']==layer]
            by_layer.append(dict(request_id=row['id'],category=row['category'],scope=scope,
                target_layer=layer,n_events=len(part),
                recall_at_6=statistics.mean(e['recall_at_6'] for e in part) if part else None,
                exact_match=statistics.mean(e['exact_match'] for e in part) if part else None,
                fallback_rate=statistics.mean(e['fallback_reason'] is not None for e in part) if part else None))
        for span,layers in spans.items():
            selected=[e for e in by_layer if e['scope']==scope and e['target_layer'] in layers and e['n_events']]
            by_span.append(dict(request_id=row['id'],category=row['category'],scope=scope,layer_span=span,
                n_events=sum(e['n_events'] for e in selected),valid_layers=len(selected),
                **{key:statistics.mean(e[key] for e in selected) if selected else None
                   for key in ('recall_at_6','exact_match','fallback_rate')}))
    return by_layer,by_span


def paired_bootstrap(old,new,categories,*,draws=2000,seed=17):
    """Request resampling within category; each category has equal weight."""
    import math
    import random
    import statistics
    _need(type(draws) is int and draws>0 and len(set(categories))==len(categories), 'Invalid bootstrap configuration')
    keys=lambda r:(r['request_id'],r['scope'],r['layer_span'])
    left={keys(r):r for r in old};right={keys(r):r for r in new}
    _need(len(left)==len(old) and len(right)==len(new) and set(left)==set(right), 'Pair identities differ')
    for k in left:
        _need(all(left[k][f]==right[k][f] for f in ('category','n_events','valid_layers')),
              'Paired request coverage differs')
    out=[]
    for scope in ('main','first_decode'):
        for span in ('layer1','layers2_26','layers1_26'):
            for metric in ('recall_at_6','exact_match','fallback_rate'):
                groups={}
                for cat in categories:
                    pairs=[(left[k][metric],right[k][metric]) for k in sorted(left)
                           if k[1:]==(scope,span) and left[k]['category']==cat
                           and left[k][metric] is not None and right[k][metric] is not None]
                    if pairs:groups[cat]=pairs
                if not groups:
                    out.append(dict(scope=scope,layer_span=span,metric=metric,baseline=None,candidate=None,
                                    difference=None,ci95_low=None,ci95_high=None,paired_requests=0));continue
                avg=lambda side:statistics.mean(statistics.mean(p[side] for p in ps) for ps in groups.values())
                baseline,candidate=avg(0),avg(1);rng=random.Random(seed);samples=[]
                for _ in range(draws):
                    samples.append(statistics.mean(statistics.mean(b-a for a,b in
                        (ps[rng.randrange(len(ps))] for _ in ps)) for ps in groups.values()))
                samples.sort()
                def q(f):
                    at=f*(len(samples)-1);lo,hi=math.floor(at),math.ceil(at)
                    return samples[lo]+(samples[hi]-samples[lo])*(at-lo)
                out.append(dict(scope=scope,layer_span=span,metric=metric,baseline=baseline,candidate=candidate,
                    difference=candidate-baseline,ci95_low=q(.025),ci95_high=q(.975),
                    paired_requests=sum(map(len,groups.values())),category_count=len(groups),draws=draws,seed=seed))
    return out
