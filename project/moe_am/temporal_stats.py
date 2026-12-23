"""Raw DeepSeek branch temporal cosine statistics; no prediction or routing."""
from pathlib import Path
import csv
import gzip
import json
import random
import struct
import time

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from . import temporal_spec as spec

BRANCHES=('attention','moe')
STEPS=64
REASONS=('valid','missing_current','initial_current','past_before_decode1',
         'missing_endpoint','nonfinite_current','nonfinite_past','zero_current','zero_past','nonfinite_cosine')
VALID,MISSING_CURRENT,INITIAL_CURRENT,PAST_BEFORE_ONE,MISSING_ENDPOINT,NONFINITE_CURRENT,NONFINITE_PAST,ZERO_CURRENT,ZERO_PAST,NONFINITE_COSINE=range(10)


def write_csv(path,fields,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);partial=path.with_suffix(path.suffix+'.partial')
    with partial.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    partial.replace(path)


def write_npz(path,**arrays):
    import numpy as np
    path=Path(path);partial=path.with_suffix(path.suffix+'.partial')
    with partial.open('wb') as stream:np.savez_compressed(stream,**arrays)
    partial.replace(path)


def available_mean(values,axis=0):
    """Missing observations stay missing; no zero imputation or warnings."""
    import numpy as np
    values=np.asarray(values,np.float64);valid=np.isfinite(values)
    count=valid.sum(axis=axis)
    total=np.where(valid,values,0.).sum(axis=axis,dtype=np.float64)
    result=np.full(np.shape(total),np.nan,np.float64)
    np.divide(total,count,out=result,where=count>0)
    return result,count


def plain(value):
    import math
    value=float(value)
    return value if math.isfinite(value) else None


def validate_steps(steps,positions=None):
    import numpy as np
    steps=np.asarray(steps)
    if (steps.ndim!=1 or steps.dtype.kind not in 'iu' or len(steps)>STEPS
            or (steps<0).any() or (steps>=STEPS).any() or (np.diff(steps)<=0).any()):
        raise ValueError('Original decode steps must be unique increasing integers in0..63')
    if positions is not None:
        positions=np.asarray(positions)
        if positions.shape!=steps.shape or positions.dtype.kind not in 'iu':raise ValueError('Absolute-position shape differs')
        if len(steps) and ((positions-steps)!=(positions[0]-steps[0])).any():
            raise ValueError('Decode and absolute positions disagree; do not join compressed row indices')
    return steps.astype(np.int64,copy=False)


def temporal_pairs(vectors,steps,lags=spec.LAGS):
    """One request/branch/physical layer, indexed by real decode positions."""
    import numpy as np
    steps=validate_steps(steps);x=np.asarray(vectors,np.float32)
    if x.ndim!=2 or len(x)!=len(steps):raise ValueError('Expected one real vector per recorded decode step')
    if not lags or any(type(k) is not int or k<=0 for k in lags):raise ValueError('Positive integer lags required')
    with np.errstate(invalid='ignore',over='ignore'):
        norms=np.sqrt(np.einsum('ij,ij->i',x,x,dtype=np.float64,optimize=False))
    finite=np.isfinite(x).all(axis=1)&np.isfinite(norms);zero=finite&(norms==0)
    index={int(t):i for i,t in enumerate(steps)}
    cosine=np.full((len(lags),STEPS),np.nan,np.float64)
    reason=np.full((len(lags),STEPS),MISSING_CURRENT,np.uint8)
    for ki,lag in enumerate(lags):
        left=[];right=[];times=[]
        for t,ti in index.items():
            if t==0:reason[ki,t]=INITIAL_CURRENT;continue
            u=t-lag
            if u<1:reason[ki,t]=PAST_BEFORE_ONE;continue
            if u not in index:reason[ki,t]=MISSING_ENDPOINT;continue
            ui=index[u]
            if not finite[ti]:reason[ki,t]=NONFINITE_CURRENT;continue
            if not finite[ui]:reason[ki,t]=NONFINITE_PAST;continue
            if zero[ti]:reason[ki,t]=ZERO_CURRENT;continue
            if zero[ui]:reason[ki,t]=ZERO_PAST;continue
            reason[ki,t]=VALID;times.append(t);left.append(ti);right.append(ui)
        if times:
            a,b=np.asarray(left,np.int64),np.asarray(right,np.int64)
            dot=np.einsum('ij,ij->i',x[a],x[b],dtype=np.float64,optimize=False)
            values=dot/(norms[a]*norms[b]);good=np.isfinite(values)
            for t,value,valid in zip(times,values,good):
                if valid:cosine[ki,t]=value
                else:reason[ki,t]=NONFINITE_COSINE
    common=np.all(reason==VALID,axis=0)
    return {'cosine':cosine,'reason':reason,'common':common,
        'finite_vectors':int(finite.sum()),'nonfinite_vectors':int((~finite).sum()),
        'zero_vectors':int(zero.sum()),'gapped_decode':bool(len(steps)>1 and (np.diff(steps)!=1).any())}


def sample_matrix(vectors,steps):
    """Descriptive same-token-coordinate matrix, with initial/diagonal masked."""
    import numpy as np
    steps=validate_steps(steps);x=np.asarray(vectors,np.float32)
    if x.ndim!=2 or len(x)!=len(steps):raise ValueError('Sample vector/position shape differs')
    with np.errstate(invalid='ignore',over='ignore'):
        norm=np.sqrt(np.einsum('ij,ij->i',x,x,dtype=np.float64,optimize=False))
    valid=np.isfinite(x).all(axis=1)&np.isfinite(norm)&(norm>0)&(steps>0)
    out=np.full((len(x),len(x)),np.nan,np.float64)
    indices=np.flatnonzero(valid)
    if len(indices):
        selected=x[indices].astype(np.float64)
        block=(selected@selected.T)/(norm[indices,None]*norm[None,indices])
        out[np.ix_(indices,indices)]=block
    np.fill_diagonal(out,np.nan)
    return out


def bootstrap_requests(request_means,iterations=2000,seed=spec.SEED,guard=None):
    """A single resampled request list drives every branch/layer/lag cell."""
    import numpy as np
    values=np.asarray(request_means,np.float64)
    if values.ndim!=4 or values.shape[0]<1:raise ValueError('Expected request/branch/layer/lag means')
    n=values.shape[0];rng=random.Random(seed)
    indices=np.asarray([[rng.randrange(n) for _ in range(n)] for _ in range(iterations)],np.uint16)
    request_all,request_layers=available_mean(values,axis=2)
    layer=np.full((iterations,*values.shape[1:]),np.nan,np.float64)
    overall=np.full((iterations,values.shape[1],values.shape[3]),np.nan,np.float64)
    for rep,selected in enumerate(indices):
        if guard is not None and rep%25==0:guard()
        layer[rep]=available_mean(values[selected],axis=0)[0]
        overall[rep]=available_mean(request_all[selected],axis=0)[0]
    return {'indices':indices,'by_layer':layer,'all_layers':overall,
        'request_all_layers':request_all,'request_valid_layers':request_layers}


def percentile_bounds(values):
    import numpy as np
    values=np.asarray(values,np.float64);valid=values[np.isfinite(values)]
    if not len(valid):return None,None,0
    bounds=np.quantile(valid,[.025,.975])
    return float(bounds[0]),float(bounds[1]),len(valid)


def _tensor(path,name):
    import numpy as np
    with Path(path).open('rb') as stream:
        header_length=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(header_length))
    if name not in header:raise ValueError('Missing required original tensor: '+name)
    info=header[name];dtype={'BF16':np.dtype('<u2'),'I64':np.dtype('<i8')}.get(info.get('dtype'))
    if dtype is None:raise ValueError('Unexpected original trace dtype: '+name)
    shape=tuple(info['shape']);start,end=info['data_offsets']
    if end-start!=int(np.prod(shape,dtype=np.int64))*dtype.itemsize:raise ValueError('Raw tensor extent differs')
    if not np.prod(shape):return np.empty(shape,dtype=dtype),info['dtype']
    return np.memmap(path,mode='r',dtype=dtype,offset=8+header_length+start,shape=shape),info['dtype']


def validate_manifest(manifest_path,expected_requests=100):
    manifest=read_json(manifest_path)
    if (manifest.get('model_key')!='deepseek' or manifest.get('model_revision')!=spec.REVISION
            or manifest.get('passed') is False):raise ValueError('Pinned DeepSeek raw source manifest required')
    layers=manifest.get('layers',[]);mapping={r['layer']:r for r in layers}
    if len(mapping)!=len(layers) or set(mapping)!=set(range(27)):
        raise ValueError('Physical layer0..26 identities must exist without renumbering')
    if mapping[0].get('ffn_type') not in ('dense','dense_ffn'):
        raise ValueError('Physical layer0 must be the separately excluded dense FFN')
    if any(mapping[l].get('ffn_type')!='moe' for l in spec.LAYERS):raise ValueError('Requested MoE physical layer missing')
    traces=sorted(manifest.get('traces',[]),key=lambda r:str(r['id']))
    if len(traces)!=expected_requests or len({str(r['id']) for r in traces})!=expected_requests:
        raise ValueError(f'Expected exactly{expected_requests} distinct committed request IDs')
    for row in traces:
        if (type(row.get('n_decode')) is not int or not 0<=row['n_decode']<=64
                or not isinstance(row.get('document_group'),str) or not row['document_group']
                or not isinstance(row.get('origin'),str) or not row['origin']):
            raise ValueError('Missing original length/group identity')
    return manifest,traces


def load_request(item):
    import numpy as np
    for path,key in (('trace_path','trace_sha256'),('metadata_path','metadata_sha256')):
        if sha_file(item[path])!=item[key]:raise ValueError('Original raw source SHA changed: '+str(item['id']))
    metadata=read_json(item['metadata_path'])
    if (str(metadata.get('id',metadata.get('request_id')))!=str(item['id'])
            or metadata.get('n_decode')!=item['n_decode']
            or metadata.get('document_group')!=item['document_group'] or metadata.get('passed') is False):
        raise ValueError('Original request metadata identity differs')
    raw={}
    for name in ('a','ffn'):
        value,dtype=_tensor(item['trace_path'],name)
        if dtype!='BF16' or tuple(value.shape)!=(item['n_decode'],27,2048):
            raise ValueError('Original BF16[D,27,2048] branch missing: '+str(item['id']))
        raw[name]=value
    steps,dtype=_tensor(item['trace_path'],'decode_steps')
    positions,pdtype=_tensor(item['trace_path'],'absolute_positions')
    if dtype!='I64' or pdtype!='I64' or steps.shape!=(item['n_decode'],) or positions.shape!=steps.shape:
        raise ValueError('Original decode position shape differs')
    steps=validate_steps(steps,positions)
    if len(steps) and 'prompt_length' in metadata and int(positions[0]-steps[0])!=metadata['prompt_length']:
        raise ValueError('Logical positions do not match the original prompt length')
    return raw,steps,np.asarray(positions,np.int64)


def _fp32(words):
    import numpy as np
    return (np.asarray(words,np.uint16).astype(np.uint32)<<16).view(np.float32)


def analyze(manifest_path,output_dir,lease=None,budget=None):
    import numpy as np
    root=Path(output_dir);budget=budget or spec.budget
    check_lease(lease);budget(64<<20);start=time.monotonic()
    manifest,traces=validate_manifest(manifest_path);n=len(traces)
    shape=(n,len(BRANCHES),len(spec.LAYERS),len(spec.LAGS))
    common_mean=np.full(shape,np.nan,np.float64);all_mean=np.full(shape,np.nan,np.float64)
    all_counts=np.zeros(shape,np.int64);common_counts=np.zeros(shape[:-1],np.int64)
    common_bits=np.zeros(shape[:-1],np.uint64)
    heat_sum=np.zeros((*shape[1:],STEPS),np.float64);heat_n=np.zeros(heat_sum.shape,np.int64)
    heat_reasons=np.zeros((*heat_sum.shape,len(REASONS)),np.int64)
    source_rows=[];legal_rows=[];support_rows=[];sample=None;sample_arrays={}
    tables=root/'tables';tables.mkdir(parents=True,exist_ok=True)
    pair_path=tables/'all_legal_pairs.csv.gz';partial=pair_path.with_suffix(pair_path.suffix+'.partial')
    pair_fields=('request_id','origin','branch','layer','lag','current_decode_step','previous_decode_step','cosine','valid','reason')
    pairs_written=0;roundoff=0
    with gzip.open(partial,'wt',newline='') as pair_stream:
        pair_writer=csv.DictWriter(pair_stream,fieldnames=pair_fields);pair_writer.writeheader()
        for ri,item in enumerate(traces):
            check_lease(lease);raw,steps,positions=load_request(item)
            rid=str(item['id']);origin=str(item.get('origin','unspecified'))
            source_rows.append({'request_id':rid,'document_group':item['document_group'],'origin':origin,
                'n_decode':item['n_decode'],'first_decode_step':int(steps[0]) if len(steps) else None,
                'last_decode_step':int(steps[-1]) if len(steps) else None,
                'gapped_decode':bool(len(steps)>1 and (np.diff(steps)!=1).any()),
                'trace_path':item['trace_path'],'trace_sha256':item['trace_sha256'],
                'metadata_path':item['metadata_path'],'metadata_sha256':item['metadata_sha256']})
            take_sample=sample is None and len(steps)>0
            if take_sample:
                sample={'request_id':rid,'origin':origin,'n_decode':len(steps),'decode_steps':steps.tolist(),
                    'trace_path':item['trace_path'],'trace_sha256':item['trace_sha256'],
                    'selection':'Lexicographically first complete valid source with D>0; no length/similarity selection',
                    'initial_decode_and_diagonal_masked':True}
            for bi,(branch,name) in enumerate(zip(BRANCHES,('a','ffn'))):
                for li,layer in enumerate(spec.LAYERS):
                    x=_fp32(raw[name][:,layer,:]);part=temporal_pairs(x,steps)
                    cosine,reason,common=part['cosine'],part['reason'],part['common']
                    valid=reason==VALID
                    heat_sum[bi,li]+=np.where(valid,cosine,0.);heat_n[bi,li]+=valid
                    for code in range(len(REASONS)):heat_reasons[bi,li,:,:,code]+=(reason==code)
                    common_counts[ri,bi,li]=int(common.sum())
                    common_bits[ri,bi,li]=sum(1<<int(t) for t in np.flatnonzero(common))
                    if common.any():common_mean[ri,bi,li]=cosine[:,common].mean(axis=1,dtype=np.float64)
                    for ki,lag in enumerate(spec.LAGS):
                        good=valid[ki];all_counts[ri,bi,li,ki]=int(good.sum())
                        if good.any():all_mean[ri,bi,li,ki]=cosine[ki,good].mean(dtype=np.float64)
                        counts=np.bincount(reason[ki],minlength=len(REASONS))
                        present=set(map(int,steps))
                        for t in map(int,steps):
                            if t<1 or t-lag<1 or t-lag not in present:continue
                            code=int(reason[ki,t]);pair_writer.writerow({'request_id':rid,'origin':origin,'branch':branch,
                                'layer':layer,'lag':lag,'current_decode_step':t,'previous_decode_step':t-lag,
                                'cosine':plain(cosine[ki,t]),'valid':int(code==VALID),'reason':REASONS[code]})
                            pairs_written+=1
                        roundoff+=int((np.abs(cosine[ki,good])>1).sum())
                        legal_rows.append({'request_id':rid,'origin':origin,'branch':branch,'layer':layer,'lag':lag,
                            'grid_positions':STEPS,'observed_current_positions':len(steps),
                            'raw_legal_pairs':int(counts[VALID]+counts[NONFINITE_CURRENT:].sum()),
                            'valid_pairs':int(good.sum()),'mean_cosine':plain(all_mean[ri,bi,li,ki]),
                            **{name:int(counts[i]) for i,name in enumerate(REASONS) if i!=VALID}})
                    support_rows.append({'request_id':rid,'origin':origin,'branch':branch,'layer':layer,
                        'common_positions':int(common.sum()),'common_position_bits_hex':hex(int(common_bits[ri,bi,li])),
                        'finite_vectors':part['finite_vectors'],'nonfinite_vectors':part['nonfinite_vectors'],
                        'zero_vectors':part['zero_vectors'],'gapped_decode':part['gapped_decode']})
                    if take_sample and layer in spec.PANELS:sample_arrays[f'{branch}_{layer}']=sample_matrix(x,steps)
            del raw
    partial.replace(pair_path)
    check_lease(lease);boot=bootstrap_requests(common_mean,guard=lambda:check_lease(lease))
    heat=np.full(heat_sum.shape,np.nan,np.float64);np.divide(heat_sum,heat_n,out=heat,where=heat_n>0)
    layer_mean,layer_n=available_mean(common_mean,axis=0)
    all_curve,all_n=available_mean(boot['request_all_layers'],axis=0)
    curves=[];request_curves=[];heat_rows=[]
    for bi,branch in enumerate(BRANCHES):
        for ki,lag in enumerate(spec.LAGS):
            low,high,reps=percentile_bounds(boot['all_layers'][:,bi,ki])
            curves.append({'scope':'all_layers','branch':branch,'layer':None,'lag':lag,
                'mean_cosine':plain(all_curve[bi,ki]),'ci_low':low,'ci_high':high,
                'valid_requests':int(all_n[bi,ki]),'missing_requests':n-int(all_n[bi,ki]),'valid_bootstrap_replicates':reps})
            for ri,item in enumerate(traces):
                request_curves.append({'request_id':str(item['id']),'origin':str(item.get('origin','unspecified')),
                    'scope':'all_layers','branch':branch,'layer':None,'lag':lag,
                    'mean_cosine':plain(boot['request_all_layers'][ri,bi,ki]),
                    'support':int(boot['request_valid_layers'][ri,bi,ki])})
        for li,layer in enumerate(spec.LAYERS):
            for ki,lag in enumerate(spec.LAGS):
                low,high,reps=percentile_bounds(boot['by_layer'][:,bi,li,ki])
                curves.append({'scope':'physical_layer','branch':branch,'layer':layer,'lag':lag,
                    'mean_cosine':plain(layer_mean[bi,li,ki]),'ci_low':low,'ci_high':high,
                    'valid_requests':int(layer_n[bi,li,ki]),'missing_requests':n-int(layer_n[bi,li,ki]),'valid_bootstrap_replicates':reps})
                for ri,item in enumerate(traces):
                    request_curves.append({'request_id':str(item['id']),'origin':str(item.get('origin','unspecified')),
                        'scope':'physical_layer','branch':branch,'layer':layer,'lag':lag,
                        'mean_cosine':plain(common_mean[ri,bi,li,ki]),'support':int(common_counts[ri,bi,li])})
                for t in range(STEPS):
                    heat_rows.append({'branch':branch,'layer':layer,'lag':lag,'current_decode_step':t,
                        'previous_decode_step':t-lag,'mean_cosine':plain(heat[bi,li,ki,t]),
                        'valid_requests':int(heat_n[bi,li,ki,t]),'total_requests':n,
                        **{name:int(heat_reasons[bi,li,ki,t,i]) for i,name in enumerate(REASONS) if i!=VALID}})
    budget(32<<20)
    for name,rows in (('source_manifest.csv',source_rows),('all_legal_summary.csv',legal_rows),
        ('common_support.csv',support_rows),('request_curves.csv',request_curves),('curves.csv',curves),('heatmap_cells.csv',heat_rows)):
        write_csv(tables/name,list(rows[0]) if rows else [],rows)
    write_npz(tables/'arrays.npz',common_means=common_mean,all_legal_means=all_mean,
        all_legal_counts=all_counts,common_counts=common_counts,common_position_bits=common_bits,
        heatmap_mean=heat,heatmap_valid_requests=heat_n,heatmap_reason_counts=heat_reasons,
        request_all_layers=boot['request_all_layers'],request_valid_layers=boot['request_valid_layers'],
        bootstrap_request_indices=boot['indices'],bootstrap_by_layer=boot['by_layer'],bootstrap_all_layers=boot['all_layers'])
    write_npz(tables/'example.npz',decode_steps=np.asarray(sample['decode_steps'] if sample else [],np.int64),**sample_arrays)
    summary={'passed':True,'model_key':'deepseek','model_revision':spec.REVISION,'requests':n,
        'request_ids':[str(x['id']) for x in traces],'request_origins':[str(x.get('origin','unspecified')) for x in traces],
        'decode_steps_total':sum(x['n_decode'] for x in traces),'layers':list(spec.LAYERS),'panels':list(spec.PANELS),
        'lags':list(spec.LAGS),'branches':list(BRANCHES),'reason_codes':list(REASONS),'sample':sample,
        'vector_precision':'Original BF16 bit patterns converted to FP32; products, dot and norms accumulated in FP64',
        'metric':'Signed cosine; nonfinite and exact zero norms invalid; no epsilon substitution or unit-normalized saved values',
        'heatmap_population':'At each actual current t, equal request weight among legal finite nonzero pairs with both endpoints>=1',
        'curve_population':'Same current positions for all six lags within each request/branch/physical layer; all-layer curve averages layers within request first',
        'bootstrap':'2000 whole-request resamples, seed17, one shared index list across every branch/layer/lag; missing stays NA',
        'bootstrap_replicates':2000,'main_current_minimum':max(spec.LAGS)+1,
        'all_legal_pair_rows':pairs_written,'cosine_roundoff_overshoot_count':roundoff,
        'sample_population':'Single preselected request only, descriptive; initial decode row/column and diagonal masked',
        'all_layer_curves':[row for row in curves if row['scope']=='all_layers'],
        'valid_common_request_layers':int((common_counts>0).sum()),
        'no_common_request_layers':int((common_counts==0).sum()),
        'gapped_requests':sum(row['gapped_decode'] for row in source_rows),
        'analysis_source_sha256':sha_file(Path(__file__)),'manifest_sha256':sha_file(manifest_path),
        'statistical_scope':'Descriptive temporal output relation on these100 requests; not prediction, causality or throughput evidence',
        'wall_seconds':time.monotonic()-start,'at':now()}
    config=root/'run_config.json'
    if config.exists():summary['identity']=read_json(config).get('identity')
    names=('source_manifest.csv','all_legal_pairs.csv.gz','all_legal_summary.csv','common_support.csv','request_curves.csv','curves.csv',
           'heatmap_cells.csv','arrays.npz','example.npz','analysis.json')
    atomic_json(tables/'analysis.json',summary)
    check_lease(lease)
    atomic_json(root/'analysis_complete.json',{'passed':True,'manifest_sha256':sha_file(manifest_path),
        'analysis_source_sha256':sha_file(Path(__file__)),'outputs':{name:sha_file(tables/name) for name in names},
        'requests':n,'identity':summary.get('identity'),'at':now()})
    return summary
