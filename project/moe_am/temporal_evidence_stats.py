"""Derived temporal evidence from sealed pair CSVs; no raw vectors or model."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math

REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
BRANCHES=('attention','moe')
LAYERS=tuple(range(1,27))
LAGS=(1,2,4,8,16,32)
STEPS=64
REQUESTS=100
BOOTSTRAPS=2000


def _sha(path,guard):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            guard();value.update(block)
    return value.hexdigest()


def _json(path):return json.loads(Path(path).read_text())


def _checked(path,want,guard):
    path=Path(path)
    if not want or path.is_symlink() or not path.is_file() or _sha(path,guard)!=want:
        raise ValueError('Sealed temporal source SHA differs: '+str(path))
    return path


def _mean(x,axis):
    import numpy as np
    valid=np.isfinite(x);count=valid.sum(axis=axis)
    total=np.where(valid,x,0.).sum(axis=axis,dtype=np.float64)
    out=np.full(np.shape(total),np.nan,np.float64)
    np.divide(total,count,out=out,where=count>0)
    return out,count


def _plain(x):
    x=float(x)
    return x if math.isfinite(x) else None


def _interval(values,indices):
    """Use exactly the saved request resamples, including missing requests."""
    import numpy as np
    bootstrap,_=_mean(values[indices],axis=1);valid=bootstrap[np.isfinite(bootstrap)]
    if not len(valid):return None,None,0
    bounds=np.quantile(valid,[.025,.975])
    return float(bounds[0]),float(bounds[1]),len(valid)


def different_id_mask(token_ids,steps=STEPS,lags=LAGS):
    """Keep t only when all six same-request past endpoint IDs differ from ID[t]."""
    import numpy as np
    ids=list(token_ids);mask=np.zeros(steps,bool)
    for t in range(max(lags)+1,min(len(ids),steps)):
        mask[t]=all(ids[t]!=ids[t-lag] for lag in lags)
    return mask


def aggregate(values,ids,different_masks,bootstrap_indices,origins,guard=lambda:None):
    """Input [request,branch,physical layer,lag,actual t], with NA preserved."""
    import numpy as np
    values=np.asarray(values,np.float64);indices=np.asarray(bootstrap_indices)
    shape=(len(ids),len(BRANCHES),len(LAYERS),len(LAGS),STEPS)
    if values.shape!=shape or different_masks.shape!=(len(ids),STEPS):raise ValueError('Temporal aggregation coordinates differ')
    if (indices.ndim!=2 or indices.shape[1]!=len(ids) or indices.dtype.kind not in 'iu'
            or (indices<0).any() or (indices>=len(ids)).any()):raise ValueError('Saved request-resampling indices differ')
    common=np.isfinite(values).all(axis=3);common[...,:max(LAGS)+1]=False
    request_rows=[];summary_rows=[];support_rows=[];raw_means=None
    for mode in ('all','different_id'):
        guard();mask=common.copy()
        if mode=='different_id':mask&=different_masks[:,None,None,:]
        layer_mean=np.full(shape[:-1],np.nan,np.float64)
        counts=mask.sum(axis=-1)
        for ri in range(len(ids)):
            guard()
            for bi in range(len(BRANCHES)):
                for li in range(len(LAYERS)):
                    selected=mask[ri,bi,li]
                    if selected.any():
                        block=values[ri,bi,li]
                        layer_mean[ri,bi,li]=block[:,selected].mean(axis=1,dtype=np.float64)
        means,valid_layers=_mean(layer_mean,axis=2)
        if mode=='all':raw_means=means.copy()
        for ri,rid in enumerate(ids):
            for bi,branch in enumerate(BRANCHES):
                good_layers=counts[ri,bi]>0;count_values=counts[ri,bi,good_layers]
                low=int(count_values.min()) if len(count_values) else 0
                high=int(count_values.max()) if len(count_values) else 0
                for ki,lag in enumerate(LAGS):
                    request_rows.append({'mode':mode,'branch':branch,'request_id':rid,'origin':origins[ri],
                        'lag':lag,'mean_cosine':_plain(means[ri,bi,ki]),'valid_layers':int(valid_layers[ri,bi,ki]),
                        'valid_current_positions_min':low,'valid_current_positions_max':high})
                for li,layer in enumerate(LAYERS):
                    selected=mask[ri,bi,li]
                    support_rows.append({'mode':mode,'branch':branch,'request_id':rid,'origin':origins[ri],
                        'layer':layer,'valid_layers':int(good_layers.sum()),'valid_current_positions':int(selected.sum()),
                        'original_common_positions':int(common[ri,bi,li].sum()),
                        'excluded_equal_id_positions':int((common[ri,bi,li]&~different_masks[ri]).sum()) if mode=='different_id' else 0,
                        'common_current_mask_hex':hex(sum(1<<int(t) for t in np.flatnonzero(selected)))})
        for bi,branch in enumerate(BRANCHES):
            for ki,lag in enumerate(LAGS):
                guard();point=means[:,bi,ki];valid=np.isfinite(point)
                low,high,reps=_interval(point,indices)
                summary_rows.append({'mode':mode,'branch':branch,'kind':'curve','lag':lag,
                    'mean_cosine':_plain(_mean(point,axis=0)[0]),'ci_low':low,'ci_high':high,
                    'valid_requests':int(valid.sum()),'missing_requests':len(ids)-int(valid.sum()),
                    'valid_bootstrap_replicates':reps})
            delta=means[:,bi,0]-means[:,bi,-1];valid=np.isfinite(delta)
            low,high,reps=_interval(delta,indices)
            summary_rows.append({'mode':mode,'branch':branch,'kind':'paired_delta','lag':None,
                'mean_delta':_plain(_mean(delta,axis=0)[0]),'ci_low':low,'ci_high':high,
                'positive_requests':int((delta[valid]>0).sum()),'negative_requests':int((delta[valid]<0).sum()),
                'equal_requests':int((delta[valid]==0).sum()),'valid_requests':int(valid.sum()),
                'missing_requests':len(ids)-int(valid.sum()),'valid_bootstrap_replicates':reps})
    return {'request_rows':request_rows,'summary_rows':summary_rows,'support_rows':support_rows,
        'raw_request_means':raw_means}


def analyze(source,guard=lambda:None):
    import numpy as np
    root=Path(source);root=root.parent if root.is_file() else root;tables=root/'tables'
    guard();seal_path=root/'analysis_complete.json';seal=_json(seal_path)
    if seal.get('passed') is not True:raise ValueError('Completed temporal analysis required')
    required=('analysis.json','all_legal_pairs.csv.gz','request_curves.csv','arrays.npz')
    for name in required:_checked(tables/name,seal.get('outputs',{}).get(name),guard)
    analysis=_json(tables/'analysis.json');ids=analysis.get('request_ids',[])
    if (analysis.get('passed') is not True or analysis.get('model_revision')!=REVISION or len(ids)!=REQUESTS
            or len(set(ids))!=len(ids) or analysis.get('layers')!=list(LAYERS) or analysis.get('lags')!=list(LAGS)
            or analysis.get('branches')!=list(BRANCHES)):
        raise ValueError('Original temporal scope or request-resampling order differs')
    manifest_path=root/'trace_manifest.json';_checked(manifest_path,analysis.get('manifest_sha256'),guard)
    manifest=_json(manifest_path)
    if manifest.get('passed') is not True or manifest.get('model_revision')!=REVISION:raise ValueError('Pinned source manifest differs')
    sources={str(r['id']):r for r in manifest.get('traces',[])}
    if len(manifest.get('traces',[]))!=REQUESTS or len(sources)!=REQUESTS or set(sources)!=set(ids):
        raise ValueError('Source request identities differ')
    different=np.zeros((REQUESTS,STEPS),bool);origins=[];metadata_binding={}
    for ri,rid in enumerate(ids):
        guard();item=sources[rid];metadata_path=_checked(item['metadata_path'],item.get('metadata_sha256'),guard)
        metadata=_json(metadata_path);n=item.get('n_decode');tokens=metadata.get('generated_token_ids')
        if (metadata.get('passed') is not True or metadata.get('id')!=rid or metadata.get('n_decode')!=n
                or type(n) is not int or not 0<=n<=STEPS or not isinstance(tokens,list) or len(tokens)<n+1
                or any(type(x) is not int or x<0 for x in tokens)):
            raise ValueError('Actual consumed decode Token IDs are not available from sealed generation metadata')
        # In the sealed source definition prefill predicts generated[0], and
        # decode d consumes generated[d].  No prompt/next-Token substitution.
        different[ri]=different_id_mask(tokens[:n]);origins.append(item['origin'])
        metadata_binding[rid]=item['metadata_sha256']
    with np.load(tables/'arrays.npz',allow_pickle=False) as archive:
        indices=np.array(archive['bootstrap_request_indices'],copy=True)
    if indices.shape!=(BOOTSTRAPS,REQUESTS):raise ValueError('The saved whole-request bootstrap grid differs')
    values=np.full((REQUESTS,len(BRANCHES),len(LAYERS),len(LAGS),STEPS),np.nan,np.float64)
    seen=np.zeros(values.shape,bool);ri_by_id={rid:i for i,rid in enumerate(ids)}
    bi_by_name={branch:i for i,branch in enumerate(BRANCHES)};li_by_layer={layer:i for i,layer in enumerate(LAYERS)}
    ki_by_lag={lag:i for i,lag in enumerate(LAGS)}
    parsed=valid_rows=nonfinite_rows=invalid_rows=0
    with gzip.open(tables/'all_legal_pairs.csv.gz','rt',newline='') as stream:
        for row in csv.DictReader(stream):
            parsed+=1
            if parsed%16_384==0:guard()
            rid=row['request_id'];branch=row['branch'];layer=int(row['layer']);lag=int(row['lag'])
            t=int(row['current_decode_step']);u=int(row['previous_decode_step'])
            if (rid not in ri_by_id or branch not in bi_by_name or layer not in li_by_layer or lag not in ki_by_lag
                    or u!=t-lag or not 1<=u<t<STEPS or t>=sources[rid]['n_decode']
                    or row.get('origin')!=sources[rid]['origin'] or row.get('valid') not in ('0','1')):
                raise ValueError('Pair CSV crosses a request, layer, lag or actual decode boundary')
            position=(ri_by_id[rid],bi_by_name[branch],li_by_layer[layer],ki_by_lag[lag],t)
            if seen[position]:raise ValueError('A legal temporal pair occurs more than once')
            seen[position]=True
            if row['valid']=='1':
                value=float(row['cosine']) if row['cosine'] else math.nan
                if math.isfinite(value):values[position]=value;valid_rows+=1
                else:nonfinite_rows+=1
            else:invalid_rows+=1
    result=aggregate(values,ids,different,indices,origins,guard)
    expected={}
    with (tables/'request_curves.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['scope']!='all_layers':continue
            key=(row['request_id'],row['branch'],int(row['lag']))
            if key in expected:raise ValueError('Duplicated original request-level curve')
            expected[key]=float(row['mean_cosine']) if row['mean_cosine'] else math.nan
    if len(expected)!=REQUESTS*len(BRANCHES)*len(LAGS):raise ValueError('Original request curve identity grid differs')
    maximum=0.
    for ri,rid in enumerate(ids):
        for bi,branch in enumerate(BRANCHES):
            for ki,lag in enumerate(LAGS):
                key=(rid,branch,lag)
                if key not in expected:raise ValueError('Original request-level raw curve is missing')
                actual=result['raw_request_means'][ri,bi,ki];reference=expected[key]
                if np.isfinite(actual)!=math.isfinite(reference):raise ValueError('Raw common-position missingness changed')
                if math.isfinite(reference):maximum=max(maximum,abs(float(actual)-reference))
    if maximum>1e-12:raise ValueError('Raw common-position request/layer aggregation differs from sealed curves')
    del result['raw_request_means']
    result['binding']={'model_revision':REVISION,'source_root':str(root),
        'source_analysis_complete_sha256':_sha(seal_path,guard),'source_analysis_identity':analysis.get('identity'),
        'source_manifest_sha256':analysis['manifest_sha256'],
        'source_files_sha256':{name:seal['outputs'][name] for name in required},'metadata_sha256':metadata_binding,
        'request_ids':ids,'request_origins':origins,'bootstrap_replicates':indices.shape[0],
        'bootstrap_indices_sha256':hashlib.sha256(indices.tobytes(order='C')).hexdigest(),
        'bootstrap_reused_without_resampling':True,'raw_request_max_abs_error':maximum,
        'pair_rows_read':parsed,'valid_pair_rows':valid_rows,'nonfinite_pair_rows':nonfinite_rows,'invalid_pair_rows':invalid_rows,
        'same_current_population':'Within request/branch/physical layer, t in33..63 must be valid for all six lags.',
        'different_id_population':'Additionally remove the entire current position if its consumed Token ID equals any of its six same-request past endpoint IDs.',
        'token_id_source':'Sealed metadata generated_token_ids[d] for decode d; no raw vector reads.',
        'interpretation':'All and different-ID populations have separate means and support; do not treat their difference as a paired effect on one unchanged population.'}
    guard();return result
