"""Self-contained INT8 trajectory banks with an exact decimal-byte limit.

All arrays for a representative use the same original Token row.  This module
selects and copies records; it never averages vectors or changes FP32 keys.
"""
from pathlib import Path
import io
import json

from .common import sha_file

BUDGET=500_000_000
LAYERS=tuple(range(2,27))
SHAPE_HIDDEN=2048
ROW_BYTES=2*27*2048+2*27*4+25*2*64*4+25
SCHEMA='deepseek-coarse-int8-fp32-v1'
ARRAYS=('values_a','values_m','scales','keys_a','keys_m','flags')
JSON_FILES=('coordinates.json','coverage.json')


def _json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')


def directory_bytes(folder):
    """Count every actual file; symlinks are never accepted as bank storage."""
    total=0
    for path in Path(folder).rglob('*'):
        if path.is_symlink():raise ValueError('A self-contained bank cannot contain symlinks')
        if path.is_file():total+=path.stat().st_size
    return total


def _array_shapes(n):
    return {'values_a':(n,27,2048),'values_m':(n,27,2048),'scales':(n,2,27),
            'keys_a':(25,n,64),'keys_m':(25,n,64),'flags':(25,n)}


def _array_dtypes():
    return {'values_a':'|i1','values_m':'|i1','scales':'<f4','keys_a':'<f4','keys_m':'<f4','flags':'|u1'}


def npy_header_bytes(n):
    """Use the installed NumPy writer's real v1 headers, including alignment."""
    import numpy as np
    total=0
    for name,shape in _array_shapes(n).items():
        stream=io.BytesIO()
        np.lib.format.write_array_header_1_0(stream,{'descr':_array_dtypes()[name],
            'fortran_order':False,'shape':shape})
        total+=len(stream.getvalue())
    return total


def capacity_estimate(budget=BUDGET,metadata_bytes=0):
    """Payload ceiling after supplied metadata; final validation remains exact.

    metadata_bytes must include coordinates, coverage and the final manifest.
    Callers must reserve it explicitly rather than call the ceiling guaranteed.
    """
    if type(budget) is not int or budget<1 or type(metadata_bytes) is not int or metadata_bytes<0:
        raise ValueError('Budget and metadata bytes must be nonnegative integer bytes')
    n=max(0,(budget-metadata_bytes)//ROW_BYTES)
    header=npy_header_bytes(n)
    n=max(0,(budget-metadata_bytes-header)//ROW_BYTES)
    return {'budget_bytes':budget,'row_payload_bytes':ROW_BYTES,'npy_header_bytes':npy_header_bytes(n),
        'reserved_metadata_bytes':metadata_bytes,'max_records':n,
        'estimated_bytes':n*ROW_BYTES+npy_header_bytes(n)+metadata_bytes,
        'scope':'Theoretical selected full-Token record capacity; exact directory accounting is required after write.'}


def _coordinates(rows):
    clean=[];seen=set()
    for row in rows:
        if not isinstance(row,dict):raise ValueError('Each source coordinate must be a dictionary')
        for field in ('request_id','domain','document_group'):
            if not isinstance(row.get(field),str) or not row[field]:raise ValueError('Missing source '+field)
        step=row.get('decode_step')
        if type(step) is not int or not 1<=step<=63:raise ValueError('Only real candidate endpoints u>=1 are stored')
        key=(row['request_id'],step)
        if key in seen:raise ValueError('Duplicate original request/Token coordinate')
        seen.add(key);clean.append(dict(row))
    return clean


def _selection(selected,n):
    if selected is None:selected=list(range(n))
    else:selected=list(selected)
    # NumPy integer indices are accepted, but floats and booleans are not.
    import numbers
    if any(not isinstance(i,numbers.Integral) or isinstance(i,bool) or not 0<=i<n for i in selected):
        raise ValueError('Selected source row index is invalid')
    selected=list(map(int,selected))
    if not selected or len(set(selected))!=len(selected):raise ValueError('Representatives must be nonempty unique original rows')
    return selected


def _sources(values_a,values_m,scales,keys,flags,n):
    import numpy as np
    sources={'values_a':values_a,'values_m':values_m,'scales':scales,'flags':flags}
    if isinstance(keys,dict):
        sources['keys_a']=keys.get('a');sources['keys_m']=keys.get('m',keys.get('old'))
    else:
        if getattr(keys,'shape',None)!=(25,n,2,64):raise ValueError('Combined source keys must be [25,N,2,64]')
        sources['keys_a']=keys[:,:,0,:];sources['keys_m']=keys[:,:,1,:]
    for name,shape in _array_shapes(n).items():
        x=sources[name]
        if not isinstance(x,np.ndarray) or x.shape!=shape or x.dtype!=np.dtype(_array_dtypes()[name]):
            raise ValueError('Original array shape/dtype differs: '+name)
    return sources


def _check_block(name,block):
    import numpy as np
    if name in ('values_a','values_m'):
        if np.any(block==-128):raise ValueError('Symmetric INT8 values must be in [-127,127]')
    elif name=='scales':
        if not np.isfinite(block).all() or np.any(block<=0):raise ValueError('FP32 value scales must be finite and positive')
    elif name in ('keys_a','keys_m') and not np.isfinite(block).all():
        raise ValueError('Source FP32 keys must use finite encoded rows, with validity in packed flags')


def _manifest_size(body,files_bytes):
    """The directory total includes its own final JSON digit count."""
    total=files_bytes
    for _ in range(16):
        body['directory_bytes']=total
        new=files_bytes+len(_json_bytes(body))
        if new==total:return total
        total=new
    raise RuntimeError('Manifest size failed to stabilize')


def _seal(folder,files,m,n,selection,coord_bytes,coverage_bytes,provenance,budget,role):
    for name,contents in (('coordinates.json',coord_bytes),('coverage.json',coverage_bytes)):
        path=folder/name;path.write_bytes(contents)
        files[name]={'sha256':sha_file(path),'bytes':len(contents)}
    body={'schema':SCHEMA,'passed':True,'bank_role':role,'records':m,'source_records':n,'target_layers':list(LAYERS),
        'row_payload_bytes':ROW_BYTES,'budget_bytes':budget,'directory_bytes':0,
        'selection_order':selection,'files':files,'provenance':provenance,
        'canonical_order':'request_id lexical, then actual decode_step',
        'granularity':'One real decode Token: all 27 attention and 27 FFN/MoE vectors, 25 paired target keys; no averaging.',
        'value_format':'Symmetric INT8 per 2048-vector; FP32 maxabs/127 scale; ties-to-even; decode to BF16.',
        'key_format':'Two original FP32 centered L2-unit score patterns; unchanged bytes.',
        'flags_format':'One uint8 per target/row: key-a, key-m, value-a, value-m each two bits.',
        'runtime_dependencies':'Only the files in this bank directory; provenance paths are audit metadata.'}
    actual=_manifest_size(body,directory_bytes(folder))
    if actual>budget:raise ValueError('NPY headers, coordinates, coverage and manifest exceed the bank byte budget')
    (folder/'manifest.json').write_bytes(_json_bytes(body))
    if directory_bytes(folder)!=actual:raise ValueError('Final bank directory byte accounting differs')
    return body


def _adopt(folder,sources,coordinates,selection,coord_bytes,coverage_bytes,provenance,budget,guard):
    import numpy as np
    if not folder.is_dir() or folder.is_symlink():raise ValueError('Adoption requires an existing real directory')
    if {p.name for p in folder.iterdir()}!={name+'.npy' for name in ARRAYS}:
        raise ValueError('Only the six newly built bank arrays may be adopted')
    if selection!=list(range(len(coordinates))) or coordinates!=sorted(coordinates,key=lambda r:(r['request_id'],r['decode_step'])):
        raise ValueError('Adoption requires the full original canonical row order')
    files={}
    for name in ARRAYS:
        path=folder/(name+'.npy');source=sources[name]
        disk=np.load(path,mmap_mode='r',allow_pickle=False)
        if (path.is_symlink() or not isinstance(source,np.memmap) or
                Path(source.filename).resolve()!=path.resolve() or source.offset!=disk.offset
                or source.shape!=disk.shape or source.dtype!=disk.dtype or source.strides!=disk.strides
                or not source.flags.c_contiguous):
            raise ValueError('Adopted input must be the exact complete named memmap: '+name)
        source.flush()
        if name in ('values_a','values_m','scales'):
            for start in range(0,len(coordinates),16):
                if guard is not None:guard()
                _check_block(name,source[start:start+16])
        else:
            for li in range(25):
                if guard is not None:guard()
                for start in range(0,len(coordinates),256):_check_block(name,source[li,start:start+256])
        files[path.name]={'sha256':sha_file(path),'bytes':path.stat().st_size,
            'shape':list(source.shape),'dtype':source.dtype.str}
    return _seal(folder,files,len(coordinates),len(coordinates),selection,coord_bytes,coverage_bytes,
        provenance,budget,'full_source')


def write_bank(folder,values_a,values_m,scales,keys,flags,coordinates,*,
               selected_rows=None,coverage=None,provenance=None,budget=BUDGET,guard=None,adopt_existing=False):
    """Export selected source rows without an all-bank copy or external values.

    keys accepts separate a/m (or a/old) [25,N,64] arrays or [25,N,2,64].
    scales are [N,2,27], in a/ffn order.  Source INT8 values must already use
    the frozen per-vector FP32 scale and ties-to-even quantizer.
    """
    import numpy as np
    if type(budget) is not int or budget<=0 or (not adopt_existing and budget>BUDGET):
        raise ValueError('Coarse budget cannot exceed 500,000,000 bytes')
    if adopt_existing and selected_rows is not None:raise ValueError('Adoption cannot apply representative selection')
    coordinates=_coordinates(coordinates);n=len(coordinates)
    sources=_sources(values_a,values_m,scales,keys,flags,n)
    selection=_selection(selected_rows,n)
    if (not isinstance(provenance,dict) or not isinstance(provenance.get('source_manifest_sha256'),str)
            or len(provenance['source_manifest_sha256'])!=64
            or any(c not in '0123456789abcdef' for c in provenance['source_manifest_sha256'])):
        raise ValueError('Source manifest SHA256 is required for representative provenance')
    # Keep the selection procedure's order separately; matching uses the frozen
    # request-ID/real-step ordering for deterministic ties.
    canonical=sorted(selection,key=lambda i:(coordinates[i]['request_id'],coordinates[i]['decode_step']))
    m=len(canonical);coord_rows=[dict(coordinates[i],source_row=i) for i in canonical]
    coord_bytes=_json_bytes({'coordinates':coord_rows})
    coverage_bytes=_json_bytes({} if coverage is None else coverage)
    minimum=m*ROW_BYTES+npy_header_bytes(m)+len(coord_bytes)+len(coverage_bytes)
    if minimum>budget:raise ValueError('Selected payload and metadata already exceed the coarse byte budget')
    if adopt_existing:
        return _adopt(Path(folder),sources,coordinates,selection,coord_bytes,coverage_bytes,provenance,budget,guard)
    destination=Path(folder);staging=destination.with_name(destination.name+'.partial')
    if destination.exists() and any(destination.iterdir()):raise FileExistsError('Completed or nonempty bank is preserved')
    if staging.exists():raise FileExistsError('Previous partial bank is preserved for diagnosis')
    staging.mkdir(parents=True)
    files={}
    try:
        for name,shape in _array_shapes(m).items():
            if guard is not None:guard()
            path=staging/(name+'.npy')
            out=np.lib.format.open_memmap(path,mode='w+',dtype=_array_dtypes()[name],shape=shape,version=(1,0))
            source=sources[name]
            if name in ('values_a','values_m','scales'):
                for start in range(0,m,16):
                    if guard is not None:guard()
                    rows=canonical[start:start+16];block=source[rows]
                    _check_block(name,block);out[start:start+len(rows)]=block
            else:
                for li in range(25):
                    if guard is not None:guard()
                    for start in range(0,m,256):
                        rows=canonical[start:start+256];block=source[li,rows]
                        _check_block(name,block);out[li,start:start+len(rows)]=block
            out.flush();del out
            files[path.name]={'sha256':sha_file(path),'bytes':path.stat().st_size,
                'shape':list(shape),'dtype':_array_dtypes()[name]}
        body=_seal(staging,files,m,n,selection,coord_bytes,coverage_bytes,provenance,budget,'coarse_representatives')
        # A compact file is not sufficient if its required Python metadata
        # pushes the actual in-memory bank data beyond the same coarse limit.
        opened=open_bank(staging,budget=budget);del opened
        if guard is not None:guard()
        if destination.exists():destination.rmdir()
        staging.replace(destination)
        return body
    except BaseException:
        # Keep partial evidence; no passed manifest is published to destination.
        raise


def _python_bytes(value,seen=None):
    """Recursive live metadata/header bytes; ndarray payload is counted once separately."""
    import sys
    import numpy as np
    if seen is None:seen=set()
    if id(value) in seen:return 0
    seen.add(id(value));size=sys.getsizeof(value)
    if isinstance(value,np.ndarray):
        if value.flags.owndata:size-=value.nbytes
        if getattr(value,'__dict__',None):size+=_python_bytes(vars(value),seen)
    elif isinstance(value,dict):
        size+=sum(_python_bytes(k,seen)+_python_bytes(v,seen) for k,v in value.items())
    elif isinstance(value,(list,tuple,set,frozenset)):
        size+=sum(_python_bytes(v,seen) for v in value)
    return size


def open_bank(folder,budget=BUDGET,*,load_coverage=False):
    """Verify every self-contained byte and return read-only mmap-backed arrays."""
    import numpy as np
    folder=Path(folder)
    if folder.is_symlink() or not folder.is_dir():raise ValueError('A real self-contained bank directory is required')
    expected={name+'.npy' for name in ARRAYS}|set(JSON_FILES)|{'manifest.json'}
    if {x.name for x in folder.iterdir()}!=expected or any(not p.is_file() or p.is_symlink() for p in folder.iterdir()):
        raise ValueError('Unexpected, missing or external bank files')
    body=json.loads((folder/'manifest.json').read_text())
    if (body.get('schema')!=SCHEMA or body.get('passed') is not True or body.get('target_layers')!=list(LAYERS)
            or type(body.get('records')) is not int or body['records']<1
            or type(body.get('source_records')) is not int or body['source_records']<body['records']
            or body.get('row_payload_bytes')!=ROW_BYTES or type(budget) is not int or budget<=0
            or type(body.get('budget_bytes')) is not int or not 0<body['budget_bytes']<=budget):
        raise ValueError('Coarse-bank schema, dimensions or budget identity differs')
    if body.get('bank_role') not in ('coarse_representatives','full_source'):
        raise ValueError('Bank role is missing')
    if body['bank_role']=='coarse_representatives' and body['budget_bytes']>BUDGET:
        raise ValueError('A coarse representative bank cannot exceed 500,000,000 bytes')
    actual=directory_bytes(folder)
    if actual!=body.get('directory_bytes') or actual>body['budget_bytes'] or actual>budget:
        raise ValueError('Actual coarse-bank directory exceeds or differs from its exact byte receipt')
    if set(body.get('files',{}))!=expected-{'manifest.json'}:raise ValueError('Bank file manifest is incomplete')
    arrays={}
    for name in sorted(expected-{'manifest.json'}):
        item=body['files'][name];path=folder/name
        if item.get('bytes')!=path.stat().st_size or item.get('sha256')!=sha_file(path):raise ValueError('Coarse file SHA/bytes differ: '+name)
        if name.endswith('.npy'):
            key=name[:-4];x=np.load(path,mmap_mode='r',allow_pickle=False)
            if (x.shape!=_array_shapes(body['records'])[key] or x.dtype!=np.dtype(_array_dtypes()[key])
                    or list(x.shape)!=item.get('shape') or x.dtype.str!=item.get('dtype') or not x.flags.c_contiguous):
                raise ValueError('Coarse array shape/dtype/order differs: '+name)
            arrays[key]=x
    coordinates=_coordinates(json.loads((folder/'coordinates.json').read_text())['coordinates'])
    if len(coordinates)!=body['records'] or coordinates!=sorted(coordinates,key=lambda r:(r['request_id'],r['decode_step'])):
        raise ValueError('Coarse coordinates lost their canonical original-row identity')
    selection=_selection(body.get('selection_order'),body.get('source_records',0))
    source_rows=[r.get('source_row') for r in coordinates]
    if any(type(i) is not int for i in source_rows) or sorted(source_rows)!=sorted(selection):
        raise ValueError('Selection provenance differs from canonical rows')
    provenance=body.get('provenance',{})
    if (not isinstance(provenance.get('source_manifest_sha256'),str) or len(provenance['source_manifest_sha256'])!=64
            or any(c not in '0123456789abcdef' for c in provenance['source_manifest_sha256'])):
        raise ValueError('Coarse source-manifest SHA is missing')
    coverage=(json.loads((folder/'coverage.json').read_text()) if load_coverage else
        {'path':str(folder/'coverage.json'),'bytes':body['files']['coverage.json']['bytes'],
         'sha256':body['files']['coverage.json']['sha256'],'loaded':False})
    result={'values_a':arrays['values_a'],'values_m':arrays['values_m'],'scales':arrays['scales'],
        'keys':{'a':arrays['keys_a'],'m':arrays['keys_m']},'flags':arrays['flags'],
        'coordinates':coordinates,'coverage':coverage,'manifest':body,'directory_bytes':actual,
        'array_storage_bytes':sum(x.nbytes for x in arrays.values()),'resident_metadata_bytes':0,
        'resident_data_bytes':0,'resident_budget_passed':False,'coverage_loaded':bool(load_coverage)}
    for _ in range(8):
        metadata=_python_bytes(result)
        if metadata==result['resident_metadata_bytes']:break
        result['resident_metadata_bytes']=metadata
        result['resident_data_bytes']=result['array_storage_bytes']+metadata
        limit=min(body['budget_bytes'],budget,BUDGET if body['bank_role']=='coarse_representatives' else budget)
        result['resident_budget_passed']=result['resident_data_bytes']<=limit
    if (body['bank_role']=='coarse_representatives' and not load_coverage
            and result['resident_data_bytes']>min(body['budget_bytes'],budget,BUDGET)):
        raise ValueError('Resident coarse arrays plus required Python metadata exceed the coarse byte budget')
    return result
