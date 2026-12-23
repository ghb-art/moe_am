"""Verify sealed paper1600 streams and publish descriptive CPU-only reports.

This module never starts or admits a GPU worker. Manifest schema is documented
in ``manifest_contract()``. Formal results are refused if any required flow,
owner release proof, hash, native route or generation identity is missing.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile

from .common import read_json, sha_file
from . import paper1600_reference as reference, paper1600_stream as stream
from .paper_wildchat_events import unpack
from . import paper_wildchat_stats as stats

ARMS = ('demand', 'local', 'fate')
SCOPES = {'main': (1600, 200), 'repeat80': (80, 10), 'ablation16': (16, 2)}
RUNS = {'main': ('full',), 'repeat80': ('0', '1', '2'), 'ablation16': ('warm', 'cold')}
METRICS = ('request_ms', 'prefill_ms', 'decode_ms_per_token', 'text_ready_ms', 'tail_drain_ms',
           'decode_tokens_per_second',
           'demand_copies', 'prefetch_copies', 'transfer_payload_bytes', 'demand_acquire_ms',
           'demand_transfer_sync_ms', 'copy_stream_ms', 'prediction_core_ms', 'enqueue_ready_ms',
           'prediction_core_ms_per_call', 'enqueue_ready_ms_per_call', 'cpu_rss_bytes',
           'prediction_core_p95_ms', 'enqueue_ready_p95_ms',
           'cpu_pss_bytes', 'cpu_peak_rss_bytes', 'gpu_allocated_bytes', 'gpu_reserved_bytes',
           'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes', 'gpu_sampled_peak_bytes',
           'pinned_expert_bytes')


def manifest_contract():
    return {'schema':'paper1600-report-input-v1', 'config_path':'absolute config.json',
      'config_sha256':'SHA256', 'rows':{s:{'path':'absolute JSONL','sha256':'SHA256'} for s in SCOPES},
      'reference':{s:{'directory':'accuracy scope path','complete_sha256':'SHA256',
                      'owner':'owner receipt JSON path','owner_sha256':'SHA256'} for s in SCOPES},
      'system':{s:{r:{a:{'directory':'stream arm directory','owner':'owner receipt JSON path',
                                  'owner_sha256':'SHA256'} for a in ARMS} for r in RUNS[s]} for s in SCOPES},
      'diagnostic':{a:{'directory':'diagnostic arm directory','owner':'owner receipt JSON path',
                                'owner_sha256':'SHA256'} for a in ARMS},
      'profile':{a:{'owner':'profile owner JSON path','owner_sha256':'SHA256',
                    'summary':'profile summary JSON path','summary_sha256':'SHA256',
                    'trace':'compressed trace path','trace_sha256':'SHA256'} for a in ARMS},
      'owner_contract':'paper1600-stream-owner-v1 from paper1600_run_control; binds actual job, '
                       'launch, terminal, release, completion hint and committed stream hashes'}


def _need(ok, message):
    if not ok: raise ValueError(message)


def _regular(path):
    p = Path(path)
    _need(p.is_absolute() and not p.is_symlink() and p.is_file(), 'Missing/unsafe file: '+str(p))
    return p


def _hashed(path, expected):
    p = _regular(path)
    _need(isinstance(expected,str) and len(expected)==64 and sha_file(p)==expected,
          'Missing or changed SHA: '+str(p))
    return p


def _mean(v):
    a=[]
    for x in v:
        if x is None: continue
        _need(type(x) in (int,float) and math.isfinite(x), 'Non-finite statistic')
        a.append(float(x))
    return statistics.fmean(a) if a else None


def _finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def _rows(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _owner(item, cfg, scope, run, arm, source_identity):
    path=_hashed(item.get('owner',''), item.get('owner_sha256'))
    o=read_json(path)
    directory=Path(item['directory']).resolve(); stage=o.get('stage'); artifact=o.get('artifact')
    expected_run=({'full':'main_once','0':'repeat_round_01','1':'repeat_round_02',
                   '2':'repeat_round_03','warm':'ablation_warm','cold':'ablation_cold'}.get(run))
    _need(o.get('schema')=='paper1600-stream-owner-v1' and isinstance(stage,dict) and
          stage.get('scope')==scope and stage.get('arm')==arm and
          stage.get('run_id')==directory.parent.name and
          stage.get('kind')==('diagnostic' if run=='diagnostic' else 'system') and
          o.get('reference_scope')==scope and o.get('arm')==arm and
          o.get('run_id')==stage['run_id'] and o.get('cold')==stage.get('cold',False) and
          o.get('stream_id')==cfg['binding']['stream_id'] and
          o.get('config_sha256')==cfg['binding']['config_sha256'] and
          o.get('source_identity')==source_identity and
          o.get('stream_directory')==str(directory) and isinstance(artifact,dict) and
          artifact.get('path')==str(directory/'stream.json') and
          artifact.get('sha256')==sha_file(directory/'stream.json') and
          artifact.get('stream_identity')==cfg['identity'] and
          artifact.get('requests')==cfg['request_count'], 'Missing/invalid stream owner binding')
    if expected_run is not None:
        _need(stage['run_id']==expected_run and stage.get('cold') is (run=='cold'),
              'Owner method round or cache mode differs')
    job_path=_hashed(o.get('job_path',''),o.get('job_sha256'));job=read_json(job_path)
    from .common import digest
    _need(job.get('controller_stage')==stage and job.get('config_sha256')==o['config_sha256'] and
          job.get('stream_id')==o['stream_id'] and job.get('reference_scope')==scope and
          job.get('arm')==arm and job.get('run_id')==stage['run_id'] and
          job.get('identity')==digest({'stage':stage,'config':o['config_sha256'],'source':source_identity}),
          'Owner job differs')
    from .paper1600_run_control import _attempt
    proof=_attempt(o['attempt'],job_path)
    proof['worker.log']=sha_file(_regular(Path(o['attempt'])/'worker.log'))
    _need(proof==o.get('attempt_sha256'), 'Attempt identity, terminal or GPU release changed')
    hint=read_json(_hashed(o.get('worker_hint_path',''),o.get('worker_hint_sha256')))
    _need(str(job.get('completion_hint'))==o.get('worker_hint_path') and
          hint.get('nonce')==job.get('attempt_nonce') and hint.get('identity')==job.get('identity') and
          hint.get('stage')==stage.get('id') and hint.get('resources_closed') is True and
          hint.get('kind')==stage.get('kind') and hint.get('reference_scope')==scope and
          hint.get('stream_id')==o['stream_id'] and hint.get('arm')==arm and
          hint.get('completed')==cfg['request_count'], 'Worker completion hint differs')
    if stage.get('kind')=='system':
        from .paper1600_run_control import _timing_evidence
        timing=_timing_evidence(stage,hint,job,artifact)
        _need(timing==o.get('attempt_timing'), 'Owner attempt timing evidence differs')
    return o


def _reference_owner(item, cfg, rows, scope, config_sha, source_identity):
    from .common import digest
    from .paper1600_run_control import _attempt
    directory=Path(item['directory']).resolve()
    owner=read_json(_hashed(item.get('owner',''),item.get('owner_sha256')))
    stage=owner.get('stage');artifact=owner.get('artifact');order=reference.order_sha256([r['id'] for r in rows])
    _need(owner.get('schema')=='paper1600-stream-owner-v1' and isinstance(stage,dict) and
          stage.get('kind')=='reference' and stage.get('scope')==scope and
          owner.get('reference_scope')==scope and owner.get('config_sha256')==config_sha and
          owner.get('source_identity')==source_identity and owner.get('stream_id')==scope+':'+order and
          owner.get('stream_directory')==str(directory) and isinstance(artifact,dict) and
          artifact.get('path')==str(directory/'complete.json') and
          artifact.get('sha256')==item['complete_sha256'] and
          artifact.get('stream_identity')==cfg['identity'] and
          artifact.get('stream_sha256')==sha_file(directory/'stream.json') and
          artifact.get('requests')==len(rows), 'Reference owner identity differs')
    job_path=_hashed(owner.get('job_path',''),owner.get('job_sha256'));job=read_json(job_path)
    _need(job.get('controller_stage')==stage and job.get('config_sha256')==config_sha and
          job.get('reference_scope')==scope and job.get('stream_id')==owner['stream_id'] and
          job.get('identity')==digest({'stage':stage,'config':config_sha,'source':source_identity}),
          'Reference owner job differs')
    proof=_attempt(owner['attempt'],job_path)
    proof['worker.log']=sha_file(_regular(Path(owner['attempt'])/'worker.log'))
    _need(proof==owner.get('attempt_sha256'), 'Reference worker release evidence differs')
    hint=read_json(_hashed(owner.get('worker_hint_path',''),owner.get('worker_hint_sha256')))
    _need(str(job.get('completion_hint'))==owner.get('worker_hint_path') and
          hint.get('nonce')==job.get('attempt_nonce') and hint.get('identity')==job.get('identity') and
          hint.get('stage')==stage.get('id') and hint.get('resources_closed') is True and
          hint.get('kind')=='reference' and hint.get('reference_scope')==scope and
          hint.get('stream_id')==owner['stream_id'] and hint.get('completed')==len(rows),
          'Reference completion hint differs')
    commits=[]
    for start in range(0,len(rows),80):
        block=stream._block_path(directory,start,len(rows))
        _need(stream._read_completed(block,cfg['identity'],start,rows[start:start+80]) is not None,
              'Reference block is unsealed')
        commits.append(sha_file(block/'commit.json'))
    _need(artifact.get('commit_sha256')==commits, 'Reference owner commit receipts differ')


def _reference(root, rows, scope, expected, *, config_sha, rows_sha, source_sha):
    complete=_hashed(root/'complete.json',expected); done=read_json(complete)
    order=reference.order_sha256([r['id'] for r in rows]); hashes=done.get('request_metadata_sha256')
    _need(done.get('passed') is True and done.get('reference_scope')==scope and
          done.get('order_sha256')==order and done.get('stream_id')==scope+':'+order and
          done.get('request_count')==len(rows) and isinstance(hashes,dict) and
          set(hashes)=={r['id'] for r in rows}, 'Incomplete reference stream')
    cfg=read_json(_hashed(root/'stream.json',done.get('stream_configuration_sha256')))
    binding=done.get('scientific_binding')
    _need(isinstance(binding,dict) and cfg.get('binding')==binding and
          binding.get('config_sha256')==config_sha and binding.get('rows_sha256')==rows_sha and
          binding.get('source_sha256')==source_sha and binding.get('reference_scope')==scope and
          binding.get('order_sha256')==order and cfg.get('arm')=='local' and
          cfg.get('identity')==stream._identity('local',rows,binding),
          'Reference scientific source or data binding differs')
    out=[]
    for i,row in enumerate(rows):
        p=reference.request_folder(root,row['id'],i,len(rows)); mpath=_hashed(p/'metadata.json',hashes[row['id']]); m=read_json(mpath)
        _need(all(m.get(k)==row.get(k) for k in ('id','category','document_group','input_ids')) and
              m.get('stream_id')==scope+':'+order and m.get('reference_scope')==scope, 'Reference identity differs')
        _need(type(m.get('decode_steps')) is int and 0<=m['decode_steps']<=64 and
              isinstance(m.get('generated_token_ids'),list) and len(m['generated_token_ids'])==m['decode_steps']+1,
              'Reference decode and generation lengths differ')
        if scope=='ablation16':
            audit=m.get('audit');_need(isinstance(audit,dict) and audit.get('steps')==min(m['decode_steps'],8),
                                      'Missing preselected vector audit')
            _hashed(p/'audit.safetensors',audit.get('tensors_sha256'))
            _hashed(p/'audit_state_hashes.json',audit.get('state_hashes_sha256'))
        events={}
        for arm in ('local','fate'):
            blob=_hashed(p/(arm+'.pwc'),m.get(arm+'_pwc_sha256')).read_bytes()
            rid,cat,ee=unpack(blob)
            _need((rid,cat)==(row['id'],row['category']) and len(ee)==m['decode_steps']*26,
                  'Reference event coverage differs')
            events[arm]=ee
        _need([x['native_selected_experts'] for x in events['local']]==
              [x['native_selected_experts'] for x in events['fate']], 'Reference native routes differ')
        # NativeGateCapture hashes contiguous int64 expert IDs in physical order.
        import struct
        raw=b''.join(struct.pack('<q',v) for event in events['local'] for v in event['native_selected_experts'])
        out.append({'meta':m,'paths':{arm:str(p/(arm+'.pwc')) for arm in ('local','fate')},
                    'native_sha256':hashlib.sha256(raw).hexdigest()})
    return out


def _stream(item, rows, scope, run, arm, refs, *, config_sha, rows_sha, reference_sha, source_identity, diagnostic=False):
    root=Path(item.get('directory','')); _need(root.is_absolute() and not root.is_symlink() and root.is_dir(), 'Missing stream directory')
    cfg=read_json(_regular(root/'stream.json')); order=reference.order_sha256([r['id'] for r in rows])
    _need(cfg.get('schema')==stream.SCHEMA and cfg.get('arm')==arm and cfg.get('request_count')==len(rows) and
          cfg.get('block_size')==80 and cfg.get('binding',{}).get('stream_id')==scope+':'+order and
          cfg['binding'].get('order_sha256')==order and cfg['binding'].get('config_sha256')==config_sha and
          cfg['binding'].get('rows_sha256')==rows_sha and
          cfg['binding'].get('reference_complete_sha256')==reference_sha and
          cfg.get('identity')==stream._identity(arm,rows,cfg['binding']), 'Stream identity or order differs')
    cold=(scope=='ablation16' and run=='cold')
    _need(cfg['binding'].get('cold') is cold and cfg['binding'].get('cold_scope')==
          ('expert_slots_only; fine_history_remains_warm' if cold else 'none'), 'Cache lifecycle differs')
    owner=_owner(item,cfg,scope,run,arm,source_identity)
    out=[]; commit_hashes=[]
    for start in range(0,len(rows),80):
        folder=stream._block_path(root,start,len(rows)); chunk=rows[start:start+80]
        rec=stream._read_completed(folder,cfg['identity'],start,chunk)
        _need(rec is not None, 'Unsealed 80-request block')
        commit_hashes.append(sha_file(folder/'commit.json'))
        for offset,row in enumerate(chunk):
            i=start+offset; path=folder/('requests/%04d/summary.json'%i)
            _need(('requests/%04d/summary.json'%i) in rec['files'], 'Summary not bound by commit')
            val=read_json(_regular(path)); meta=refs[i]['meta']
            _need(val.get('request_id')==row['id'] and val.get('category')==row['category'] and
                  val.get('document_group')==row['document_group'] and val.get('arm')==arm and
                  val.get('decode_steps')==meta['decode_steps'] and
                  val.get('generated_token_ids')==meta['generated_token_ids'] and
                  val.get('stop_reason')==meta['stop_reason'] and
                  val.get('native_expert_sha256')==refs[i]['native_sha256'], 'System/native request differs')
            for key in ('request_ms','prefill_ms','text_ready_ms','tail_drain_ms'):
                _need(_finite(val.get(key)) and val[key]>=0,'Invalid request timing '+key)
            steps=val['decode_steps']; d=val.get('decode_ms')
            _need((steps==0 and d is None) or (steps>0 and _finite(d) and d>=0),'Invalid decode timing')
            if arm!='demand':
                name='requests/%04d/predictions.pwc'%i
                _need(name in rec['files'], 'Missing committed prediction events')
                rid,cat,events=unpack(_regular(folder/name).read_bytes())
                _,_,expected=unpack(_hashed(refs[i]['paths'][arm],refs[i]['meta'][arm+'_pwc_sha256']).read_bytes())
                _need((rid,cat)==(row['id'],row['category']) and len(events)==len(expected), 'System prediction coverage differs')
                fields=('predicted_experts','native_selected_experts','candidate','fallback_reason','candidate_source',
                        'candidate_publish_seq','legal_publish_cutoff')
                _need(all(all(a[k]==b[k] for k in fields) for a,b in zip(events,expected)),
                      'Online prediction differs from paired reference')
                name='requests/%04d/prediction_times.json.gz'%i
                _need(name in rec['files'], 'Missing committed prediction timings')
                with gzip.open(_regular(folder/name),'rt') as f: times=json.load(f)
                _need(isinstance(times,list) and len(times)==steps*26, 'Prediction timing coverage differs')
                core=[]; ready=[]
                for j,t in enumerate(times):
                    _need(isinstance(t,list) and len(t)==6 and t[:2]==[j//26,j%26+1] and
                          all(type(v) is int and v>=0 for v in t[2:]) and t[3]<=t[4]<=t[5],
                          'Invalid prediction timing event')
                    core.append(t[2]/1e6);ready.append((t[5]-t[3])/1e6)
                val['prediction_core_p95_ms']=stats._percentile(core,.95) if core else None
                val['enqueue_ready_p95_ms']=stats._percentile(ready,.95) if ready else None
            if diagnostic:
                name='requests/%04d/diagnostic.json.gz'%i
                _need(name in rec['files'], 'Missing committed diagnostic')
                with gzip.open(_regular(folder/name),'rt') as f: diag=json.load(f)
                _need(diag.get('audit',{}).get('passed') is True, 'Native vector audit incomplete')
                ready=diag.get('readiness',{})
                if arm in ARMS:
                    _need(ready.get('passed') is True and ready.get('diagnostic_only') is True and
                          ready.get('synchronization_used') is False and ready.get('steps')==steps,
                          'Readiness diagnosis not validated')
                val['diagnostic']=diag
            out.append(val)
    _need(owner['artifact'].get('commit_sha256')==commit_hashes, 'Owner commit receipts differ')
    if not diagnostic and out:
        info=owner['attempt_timing']
        trial=read_json(_hashed(info['path'],info['sha256']))
        setup=read_json(_hashed(info['setup_path'],info['setup_sha256']))
        out[0]['_stream_attempt_timing']={'start_position':info['start_position'],
            'end_position':info['end_position'],'checkpoint_restores':info['checkpoint_restores_this_attempt'],
            'stream_wall_seconds':trial.get('this_run_wall_seconds'),
            'stream_total_this_attempt_seconds':trial.get('stream_total_this_attempt_seconds'),
            'recovery_wall_seconds':trial.get('recovery_wall_seconds'),
            'worker_from_setup_wall_seconds':trial.get('worker_from_setup_wall_seconds'),
            'resource_cleanup_wall_seconds':trial.get('resource_cleanup_wall_seconds'),
            'maintenance_this_attempt_seconds':trial.get('maintenance_this_attempt_seconds'),
            'maintenance_previously_sealed_seconds':trial.get('maintenance_previously_sealed_seconds'),
            'maintenance_previously_sealed_incomplete_blocks':trial.get('maintenance_previously_sealed_incomplete_blocks'),
            'setup_this_attempt_seconds':setup.get('setup_seconds'),
            'model_load_this_attempt_seconds':setup.get('model_load_seconds'),
            'history_setup_this_attempt_seconds':setup.get('history_setup_seconds'),
            'interrupted_unsealed_time':info.get('interrupted_unsealed_time')}
    return out


def _accuracy(refs, rows):
    result={}
    for arm in ('local','fate'):
        table=[]
        for row,ref in zip(rows,refs):
            layers={}
            _,_,events=unpack(_hashed(ref['paths'][arm],ref['meta'][arm+'_pwc_sha256']).read_bytes())
            for l in stats.LAYERS:
                sel=[e for e in events if e['target_layer']==l]
                layers[str(l)]={}
                for scope in ('main','first_decode'):
                    ev=[e for e in sel if e['scope']==scope]
                    layers[str(l)][scope]=dict(n=len(ev), recall=_mean([e['recall_at_6'] for e in ev]),
                        exact=_mean([e['exact_match'] for e in ev]), fallback=_mean([int(e['fallback_reason'] is not None) for e in ev]))
            table.append(dict(request_id=row['id'],category=row['category'],layers=layers))
        result[arm]=table
    return result


def _metric(row,key):
    layers=row.get('layers',{})
    if key in ('prediction_core_ms_per_call','enqueue_ready_ms_per_call'):
        count=sum(v.get('predictions',0) for v in layers.values())
        field='prediction_core_ns' if key.startswith('prediction_core') else 'enqueue_to_ready_ns'
        return sum(v.get(field,0) for v in layers.values())/count/1e6 if count else None
    memory_fields={'cpu_rss_bytes':('cpu_memory','rss_bytes'),'cpu_pss_bytes':('cpu_memory','pss_bytes'),
      'cpu_peak_rss_bytes':('cpu_memory','peak_rss_bytes'),'gpu_sampled_peak_bytes':('gpu_sample','cumulative_device_peak_bytes'),
      'pinned_expert_bytes':('pinned_memory','expert_master_bytes')}
    if key in memory_fields:
        outer,inner=memory_fields[key];return (row.get(outer) or {}).get(inner)
    if key=='decode_ms_per_token':
        if not row['decode_steps'] or row.get('decode_ms') is None:
            return None
        return row['decode_ms']/row['decode_steps']
    if key=='decode_tokens_per_second':
        return row['decode_steps']*1000/row['decode_ms'] if row['decode_steps'] and row['decode_ms']>0 else None
    if key in ('demand_copies','prefetch_copies','demand_acquire_ms','demand_transfer_sync_ms','copy_stream_ms',
               'prediction_core_ms','enqueue_ready_ms'):
        if key in ('prediction_core_ms','enqueue_ready_ms') and not sum(v.get('predictions',0) for v in layers.values()):
            return None
        field={'demand_acquire_ms':'demand_acquire_wall_ns','demand_transfer_sync_ms':'demand_transfer_sync_wall_ns',
               'prediction_core_ms':'prediction_core_ns','enqueue_ready_ms':'enqueue_to_ready_ns'}.get(key,key)
        unit=1e6 if key in ('demand_acquire_ms','demand_transfer_sync_ms','prediction_core_ms','enqueue_ready_ms') else 1
        vals=[v.get(field,0) for v in layers.values()]
        return sum(vals)/unit if vals else None
    return row.get(key)


def _stratified(rows, value):
    parts=[_mean([value(r) for r in rows if r['category']==c]) for c in stats.CATEGORIES]
    return _mean(parts) if all(x is not None for x in parts) else None


def paired_system(left,right,key,*,block_size,draws=2000,seed=17):
    _need(len(left)==len(right) and [(r['request_id'],r['category']) for r in left]==
          [(r['request_id'],r['category']) for r in right], 'Paired system stream mismatch')
    groups={c:[] for c in stats.CATEGORIES}
    for a,b in zip(left,right):
        x,y=_metric(a,key),_metric(b,key)
        groups[a['category']].append(None if x is None or y is None else y-x)
    _need(all(groups.values()), 'Missing category')
    blocks={c:[v[i:i+block_size] for i in range(0,len(v),block_size)] for c,v in groups.items()}
    def estimate(gs):
        z=[_mean(gs[c]) for c in stats.CATEGORIES]
        return _mean(z) if all(x is not None for x in z) else None
    rng=random.Random(seed); samples=[]
    for _ in range(draws):
        sample={c:[x for _ in blocks[c] for x in rng.choice(blocks[c])] for c in stats.CATEGORIES}
        v=estimate(sample)
        if v is not None:samples.append(v)
    return dict(difference=estimate(groups),ci_low=stats._percentile(samples,.025) if samples else None,
                ci_high=stats._percentile(samples,.975) if samples else None,valid_draws=len(samples))


def repeat_means(rounds):
    _need(len(rounds)==3 and all(len(x)==len(rounds[0]) for x in rounds), 'Exactly three paired rounds required')
    result=[]
    for entries in zip(*rounds):
        _need(len({(r['request_id'],r['category']) for r in entries})==1, 'Repeat request mismatch')
        one={'request_id':entries[0]['request_id'],'category':entries[0]['category'],'layers':{}}
        for key in METRICS:
            values=[_metric(r,key) for r in entries]
            one[key]=_mean(values) if all(v is not None for v in values) else None
        result.append(one)
    return result


def repeat_paired(left_rounds, right_rounds, key, *, draws=2000, seed=17):
    """Average each request's three rounds, retaining unavailable decode values."""
    def convert(rows):
        values=repeat_means(rows)
        return [dict(row, decode_steps=0 if row['decode_ms_per_token'] is None else 1,
                     decode_ms=row['decode_ms_per_token']) for row in values]
    return paired_system(convert(left_rounds),convert(right_rounds),key,
                         block_size=1,draws=draws,seed=seed)


def _csv(rows):
    if not rows:return b''
    fields=list(dict.fromkeys(k for row in rows for k in row))
    output=io.StringIO(newline=''); w=csv.DictWriter(output,fieldnames=fields);w.writeheader();w.writerows(rows)
    return output.getvalue().encode('utf8')


def _atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def _profiles(entries, context):
    """Revalidate independently owned, separate diagnostic profiles before publication."""
    from .paper1600_profile_control import verify_owner, ROOT as profile_root
    _need(isinstance(entries,dict) and set(entries)==set(ARMS), 'All three independent profiles required')
    intervals=[]; layers=[]; traces=[]; inputs=[]
    for arm in ARMS:
        item=entries[arm]
        _need(verify_owner(arm,context) is True, 'Missing or invalid profile owner: '+arm)
        _need(Path(item['owner'])==profile_root/'owners'/('profile_'+arm+'.json'),
              'Profile owner is not the validated owner')
        owner=read_json(_hashed(item['owner'],item['owner_sha256']))
        artifact=owner.get('artifact',{})
        summary_path=_hashed(item['summary'],item['summary_sha256'])
        trace_path=_hashed(item['trace'],item['trace_sha256'])
        _need(owner.get('arm')==arm and owner.get('passed') is True
              and artifact.get('summary_path')==str(summary_path)
              and artifact.get('summary_sha256')==item['summary_sha256']
              and artifact.get('trace_path')==str(trace_path)
              and artifact.get('trace_sha256')==item['trace_sha256'],
              'Profile artifacts not bound to verified owner')
        summary=read_json(summary_path); trace=summary.get('trace',{})
        _need(summary.get('arm')==arm and summary.get('formal_timing') is False
              and summary.get('input_id')==artifact.get('input_id')
              and summary.get('decode_steps')==artifact.get('decode_steps'),
              'Profile summary identity differs')
        inputs.append(summary['input_id'])
        for name,entry in trace.get('events',{}).items():
            traces.append(dict(method=arm,request_id=summary['input_id'],category=name,**entry))
        for name,entry in trace.get('cpu_intervals',{}).items():
            if isinstance(entry,dict):
                intervals.append(dict(method=arm,request_id=summary['input_id'],interval=name,**entry))
        layers.extend(dict(method=arm,request_id=summary['input_id'],**entry)
                      for entry in trace.get('layer_gpu_events',[]))
    _need(len(set(inputs))==1, 'Profiles do not use the same request')
    return traces,intervals,layers


def _lifecycle(diagnostics):
    """Summarize only a complete drained diagnostic stream, not formal timing."""
    result=[]
    for arm in ('local','fate'):
        rows=diagnostics[arm];final=(rows[-1]['diagnostic'].get('prefetch_lifecycle') or {}) if rows else {}
        summary=final.get('stream_summary')
        if summary is None:
            result.append(dict(method=arm,availability='unmeasured_incomplete_lifecycle',
                               reason='no full-stream lifecycle summary, e.g. resumed diagnostic'))
            continue
        _need(summary.get('diagnostic_only') is True and summary.get('resident_unused_is_not_waste') is True
              and isinstance(summary.get('copies'),list), 'Invalid physical-copy lifecycle summary')
        counts={};requests={r['request_id'] for r in rows}; identities=set()
        for row in rows:
            lc=row['diagnostic'].get('prefetch_lifecycle') or {}
            _need(lc.get('request_id')==row['request_id'] and lc.get('snapshot_verified_after_drain') is True
                  and type(lc.get('physical_prefetch_copies')) is int and lc['physical_prefetch_copies']>=0,
                  'Lifecycle request did not verify after drain')
            counts[row['request_id']]=lc['physical_prefetch_copies']
        actual={r:0 for r in requests}; by_request_layer={}
        for copy in summary['copies']:
            request=copy.get('request_id');status=copy.get('status');layer=copy.get('layer')
            ident=(request,copy.get('physical_copy_id'))
            _need(request in requests and ident not in identities and type(ident[1]) is int
                  and type(layer) is int and 1<=layer<=26
                  and status in ('used','evicted_unused','unresolved_resident')
                  and status==('used' if copy.get('used') is True else
                               'evicted_unused' if copy.get('evicted') is True else 'unresolved_resident'),
                  'Invalid or duplicate physical-copy lifecycle')
            identities.add(ident);actual[request]+=1
            key=(request,layer);data=by_request_layer.setdefault(key,dict(used=0,evicted_unused=0,unresolved_resident=0))
            data[status]+=1
        _need(actual==counts,'Physical-copy lifecycle does not reconcile by request')
        categories={r['request_id']:r['category'] for r in rows}
        for (request,layer),values in sorted(by_request_layer.items()):
            result.append(dict(method=arm,availability='measured_diagnostic',request_id=request,
                category=categories[request],layer=layer,**values,
                copies=sum(values.values()),reason='resident unused at stream end remains unresolved'))
        if not by_request_layer:
            result.append(dict(method=arm,availability='measured_no_physical_prefetch_copies'))
    return result


def publish(manifest, output, *, reserve):
    """Fully verify all predefined flows, then publish CSV and Chinese report."""
    _need(isinstance(manifest,dict) and manifest.get('schema')=='paper1600-report-input-v1' and callable(reserve),
          'Invalid report manifest or budget callback')
    config=read_json(_hashed(manifest.get('config_path',''),manifest.get('config_sha256')))
    from .paper1600_system_worker import MODEL_REVISION
    _need(config.get('model_revision')==MODEL_REVISION,'Configuration model identity differs')
    from .paper1600_data_seal import lightweight_verify
    from .paper1600_source_manifest import verify as verify_sources
    evidence=lightweight_verify(config)
    _need(evidence.get('passed') is True, 'Independent frozen input review failed')
    source_identity=verify_sources(config)
    profile_traces,profile_cpu,profile_layers=_profiles(manifest.get('profile'),
        {'config_sha256':manifest['config_sha256'],'source_identity':source_identity,'evaluation':evidence})
    items=[manifest['system'][s][r][a] for s in SCOPES for r in RUNS[s] for a in ARMS]
    items += [manifest['diagnostic'][a] for a in ARMS]
    directories=[str(Path(x['directory']).resolve()) for x in items]
    _need(len(directories)==len(set(directories)), 'Distinct runs must have distinct stream directories')
    rows={}; refs={}; runs={}
    for scope,(n,per) in SCOPES.items():
        r=manifest['rows'][scope];rows[scope]=_rows(_hashed(r['path'],r['sha256']))
        _need(evidence.get('streams',{}).get(scope,{}).get('rows_sha256')==r['sha256'],
              'Input stream is not the independently reviewed dataset')
        stats.require_full_cohort([dict(request_id=x['id'],category=x['category']) for x in rows[scope]],per_category=per)
        _need(len(rows[scope])==n,'Incomplete reviewed cohort')
        ref=manifest['reference'][scope];refs[scope]=_reference(Path(ref['directory']),rows[scope],scope,ref['complete_sha256'],
            config_sha=manifest['config_sha256'],rows_sha=r['sha256'],source_sha=config.get('source_sha256'))
        _reference_owner(ref,read_json(_regular(Path(ref['directory'])/'stream.json')),rows[scope],scope,
                         manifest['config_sha256'],source_identity)
        runs[scope]={}
        for run in RUNS[scope]:
            runs[scope][run]={}
            for arm in ARMS:
                item=manifest['system'][scope][run][arm]
                runs[scope][run][arm]=_stream(item,rows[scope],scope,run,arm,refs[scope],
                    config_sha=manifest['config_sha256'],rows_sha=r['sha256'],reference_sha=ref['complete_sha256'],
                    source_identity=source_identity)
    diagnostics={a:_stream(manifest['diagnostic'][a],rows['ablation16'],'ablation16','diagnostic',a,
                           refs['ablation16'],config_sha=manifest['config_sha256'],
                           rows_sha=manifest['rows']['ablation16']['sha256'],
                           reference_sha=manifest['reference']['ablation16']['complete_sha256'],
                           source_identity=source_identity,diagnostic=True) for a in ARMS}
    lifecycle=_lifecycle(diagnostics)
    accuracy=_accuracy(refs['main'],rows['main']); quality=[];layer_rows=[]; paired=[]
    for scope in ('main','first_decode'):
        for arm in ('local','fate'):
            s=stats.summarize(accuracy[arm],scope=scope);quality.append(dict(method=arm,**s['overall']))
            layer_rows.extend(dict(method=arm,scope=scope,**v) for v in s['by_layer'])
        ci=stats.paired_block_bootstrap(accuracy['local'],accuracy['fate'],scope=scope)
        paired.extend(dict(scope=scope,metric=k,**v) for k,v in ci.items())
    timing=[]; diffs=[]; system_layers=[]; stream_wall=[]
    request_rows=[]
    for scope in SCOPES:
        for run in RUNS[scope]:
            for arm in ARMS:
                data=runs[scope][run][arm]
                boundary=data[0]['_stream_attempt_timing']
                wall=boundary['stream_wall_seconds']
                _need(_finite(wall) and wall>=0, 'Invalid measured stream wall time')
                maintenance=boundary.get('maintenance_this_attempt_seconds') or {}
                prev=boundary.get('maintenance_previously_sealed_seconds') or {}
                stream_wall.append(dict(scope=scope,run=run,method=arm,
                    completed_start=boundary['start_position'],completed_end=boundary['end_position'],
                    complete_stream_wall_seconds=(wall if boundary['start_position']==0 else None),
                    continuous_requests_per_second=(len(data)/wall if boundary['start_position']==0 and wall>0 else None),
                    continuous_decode_tokens_per_second=(sum(r['decode_steps'] for r in data)/wall
                                                        if boundary['start_position']==0 and wall>0 else None),
                    last_continuous_segment_wall_seconds=wall,
                    stream_total_this_attempt_seconds=boundary['stream_total_this_attempt_seconds'],
                    recovery_wall_seconds=boundary['recovery_wall_seconds'],
                    worker_from_setup_wall_seconds=boundary['worker_from_setup_wall_seconds'],
                    resource_cleanup_wall_seconds=boundary['resource_cleanup_wall_seconds'],
                    result_write_seconds=maintenance.get('result_write_seconds'),
                    checkpoint_write_seconds=maintenance.get('checkpoint_write_seconds'),
                    block_seal_seconds=maintenance.get('block_seal_seconds'),
                    checkpoint_cleanup_seconds=maintenance.get('checkpoint_cleanup_seconds'),
                    previously_sealed_maintenance_json=json.dumps(prev,ensure_ascii=False,sort_keys=True),
                    previously_sealed_maintenance_incomplete_blocks=json.dumps(boundary.get('maintenance_previously_sealed_incomplete_blocks'),ensure_ascii=False),
                    setup_this_attempt_seconds=boundary['setup_this_attempt_seconds'],
                    model_load_this_attempt_seconds=boundary['model_load_this_attempt_seconds'],
                    history_setup_this_attempt_seconds=boundary['history_setup_this_attempt_seconds'],
                    interrupted_unsealed_time=boundary['interrupted_unsealed_time']))
                request_rows.extend(dict(scope=scope,run=run,method=arm,request_id=row['request_id'],
                    category=row['category'],decode_steps=row['decode_steps'],
                    **{key:_metric(row,key) for key in METRICS}) for row in data)
                for row in data:
                    for layer,values in row.get('layers',{}).items():
                        system_layers.append(dict(scope=scope,run=run,method=arm,request_id=row['request_id'],
                            category=row['category'],layer=int(layer),decode_steps=row['decode_steps'],**values))
                for key in METRICS:
                    timing.append(dict(scope=scope,run=run,method=arm,metric=key,value=_stratified(data,lambda r:_metric(r,key)),
                                       valid_requests=sum(_metric(r,key) is not None for r in data)))
    for scope,run,block in [('main','full',40),('ablation16','warm',1),('ablation16','cold',1)]:
        for baseline,arm in (('demand','local'),('demand','fate'),('local','fate')):
            for key in ('request_ms','decode_ms_per_token'):
                diffs.append(dict(scope=scope,run=run,metric=key,baseline=baseline,method=arm,
                    **paired_system(runs[scope][run][baseline],runs[scope][run][arm],key,block_size=block)))
    for baseline,arm in (('demand','local'),('demand','fate'),('local','fate')):
        for key in ('request_ms','decode_ms_per_token'):
            diffs.append(dict(scope='repeat80',run='three_round_mean',metric=key,baseline=baseline,method=arm,
                **repeat_paired([runs['repeat80'][str(i)][baseline] for i in range(3)],
                                [runs['repeat80'][str(i)][arm] for i in range(3)],key)))
    diag=[]
    for arm in ARMS:
        for row in diagnostics[arm]:
            readiness=row['diagnostic']['readiness']; native=readiness['native']; checks=readiness['checkpoints']
            copies=readiness['copies']
            for layer in stats.LAYERS[1:]:
                nl=[x for x in native if x['layer']==layer]
                cl=[x for x in checks if x['layer']==layer]
                pl=[x for x in copies if x['layer']==layer]
                _need(len(nl)==len(cl)*6, 'Diagnostic native expert coverage differs')
                _need(all(x['status'] in ('ready','incomplete','lost','unknown') for x in pl),
                      'Unknown diagnostic physical-copy status')
                diag.append(dict(method=arm,request_id=row['request_id'],category=row['category'],layer=layer,
                    expert_total=len(nl),expert_ready=sum(x['status']=='cached_ready' for x in nl),
                    expert_unknown=sum(x['status']=='unknown' for x in nl),
                    checkpoints=len(cl),all_ready=sum(x['all_native_six_ready'] for x in cl),
                    prefetch_copies=len(pl),copy_ready=sum(x['status']=='ready' for x in pl),
                    copy_incomplete=sum(x['status']=='incomplete' for x in pl),
                    copy_lost=sum(x['status']=='lost' for x in pl),
                    copy_unknown=sum(x['status']=='unknown' for x in pl),
                    scope='native IDs ready, before demand acquire; nonblocking diagnostic only'))
    accuracy_request=[]
    for arm in ('local','fate'):
        for row in accuracy[arm]:
            for layer,scopes in row['layers'].items():
                for scope,value in scopes.items():
                    accuracy_request.append(dict(method=arm,request_id=row['request_id'],category=row['category'],
                                                 layer=int(layer),scope=scope,**value))
    def show(value, scale=1):
        return '未测' if value is None else f'{value*scale:.4f}'
    lines=['| 方法 | 主集 Recall@6 | 完整集合命中率 | 回退率 |', '|---|---:|---:|---:|']
    for row in quality:
        if row['scope']=='main':
            lines.append(f"| {row['method']} | {show(row['recall'],100)}% | {show(row['exact'],100)}% | {show(row['fallback'],100)}% |")
    lines += ['', '| 方法 | 完整请求 ms | decode ms/Token |', '|---|---:|---:|']
    for arm in ARMS:
        d={row['metric']:row['value'] for row in timing if row['scope']=='main' and row['run']=='full' and row['method']==arm}
        lines.append(f"| {arm} | {show(d.get('request_ms'))} | {show(d.get('decode_ms_per_token'))} |")
    report=('''# DeepSeek WildChat1600 同条件对照\n\n正式输入、三组完整流、三轮重复流、冷暖消融与独立诊断已按输入清单及封存哈希校验。'''
        '''准确率为请求和层等权、八类等权；完整流区间为类内连续40请求配对块 bootstrap。'''
        '''80题重复先请求内三轮平均，再按请求配对重采样。\n\n'''
        '''冷缓存消融仅每请求重置专家槽；LRU64细库仍跨请求保持，不能称为细库冷启动。\n\n'''
        '''回放质量不代表预取及时就绪；就绪诊断含缓存命中，仅适用独立探针运行。'''
        '''预取副本后续使用情况仅来自独立诊断流，流结束仍驻留但未使用属于未决，不计入浪费；详见 prefetch_lifecycle_diagnostic.csv。'''
        '''分项可以重叠，不可求和当作整请求时间。各请求预测P95先各自计算，再按请求和类别等权平均；不是全事件池化分位数。'''
        '''连续流墙钟、最后一次启动的初始化及恢复/维护开销见 stream_wall.csv；中断后仅列最后连续段和该次初始化，未封存的中断耗时未测。'''
        '''独立 profiling 使用同一条短请求且有探针扰动，不属于正式性能结果；模型流逐层GPU事件可能含等待和空闲，详见 profile_layer_events.csv。'''
        '''CPU 区间和 trace 事件见 profile_cpu_intervals.csv、profile_trace_events.csv；缺失事件标记未测。\n\n'''
        '''下表是完整流请求等权、类别等权结果。百分比为实测值。\n\n'''+ '\n'.join(lines) +
        '''\n\n各类、各层、配对差值及区间见随附CSV；仅适用于本模型、设备及固定分类连续顺序。\n''').encode('utf8')
    files={'accuracy_overall.csv':_csv(quality),'accuracy_by_request_layer.csv':_csv(accuracy_request),
           'system_by_request.csv':_csv(request_rows),'system_by_request_layer.csv':_csv(system_layers),
           'stream_wall.csv':_csv(stream_wall),
           'accuracy_by_category_layer.csv':_csv(layer_rows),
           'accuracy_paired.csv':_csv(paired),'system_metrics.csv':_csv(timing),
           'profile_trace_events.csv':_csv(profile_traces),'profile_cpu_intervals.csv':_csv(profile_cpu),
           'profile_layer_events.csv':_csv(profile_layers),
           'prefetch_lifecycle_diagnostic.csv':_csv(lifecycle),
           'system_paired.csv':_csv(diffs),'readiness_diagnostic.csv':_csv(diag),'summary.md':report,
           'input_manifest.json':json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2).encode()}
    out=Path(output);_need(out.is_absolute() and (not out.exists() or not any(out.iterdir())), 'Report output must be new/empty')
    reserve(sum(len(v) for v in files.values())+(1<<20))
    for name,data in files.items():_atomic(out/name,data)
    receipt={'passed':True,'schema':'paper1600-report-v1','outputs':{n:sha_file(out/n) for n in files},
             'notes':'diagnostic probes excluded from formal timing'}
    _atomic(out/'complete.json',json.dumps(receipt,sort_keys=True,indent=2).encode())
    return receipt


def main():
    import argparse
    from .paper_wildchat_supervisor import ROOT, budget
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    out=Path(args.output)
    _need(out.is_absolute() and out.resolve().is_relative_to((ROOT/'report').resolve()),
          'Report must remain within this experiment report directory')
    print(json.dumps(publish(read_json(_regular(args.manifest)),out,reserve=budget),
                     ensure_ascii=False,sort_keys=True))


if __name__=='__main__': main()
