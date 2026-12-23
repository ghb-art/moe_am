"""Held-out WildChat CPU accuracy and replay timing; no model execution.

One sealed BF16 coarse bank is borrowed by both arms. FIFO64 starts empty,
survives completed request boundaries, and publishes only true complete Token
records. All prediction mathematics remains in the existing replay modules.
"""
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import gzip
import json
import math
from pathlib import Path
import statistics
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_oneahead_replay as replay

SCHEMA = 'wildchat-oneahead-cpu-evaluation-v1'
ARMS = replay.ARMS
EVENT_FIELDS = ('request_id','dataset','category','decode_step','target_layer','source_layer',
    'method','stage','scope','predicted_experts','native_selected_experts','recall_at_6',
    'exact_match','candidate','fallback_reason','score','raw_candidates','valid_candidates',
    'arm','candidate_source','candidate_publish_seq','candidate_generation','legal_publish_cutoff',
    'predicted_state_sha256','real_source_state_sha256','input_token_id','absolute_position')
QUALITY_METRICS = ('recall_at_6','exact_match','fallback_rate','mean_raw_candidates',
                   'mean_valid_candidates','fine_selected_rate','coarse_selected_rate')
TIMING_METRICS = ('cpu_ready_mean_us','cpu_ready_p50_us','cpu_ready_p95_us',
    'token_wall_mean_ms','token_wall_sum_ms','request_setup_ms','request_retire_ms',
    'predictor_loop_wall_ms','predictor_request_wall_ms')
TIMING_FIELDS = {
    'event':('request_id','category','arm','round','stream_position','decode_step','target_layer',
             'cpu_ready_us','raw_candidates','valid_candidates'),
    'token':('request_id','category','arm','round','stream_position','decode_step','token_wall_ms'),
    'trial':('request_id','category','arm','round','stream_position','decode_steps','predictions',
        'initial_fine_records','final_fine_records','initial_publish_sequence','final_publish_sequence',
        *TIMING_METRICS,'status')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _sources():
    names = ('wildchat_oneahead_evaluate.py','wildchat_oneahead_replay.py',
        'wildchat_oneahead_collect.py','wildchat_oneahead_data.py','fifo_capacity_core.py',
        'fine_sim_lru_replay.py','fine_sim_lru_state.py','wildchat_bank.py','coarse_replay.py',
        'gamma_async_cpu_index.py','local_single_cpu_core.py','history_bitwidth_native.py',
        'history_bitwidth_kernel.cpp','history_bitwidth_codec.py','cpu_native_core.py',
        'cpu_incremental_actor.py','prefetch_residual_native.py','prefetch_residual_native.cpp')
    return {name:sha_file(Path(__file__).with_name(name)) for name in names}


def _csv_value(value):
    if isinstance(value,(list,tuple,dict)):
        return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if isinstance(value,float):
        require(math.isfinite(value), 'Nonfinite output must be explicitly missing, not written as a number')
    return value


class CsvSink:
    """Bounded, streaming CSV. Call only outside the timed prediction path."""
    def __init__(self,path,fields=None):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.partial=self.path.with_name('.'+self.path.name+'.partial')
        self.stream=(gzip.open(self.partial,'wt',encoding='utf-8',newline='')
                     if self.path.suffix=='.gz' else self.partial.open('w',encoding='utf-8',newline=''))
        self.fields=tuple(fields) if fields is not None else None
        self.writer=None;self.rows=0
        if self.fields is not None:self._header()
    def _header(self):
        self.writer=csv.DictWriter(self.stream,fieldnames=self.fields,extrasaction='raise')
        self.writer.writeheader()
    def write(self,row):
        if self.writer is None:self.fields=tuple(row);self._header()
        require(set(row).issubset(self.fields), 'Output schema changed during stream')
        self.writer.writerow({key:_csv_value(value) for key,value in row.items()})
        self.rows+=1
    def close(self):
        self.stream.close();self.partial.replace(self.path)
    def __enter__(self):return self
    def __exit__(self,kind,value,trace):
        if kind is None:self.close()
        else:self.stream.close()


def _csv(path,rows,fields=None):
    rows=list(rows)
    with CsvSink(path,fields=fields or (tuple(rows[0]) if rows else ('status',))) as sink:
        for row in rows:sink.write(row)


def _mean(values):
    values=[value for value in values if value is not None]
    return statistics.mean(values) if values else None


def quality_tables(result, row, arm):
    """Layer averages first; retain empty scopes and explicit denominators."""
    grouped=defaultdict(list)
    for event in result['events']:grouped[event['scope'],event['target_layer']].append(event)
    by_layer=[]
    for original in result['by_layer']:
        part=grouped[original['scope'],original['target_layer']]
        by_layer.append(dict(original,arm=arm,
            mean_raw_candidates=_mean([e['raw_candidates'] for e in part]),
            mean_valid_candidates=_mean([e['valid_candidates'] for e in part]),
            fine_selected_rate=_mean([int(e.get('candidate_source')=='fine') for e in part]),
            coarse_selected_rate=_mean([int(e.get('candidate_source')=='coarse') for e in part])))
    by_request=[]
    for scope in replay.SCOPES:
        part=[r for r in by_layer if r['scope']==scope and r['n_events']]
        by_request.append(dict(request_id=row['id'],category=row['category'],arm=arm,scope=scope,
            n_events=sum(r['n_events'] for r in part),valid_layers=len(part),
            **{key:_mean([r[key] for r in part]) for key in QUALITY_METRICS}))
    return by_layer,by_request


def quality_summary(rows, categories):
    """Classes equal in overall; within a class requests and targets equal."""
    result=[]
    for scope in replay.SCOPES:
        class_rows=[]
        for category in categories:
            part=[r for r in rows if r['scope']==scope and r['category']==category and r['n_events']]
            item=dict(category=category,scope=scope,requests=len(part),
                n_events=sum(r['n_events'] for r in part),
                **{name:_mean([r[name] for r in part]) for name in QUALITY_METRICS})
            result.append(item);class_rows.append(item)
        active=[r for r in class_rows if r['requests']]
        result.append(dict(category='all',scope=scope,requests=sum(r['requests'] for r in active),
            n_events=sum(r['n_events'] for r in active),
            **{name:_mean([r[name] for r in active]) for name in QUALITY_METRICS}))
    return result


def timing_tables(trials, categories):
    grouped=defaultdict(list)
    for row in trials:grouped[row['request_id']].append(row)
    by_request=[]
    for rid,part in grouped.items():
        require(len(part)==3 and {row['round'] for row in part}=={0,1,2}, 'Timing needs all three rounds')
        require(len({row['decode_steps'] for row in part})==1, 'Replay changed actual decode length')
        by_request.append(dict(request_id=rid,category=part[0]['category'],arm=part[0]['arm'],
            rounds=3,decode_steps=part[0]['decode_steps'],
            **{name:_mean([r[name] for r in part]) for name in TIMING_METRICS}))
    summaries=[]
    for category in (*categories,'all'):
        parts=[r for r in by_request if category=='all' or r['category']==category]
        # All has category-equal outer averaging, even if natural EOS leaves a
        # class with fewer prediction-bearing requests. Missing remains missing.
        class_parts=[[r for r in parts if r['category']==c] for c in categories] if category=='all' else [parts]
        summaries.append(dict(category=category,requests=len(parts),rounds=3,
            actual_decode_tokens=sum(r['decode_steps'] for r in parts),
            **{name:_mean([_mean([r[name] for r in p]) for p in class_parts]) for name in TIMING_METRICS}))
    return by_request,summaries


def storage_inventory(histories):
    """Enumerate unique Python-addressable CPU tensor/array backings once.

    NumPy views borrowing a Torch Tensor are charged to that Tensor's complete
    storage. C++ internals, BLAS and Python objects are separately visible in
    process RSS/PSS, and are not falsely represented as fully enumerated here.
    """
    entries={};seen=set()
    def visit(value,role):
        if isinstance(value,dict):
            for key,item in value.items():visit(item,role+'/'+str(key))
            return
        if isinstance(value,(tuple,list)):
            for key,item in enumerate(value):visit(item,role+'/'+str(key))
            return
        if id(value) in seen:return
        if hasattr(value,'untyped_storage'):
            storage=value.untyped_storage();key=(str(value.device),storage.data_ptr(),storage.nbytes())
        elif hasattr(value,'__array_interface__'):
            base=value
            while getattr(base,'base',None) is not None:
                previous=base;base=base.base
                if base is previous:break
            if hasattr(base,'untyped_storage'):
                storage=base.untyped_storage();key=(str(base.device),storage.data_ptr(),storage.nbytes())
            else:
                base=base if hasattr(base,'__array_interface__') else value
                key=('cpu',base.__array_interface__['data'][0],int(base.nbytes))
        else:return
        if key[2]:
            entry=entries.setdefault(key,dict(device=key[0],address=key[1],bytes=key[2],roles=[]))
            entry['roles'].append(role)
        seen.add(id(value))
    for history in histories:
        visit(history.arrays,history.arm+'/coarse')
        visit(vars(history.state),history.arm+'/state')
        visit(history.context[0].layers,history.arm+'/gate')
        if history._request is not None:visit(vars(history._request.buffers),history.arm+'/request_buffers')
    rows=sorted(entries.values(),key=lambda r:(r['device'],r['address'],r['bytes']))
    return dict(unique_bytes=sum(row['bytes'] for row in rows),entries=rows,
        numpy_or_torch_payload_only=True,
        unobserved='C++ internal temporary/workspace, BLAS and Python object costs are not fully enumerated; see RSS/PSS')


def _storage(history):
    from .wildchat_bank import memory_snapshot
    return dict(state=history.state.memory_bytes(),unique_storage=storage_inventory([history]),memory=memory_snapshot())


def _inputs(experiment):
    from .wildchat_oneahead_collect import load_evaluation, SCHEMA as CAPTURE_SCHEMA
    rows,inputs=load_evaluation(experiment)
    collection=Path(experiment.ROOT)/'collection';path=collection/'complete.json';manifest=read_json(path)
    require(manifest.get('passed') is True and manifest.get('schema')==CAPTURE_SCHEMA
            and manifest.get('request_count')==80 and len(manifest.get('requests',()))==80,
            'All80 real native trajectories must be submitted before CPU evaluation')
    require(manifest['binding']['model_revision']==replay.MODEL_REVISION,
            'Captured model revision differs')
    require(manifest['binding'].get('inputs',{}).get('sha256')==inputs['sha256']
            and manifest['binding'].get('inputs',{}).get('review_sha256')==inputs['review_sha256'],
            'Collection belongs to different reviewed input text')
    captured={row['id']:row for row in manifest['requests']}
    require(len(captured)==80 and set(captured)=={row['id'] for row in rows}, 'Capture/input request sets differ')
    merged=[]
    for row in rows:
        item=captured[row['id']]
        require(item['category']==row['category'] and type(item['n_decode']) is int
                and 0<=item['n_decode']<=64,'Captured category/decode count differs')
        merged.append(dict(row,**{key:value for key,value in item.items() if key not in row},
            identity=manifest['identity'],row_sha256=digest(row)))
    return replay.ordered_rows(merged),inputs,manifest,path


def evaluate(lease, experiment):
    """Run or verify one sealed CPU comparison; admission belongs to the caller."""
    import torch
    from .wildchat_bank import memory_snapshot
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
            and not torch.cuda.is_initialized(),'Use the fixed CPU-only one-thread worker')
    root=Path(experiment.ROOT)/'evaluation';root.mkdir(parents=True,exist_ok=True)
    check_lease(lease);experiment.budget(1<<20);started=time.perf_counter_ns()
    cfg=experiment.config();rows,inputs,manifest,manifest_path=_inputs(experiment)
    require(manifest['binding']['config_identity']==cfg['identity'],
            'Collection and CPU evaluation must use the same frozen experiment configuration')
    categories=tuple(experiment.CATEGORIES)
    require(Counter(row['category'] for row in rows)==Counter({c:10 for c in categories}), 'Category quotas changed')
    binding=dict(config_identity=cfg['identity'],capture_identity=manifest['identity'],
        collection_manifest_sha256=sha_file(manifest_path),inputs_sha256=inputs['sha256'],
        review_sha256=inputs['review_sha256'],ordered_request_ids=[row['id'] for row in rows],
        source_sha256=_sources(),model_path=str(Path(experiment.MODEL).resolve()),
        model_revision=replay.MODEL_REVISION,arms=list(ARMS),fifo_capacity=64,
        seed=17,benchmark_repeats=3,benchmark_warmup_steps=8)
    identity=digest(binding);complete=root/'complete.json'
    if complete.exists():
        value=read_json(complete)
        require(value.get('passed') is True and value.get('binding')==binding,'Completed CPU evaluation binding changed')
        for name,expected in value['outputs'].items():
            require(sha_file(root/name)==expected,'Submitted CPU artifact changed: '+name)
        return value
    atomic_json(root/'binding.json',dict(passed=True,identity=identity,**binding))
    memory_before=memory_snapshot();histories={};setups={}
    for arm in ARMS:
        check_lease(lease)
        history,setup=replay.prepare_history(experiment.MODEL,lease,arm=arm,
            shared=histories.get(ARMS[0]) if histories else None)
        histories[arm],setups[arm]=history,setup
    memory_after_setup=memory_snapshot();audits=[]
    for row in rows[:2]:
        check_lease(lease);arrays=replay.load_request(row,Path(experiment.ROOT)/'collection')
        check=replay.audit_coarse_reference(histories['coarse_only'],row,arrays,max_steps=2,lease=lease)
        require(check['passed'],'Original coarse native/NumPy reference differs; formal CPU comparison stopped')
        audits.append(dict(request_id=row['id'],**check));del arrays
    atomic_json(root/'audit_reference.json',dict(passed=True,identity=identity,requests=audits))
    accuracy={};storage=dict(passed=True,identity=identity,accuracy={},after_benchmark={})
    for arm,history in histories.items():
        history.reset_stream();folder=root/'accuracy'/arm
        by_layer,by_request=[],[];decode_counts=[]
        with CsvSink(folder/'events.csv.gz',EVENT_FIELDS) as sink:
            for row in rows:
                check_lease(lease);experiment.budget(64<<10)
                arrays=replay.load_request(row,Path(experiment.ROOT)/'collection')
                result=replay.replay(history,row,arrays,audit=True,log=sink.write,lease=lease)
                layers,requests=quality_tables(result,row,arm)
                by_layer.extend(layers);by_request.extend(requests);decode_counts.append(result['decode_steps'])
                del arrays,result
        summary=quality_summary(by_request,categories)
        _csv(folder/'by_request_layer.csv',by_layer);_csv(folder/'by_request.csv',by_request)
        _csv(folder/'summary.csv',summary)
        storage['accuracy'][arm]=_storage(history)
        accuracy[arm]=dict(requests=len(rows),actual_decode_tokens=sum(decode_counts),
            requests_without_decode=sum(n==0 for n in decode_counts),
            requests_without_main_events=sum(n<=1 for n in decode_counts),
            main=next(r for r in summary if r['scope']=='main' and r['category']=='all'),
            first_decode=next(r for r in summary if r['scope']=='first_decode' and r['category']=='all'),
            paths={name:str((folder/name).relative_to(root)) for name in
                   ('events.csv.gz','by_request_layer.csv','by_request.csv','summary.csv')})
    memory_after_accuracy=memory_snapshot();benchmark={}
    for arm,history in histories.items():
        check_lease(lease);experiment.budget(1<<20);folder=root/'benchmark'/arm
        with ExitStack() as stack:
            sinks={kind:stack.enter_context(CsvSink(folder/(kind+'s.csv.gz'),TIMING_FIELDS[kind]))
                   for kind in ('event','token','trial')}
            def write(kind,row):sinks[kind].write(row)
            def loader(row):
                check_lease(lease);experiment.budget(64<<10)
                return replay.load_request(row,Path(experiment.ROOT)/'collection')
            result=replay.benchmark_stream(history,rows,loader,lease=lease,sink=write)
        by_request,summary=timing_tables(result['trials'],categories)
        _csv(folder/'by_request.csv',by_request);_csv(folder/'summary.csv',summary)
        atomic_json(folder/'rounds.json',result['rounds'])
        storage['after_benchmark'][arm]=_storage(history)
        benchmark[arm]=dict(requests=len(rows),repeats=3,summary=next(r for r in summary if r['category']=='all'),
            paths={name:str((folder/name).relative_to(root)) for name in
                ('events.csv.gz','tokens.csv.gz','trials.csv.gz','by_request.csv','summary.csv','rounds.json')},
            timing_scope='CPU serial replay, not GPU model decode or true request latency',
            stream_wall_includes_io=True,event_token_request_clocks_exclude_write_io=True)
        del result
    memory_after_benchmark=memory_snapshot();storage['shared_unique_storage']=storage_inventory(list(histories.values()))
    atomic_json(root/'storage.json',storage)
    setup=dict(passed=True,identity=identity,context_setup=setups,memory_before=memory_before,
        memory_after_setup=memory_after_setup,memory_after_accuracy=memory_after_accuracy,
        memory_after_benchmark=memory_after_benchmark,arm_order=list(ARMS),
        benchmark_round_order='fixed arm order: all three full-stream rounds of coarse_only, thencoarse_fifo64',
        timing_scope='CPU causal replay only; no model execution, D2H or expert H2D measured',
        cpu_threads=torch.get_num_threads(),cuda_initialized=torch.cuda.is_initialized(),
        elapsed_including_setup_audits_trace_io_accuracy_timing_and_outputs_ms=(time.perf_counter_ns()-started)/1e6)
    require(not setup['cuda_initialized'],'CPU replay initialized CUDA')
    atomic_json(root/'setup.json',setup)
    require(experiment.config()['identity']==cfg['identity'] and _sources()==binding['source_sha256']
            and sha_file(manifest_path)==binding['collection_manifest_sha256']
            and sha_file(inputs['path'])==inputs['sha256'],'Frozen input/config/source changed during CPU replay')
    check_lease(lease);experiment.budget(1<<20)
    outputs={str(path.relative_to(root)):sha_file(path) for path in sorted(root.rglob('*'))
             if path.is_file() and path.name!='complete.json' and not path.name.endswith('.partial')}
    value=dict(passed=True,schema=SCHEMA,identity=identity,binding=binding,arms=list(ARMS),
        accuracy=accuracy,benchmark=benchmark,outputs=outputs,written_at=now(),actual_cuda=False,
        storage_path='storage.json',setup_path='setup.json',source_audit_path='audit_reference.json')
    atomic_json(complete,value)
    return value
