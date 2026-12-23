"""One complete same-stream Graph request, with an explicit CPU consumer.

This module is an experiment component, not a controller.  The caller owns
GPU admission, common history/graph residency and method mode selection.
No snapshots, routing feedback or reference scoring are performed here.
"""
from __future__ import annotations

import gc
import queue
import threading
import time
import weakref

LAYERS=tuple(range(2,27))
METHODS=('pure','serial_graph','modelstream_async')


class BorrowedPoolDelivery:
    """Factory for the verified bounded delivery using the caller's pinned pool."""
    @staticmethod
    def create(torch,stream,pool,consumer,max_steps):
        from .local_single_graph_modelstream_async import ModelStreamAsyncDelivery
        if (type(max_steps) is not int or not 1<=max_steps<=64 or not callable(consumer)
                or getattr(pool,'dtype',None)!=torch.int64 or tuple(getattr(pool,'shape',()))!=(1600,6)
                or getattr(getattr(pool,'device',None),'type',None)!='cpu' or not pool.is_pinned()
                or not pool.is_contiguous()):
            raise ValueError('Expected one borrowed contiguous pinned int64[1600,6] pool')
        if torch.cuda.current_stream(device=stream.device)!=stream:
            raise ValueError('Request must own the original model CUDA stream')
        # Initialize exactly the base class's public state, without allocating
        # a second pinned array. Base submit/consume/finish remain unmodified.
        obj=ModelStreamAsyncDelivery.__new__(ModelStreamAsyncDelivery)
        obj.consumer=consumer;obj.torch=torch;obj.stream=stream;obj.max_steps=max_steps
        obj.owner=threading.get_ident();obj.capacity=max_steps*25;obj.slots=pool
        obj.event_factory=lambda:torch.cuda.Event(enable_timing=False)
        obj.queue=queue.Queue(maxsize=obj.capacity);obj.lock=threading.Lock()
        obj.closed=False;obj.error=None;obj.poisoned=False;obj.submitted=0;obj.completed=0
        obj.request_id=None;obj.seen=set();obj.results=[];obj.peak_pending=0;obj.pending=0;obj.failed_events=0
        obj.worker=threading.Thread(target=obj._consume,name='model-stream-id-consumer',daemon=True)
        obj.worker.start();return obj


def trial(model,tokenizer,spec,modules,graphs,coordinates,record,prompt,meta,model_stream,
          pinned_pool,lease,method,round_index,*,maximum=65,plain=None):
    """Run one greedy request. Returns (summary, events, token_host_intervals).

    Deadline compares real consumer publication with native Gate entry, using
    separately calibrated GPU/host clocks. A failed calibration is unmeasured.
    ``modelstream_async`` requires graphs in the caller's async mode; serial
    requires their original blocking mode. All 25 graphs/index are shared.
    """
    if method not in METHODS or type(maximum) is not int or not 2<=maximum<=65:
        raise ValueError('Unknown method or maximum generation length')
    import contextlib
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .common import check_lease
    from .five_core_live import SerialMethodObserver,_cpu_ids,_rss
    from .history_live_clock import GPUClockProbe,clock_origin_bounds,deadline_delta,take_cuda_anchor
    from .local_cross_layer_request import _stop_reason,_text_sha
    from .local_single_graph_modelstream_async import model_stream_observer_class
    from .local_single_graph_serial import SerialOrigin,SerialGraphRequest
    from .local_single_graph_live_smoke import memory

    check_lease(lease)
    if not lease or set(graphs)!=set(LAYERS) or any(g.schedule.step is not None or g.current for g in graphs.values()):
        raise ValueError('Lease and 25 idle shared graph arenas are required')
    if any(getattr(g,'delivery',None) is not None for g in graphs.values()):
        raise ValueError('Previous request retained graph delivery')
    if torch.cuda.current_stream(device=model_stream.device)!=model_stream:
        raise ValueError('Unexpected model stream')
    rid=str(record['id']);sink=queue.SimpleQueue();serial_rows=[];token_rows=[];trigger_cpu_ns={}
    def consume(metadata,ids):sink.put((metadata['step'],metadata['layer'],tuple(ids)))
    delivery=probe=predictor=observer=None
    memory_start=memory(torch);started=time.perf_counter_ns();pre_model=post_model=None;first=None
    try:
        input_record=record if plain is None else plain
        if (str(input_record['id'])!=rid or input_record['document_group']!=record['document_group']):
            raise ValueError('Request descriptor and prompt identity differ')
        ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        if ids!=input_record['input_ids'] or _text_sha(prompt)!=input_record['text_sha256']:
            raise ValueError('Prompt text or token IDs differ from frozen input')
        tensor=torch.tensor([ids],dtype=torch.long,device=input_device(model))
        reset_request_state(model);torch.manual_seed(17)
        origin=SerialOrigin()
        if method=='modelstream_async':
            delivery=BorrowedPoolDelivery.create(torch,model_stream,pinned_pool,consume,maximum-1)
            for graph in graphs.values():graph.delivery=delivery
        if method!='pure':
            with torch.inference_mode():
                predictor=SerialGraphRequest(graphs,coordinates,record,torch,model_stream,origin)
        Base=model_stream_observer_class(SerialMethodObserver,origin,len(ids)) if method!='pure' else SerialMethodObserver
        class Observer(Base):
            def pre(self,module,args,kwargs):
                result=super().pre(module,args,kwargs)
                if self.phase=='decode':self._trial_token_start=time.perf_counter_ns()
                return result
            def post(self,module,args,kwargs,output):
                result=super().post(module,args,kwargs,output)
                if self.phase=='decode':
                    token_rows.append({'request_id':rid,'method':method,'round':round_index,
                        'decode_step':self.step,'native_token_host_wall_ms':(time.perf_counter_ns()-self._trial_token_start)/1e6,
                        'scope':'Host interval includes native model and submitted work; excludes eventual asynchronous drain.'})
                return result
            def _first(self,layer,z,source_norm=None):
                key=(self.step,layer)
                if key in trigger_cpu_ns:raise RuntimeError('Duplicate CPU E0 trigger')
                trigger_cpu_ns[key]=time.perf_counter_ns()
                if method!='serial_graph':return super()._first(layer,z,source_norm)
                if layer in self.ready or source_norm is not None:raise RuntimeError('Invalid serial E0')
                event=self.torch.cuda.Event(enable_timing=True);event.record(model_stream)
                start=time.perf_counter_ns();self._predicting+=1
                try:out=self.predictor.first(layer,z);selected=list(_cpu_ids(out))
                finally:self._predicting-=1
                consume({'step':self.step,'layer':layer},selected);ready=time.perf_counter_ns()
                serial_rows.append({'step':self.step,'layer':layer,'ids':selected,'cpu_result_ready_ns':ready,
                                    'enqueue_ns':start,'worker_started_ns':start,'queue_wait_ns':0})
                self.deadline_markers[(self.step,layer)]={'first_trigger':event}
                self.ready[layer]=1;self.prediction_count+=1
        observer=Observer(model,spec,modules,'pure' if method=='pure' else 'local_first',predictor,lease,trigger='E0')
        first=take_cuda_anchor(torch,model_stream)
        probe=GPUClockProbe(torch,torch.device(model_stream.device),interval_seconds=.05);probe.start()
        with torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer);pre_model=time.perf_counter_ns()
            output=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),
                                  generation_config=generation_config(model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            model_stream.synchronize();post_model=time.perf_counter_ns()
        if delivery is not None:
            rows,stats=delivery.finish()
            if delivery.worker.is_alive():raise RuntimeError('CPU consumer did not drain')
        else:rows,stats=serial_rows,None
        text=tokenizer.decode(generated,skip_special_tokens=True)
        ended=time.perf_counter_ns()
        samples=probe.close();probe_error=probe.error;probe=None;last=take_cuda_anchor(torch,model_stream)
        try:
            if probe_error is not None:raise RuntimeError('clock probe failed: '+repr(probe_error))
            calibration=clock_origin_bounds(first,last,intermediate=samples)
        except (ValueError,RuntimeError) as exc:
            calibration={'valid':False,'failure_reason':type(exc).__name__+': '+str(exc)}
        steps=len(generated)-1
        stop=_stop_reason(generated,model.generation_config.eos_token_id,maximum)
        expected_stop=(meta['stop_reason'] if maximum==65 else
                       _stop_reason(meta['generated_token_ids'][:maximum],model.generation_config.eos_token_id,maximum))
        if (generated!=meta['generated_token_ids'][:maximum] or observer.calls!=len(generated)
                or steps<0 or stop!=expected_stop):
            raise RuntimeError('Native generated token IDs or stopping reason differ')
        if method!='pure' and (observer.cache_checks!=steps or observer.prediction_count!=steps*25
                               or observer.target_count!=steps*25 or len(rows)!=steps*25):
            raise RuntimeError('Decode cache or prediction coverage differs')
        publications=[]
        while not sink.empty():publications.append(sink.get_nowait())
        consumed={(s,l):list(v) for s,l,v in publications}
        events=[];seen=set()
        for row in rows:
            step,layer=row['step'],row['layer'];key=(step,layer)
            if key in seen or consumed.get(key)!=row['ids']:raise RuntimeError('CPU consumer identity differs')
            seen.add(key);marks=observer.deadline_markers[key]
            if set(marks)!={'first_trigger','target_gate_entry'}:raise RuntimeError('Native Gate marker missing')
            deadline=deadline_delta(first,marks['target_gate_entry'],calibration,row['cpu_result_ready_ns'])
            events.append({'request_id':rid,'method':method,'round':round_index,'decode_step':step,
                'target_layer':layer,'predicted_ids':row['ids'],'cpu_id_ready_ns':row['cpu_result_ready_ns'],
                'entry_classification':deadline['classification'],'deadline':deadline,
                'scope':'cold_start' if step==0 else 'main','queue_wait_ns':row['queue_wait_ns'],
                'e0_cpu_to_ready_ms':(row['cpu_result_ready_ns']-trigger_cpu_ns[key])/1e6,
                'first_submission_to_cpu_ready_ms':(row['cpu_result_ready_ns']-
                    row['enqueued_ns' if method=='modelstream_async' else 'enqueue_ns'])/1e6})
        if method!='pure' and (seen!={(t,l) for t in range(steps) for l in LAYERS} or len(publications)!=steps*25):
            raise RuntimeError('CPU publication coverage differs')
        cleanup=None
        if predictor is not None:
            if any(g.schedule.step is not None or g.current for g in graphs.values()):raise RuntimeError('Graph is not idle')
            for graph in graphs.values():graph.delivery=None
            ref=weakref.ref(predictor);bridge_ref=weakref.ref(predictor.bridge)
            inner_ref=weakref.ref(predictor.bridge.inner)
            observer.predictor=None;del predictor;predictor=None;gc.collect()
            cleanup={'model_stream_synchronized':True,'request_released':ref() is None,
                     'underlying_released':bridge_ref() is None and inner_ref() is None,'graph_state_idle':True,
                     'delivery_detached':all(getattr(g,'delivery',None) is None for g in graphs.values()),
                     'consumer_thread_drained':True if delivery is None else not delivery.worker.is_alive()}
            if not all(cleanup.values()):raise RuntimeError('Request-local graph state did not release')
        summary={'request_id':rid,'method':method,'round':round_index,'real_decode_forwards':steps,
            'token_ids_equal':True,'stop_reason_equal':True,'stop_reason':stop,
            'request_wall_ms':(ended-started)/1e6,
            'prefill_first_token_ready_wall_ms':((observer.first_ready_ns-observer.prefill_start_ns)/1e6
                if observer.first_ready_ns is not None else None),
            'decode_gpu_complete_wall_ms':((post_model-observer.first_ready_ns)/1e6
                if observer.first_ready_ns is not None else None),
            'generation_gpu_complete_wall_ms':(post_model-pre_model)/1e6,
            'delivery_drained':None if delivery is None else not delivery.worker.is_alive(),
            'clock_valid':bool(calibration.get('valid')),'clock_calibration':calibration,
            'request_cleanup':cleanup,'delivery_stats':stats,'memory_before':memory_start,'memory_after':memory(torch),
            'timing_scope':'Tokenization to GPU complete, CPU consumer drain and decoded text; clock probe/markers active.',
            'decode_note':'Host token intervals omit potential asynchronous delivery drain.',
            'generated_token_ids':generated,'output_text_sha256':_text_sha(text)}
        return summary,events,token_rows
    except BaseException as original:
        errors=[]
        if any('hook cleanup failed' in str(note).lower() for note in getattr(original,'__notes__',())):
            errors.append(RuntimeError('Native observer hook cleanup was not confirmed'))
        if predictor is not None:
            try:predictor.poison()
            except BaseException as exc:errors.append(exc)
        try:model_stream.synchronize()
        except BaseException as exc:errors.append(exc)
        if delivery is not None and not delivery.closed:
            try:delivery.finish()
            except BaseException as exc:errors.append(exc)
        if delivery is not None and delivery.worker.is_alive():errors.append(RuntimeError('CPU consumer remains alive'))
        if probe is not None:
            try:probe.close()
            except BaseException as exc:errors.append(exc)
        if errors:
            original.cleanup_errors=[repr(error) for error in errors]
            original.add_note('Trial cleanup errors: '+repr(errors));raise original from errors[0]
        original.cleanup_errors=[]
        raise
