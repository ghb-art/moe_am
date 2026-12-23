"""Transfer just the current group residual on the prediction path."""

from collections import defaultdict
from time import perf_counter_ns

from paper80_v2.resident import _derive

from . import infinity6544_capture, infinity6544_transport
from .residual_anchor_core import ANCHORS, DirectRequest, source_layer


class Buffers(infinity6544_capture.Buffers):
    def __init__(self, torch, smoke):
        super().__init__(torch, smoke=False)
        self.anchors = torch.empty((64, len(ANCHORS), 2048), dtype=torch.bfloat16,
                                   pin_memory=True)


def make_capture(earlier):
    class Capture(infinity6544_capture.Capture):
        __init__ = _derive(infinity6544_capture.Capture.__init__, (
            ('self.request = Request(predictor, row, transport.publish, smoke)',
             'self.request = DirectRequest(predictor, row, transport.publish, smoke, earlier=earlier)'),
        ), DirectRequest=DirectRequest, earlier=earlier)

        sources = {source_layer(anchor, earlier): anchor for anchor in ANCHORS}

        def _before_norm(self, layer):
            def hook(_module, args, kwargs):
                if self.observer.phase == 'decode':
                    step = self.observer.calls - 2
                    self.transfer.pass_gate(step, layer)
                    target = self.sources.get(layer)
                    if target is not None:
                        z = args[0] if args else kwargs['hidden_states']
                        self._enqueue(step, target, z)
            return hook

        def _complete(self, _module, _args, _output):
            if self.observer.phase == 'decode':
                fields, self.fields = self.fields, []
                if len(fields) != 54 or any(i != item[0] for i, item in enumerate(fields)):
                    raise ValueError('Missing or out-of-order true branch fields at commit')
                self._enqueue(self.observer.calls - 2, None, fields)

        def _enqueue(self, step, target, source):
            if self.error is not None:
                raise RuntimeError('Residual prediction worker failed') from self.error
            started = perf_counter_ns()
            if not 0 <= step < 64 or self.sequence >= len(self.pool.events):
                raise ValueError('Residual input exceeds the reserved request slots')
            producer, ready = self.pool.events[self.sequence]
            producer.record(self.torch.cuda.current_stream())
            self.messages.put_nowait((step, target, producer, ready, started, source))
            self.sequence += 1
            self.published += 1
            self.publish_ns += perf_counter_ns() - started

        def _consume(self):
            torch = self.torch
            stream = self.pool.stream
            try:
                with torch.inference_mode():
                    while (message := self.messages.get()) is not None:
                        step, target, producer, ready, started, source = message
                        with torch.cuda.stream(stream):
                            stream.wait_event(producer)
                            if target is None:
                                result = self.pool.values[step]
                                for field, value, _ in source:
                                    result[field].copy_(value.reshape(2048), non_blocking=True)
                                    if value.is_cuda:
                                        self.d2h_bytes += 4096
                            else:
                                if not source.is_cuda or source.dtype != torch.bfloat16 or source.numel() != 2048:
                                    raise ValueError('Group residual must be one real GPU BF16 vector')
                                result = self.pool.anchors[step, ANCHORS.index(target)]
                                result.copy_(source.reshape(2048), non_blocking=True)
                                self.d2h_bytes += 4096
                            ready.record(stream)
                        ready.synchronize()
                        self.queue_ns += perf_counter_ns() - started
                        del message, source
                        self.request.consume(step, target, result)
                    self.request.close()
            except BaseException as error:
                self.error = error

        finish = _derive(infinity6544_capture.Capture.finish, (
            ('steps * 26', 'steps * len(ANCHORS)'),
        ))

    return Capture


class DiagnosticTransport(infinity6544_transport.Transport):
    """Observe completed native copies at Gate before canceling queued work."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.samples = []
        self.gates = {}
        self.ids_ready = {}
        self.before_gate = defaultdict(list)

    def bind_topology(self, topology):
        groups = [(ids, len(members) > 1) for _, members in topology for ids in members]
        snapshot = self.handle.get_topology_snapshot()
        if len(snapshot) != len(groups) or any(a[1] != b[1] for a, b in zip(snapshot, groups, strict=True)):
            raise ValueError('The native topology does not identify the expert copy samples')
        nodes = {tensor: node for node, (tensors, sparse) in enumerate(groups) if sparse for tensor in tensors}
        self.expert_nodes = {layer: tuple(nodes[tensor] for tensor in ids)
                             for layer, ids in self.tensor_ids.items()}
        if len({node for ids in self.expert_nodes.values() for node in ids}) != 25 * 64:
            raise ValueError('Native node mapping overlaps routed experts')

    def publish(self, step, layer, ranked):
        self.ids_ready[step, layer] = perf_counter_ns()
        super().publish(step, layer, ranked)

    def pass_gate(self, step, layer):
        self.gates[step, layer] = perf_counter_ns()
        samples = self.handle.drain_prefetch_samples()
        for sample in samples:
            key = sample.generation - 1, sample.layer_id
            if sample.outcome == 'copied' and (key not in self.gates or key == (step, layer)):
                if sample.tensor_id not in self.expert_nodes[sample.layer_id]:
                    raise ValueError('A native copy completed for the wrong physical layer')
                self.before_gate[key].append(sample.tensor_id)
        self.samples.extend(samples)
        super().pass_gate(step, layer)

    finish = _derive(infinity6544_transport.Transport.finish, (
        ('samples = self.handle.drain_prefetch_samples()',
         'samples = self.samples + self.handle.drain_prefetch_samples()'),
    ))

    def measurements(self, ids):
        from statistics import fmean

        matched = sum(len(set(tensors).intersection(
            self.expert_nodes[layer][expert] for expert in ids[step * 26 + layer - 1]))
            for (step, layer), tensors in self.before_gate.items())
        leads = [(self.gates[t, l] - ns) / 1e6 for (t, l), ns in self.ids_ready.items()
                 if l in ANCHORS[1:] and (t, l) in self.gates]
        return dict(completed_before_gate=sum(map(len, self.before_gate.values())),
                    matched_completed_before_gate=matched,
                    next_group_id_lead_ms=fmean(leads) if leads else None,
                    next_group_lead_events=len(leads))
