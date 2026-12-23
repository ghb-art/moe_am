"""Send revealed branch increments to one CPU worker after each group anchor."""
from contextlib import ExitStack
from queue import Queue
from threading import Thread
from time import perf_counter_ns

from .infinity6544_predictor import Request
from .warm_block_handoff import ANCHORS


class Buffers:
    def __init__(self, torch, smoke):
        self.values = torch.empty((64, 54, 2048), dtype=torch.bfloat16, pin_memory=True)
        self.residuals = (torch.empty((8, 26, 2048), dtype=torch.bfloat16, pin_memory=True)
                          if smoke else None)
        self.stream = torch.cuda.Stream()
        self.events = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(64 * 8)]


class Capture:
    def __init__(self, model, observer, buffers, predictor, row, transport, guard, smoke):
        self.model = model
        self.observer = observer
        self.pool = buffers
        self.torch = observer.torch
        self.request = Request(predictor, row, transport.publish, smoke)
        self.transfer = transport
        self.guard = guard
        self.smoke = smoke
        self.messages = Queue(maxsize=64 * 8 + 1)
        self.worker = Thread(target=self._consume, name='infinity-6544-cpu')
        self.fields = []
        self.sequence = 0
        self.published = 0
        self.error = None
        self.d2h_bytes = 0
        self.publish_ns = 0
        self.queue_ns = 0

    def _consume(self):
        try:
            with self.torch.inference_mode():
                while (item := self.messages.get()) is not None:
                    step, target, completion, submitted, sources = item
                    completion.synchronize()
                    self.queue_ns += perf_counter_ns() - submitted
                    # The tuple retains CUDA sources through the transfer fence.
                    del sources, item
                    self.request.consume(step, target, self.pool.values[step],
                        None if self.pool.residuals is None else self.pool.residuals[step])
            self.request.close()
        except BaseException as error:
            self.error = error

    def _capture(self, field, value, *, residual=False):
        if self.observer.phase == 'decode':
            if value.dtype != self.torch.bfloat16 or value.numel() != 2048:
                raise ValueError('Expected one true BF16 DeepSeek branch')
            self.fields.append((field, value, residual))

    def _out(self, field, attention=False):
        def hook(_module, _args, output):
            self._capture(field, output[0] if attention else output)
        return hook

    def _send(self, step, target):
        if self.error is not None:
            raise RuntimeError('CPU predictor failed') from self.error
        start = perf_counter_ns()
        torch = self.torch
        producer, completed = self.pool.events[self.sequence]
        producer.record(torch.cuda.current_stream())
        stream = self.pool.stream
        stream.wait_event(producer)
        fields, self.fields = self.fields, []
        with torch.cuda.stream(stream):
            for field, value, residual in fields:
                dest = self.pool.residuals if residual else self.pool.values
                dest[step, field].copy_(value.reshape(2048), non_blocking=True)
                if value.is_cuda:
                    self.d2h_bytes += 4096
            completed.record(stream)
        self.messages.put_nowait((step, target, completed, start, fields))
        self.sequence += 1
        self.published += 1
        self.publish_ns += perf_counter_ns() - start

    def _before_norm(self, layer):
        def hook(_module, args, kwargs):
            if self.observer.phase != 'decode':
                return
            step = self.observer.calls - 2
            self.transfer.pass_gate(step, layer)
            if self.smoke and layer <= 25:
                self._capture(layer, args[0] if args else kwargs['hidden_states'], residual=True)
            target = layer + 1
            if target in ANCHORS:
                self._send(step, target)
        return hook

    def _complete(self, _module, _args, _output):
        if self.observer.phase == 'decode':
            self._send(self.observer.calls - 2, None)

    def install(self, stack):
        def add(handle):
            stack.callback(handle.remove)
        add(self.model.model.embed_tokens.register_forward_hook(self._out(0)))
        for layer, block in enumerate(self.model.model.layers):
            add(block.self_attn.register_forward_hook(self._out(1 + 2 * layer, attention=True)))
            add(block.post_attention_layernorm.register_forward_pre_hook(self._before_norm(layer), with_kwargs=True))
            if layer <= 25:
                add(block.mlp.register_forward_hook(self._out(2 + 2 * layer)))
        add(self.model.register_forward_hook(self._complete))

    def start(self):
        self.worker.start()

    def finish(self, steps, verify=True):
        self.messages.put_nowait(None)
        self.worker.join(timeout=15)
        if self.worker.is_alive():
            raise TimeoutError('CPU predictor did not drain')
        if self.error is not None:
            raise RuntimeError('CPU predictor failed') from self.error
        if not verify:
            return
        if (self.request.commits != steps or self.published != steps * 8
                or len(self.request.anchor_core_ns) != steps * len(ANCHORS)
                or self.fields or (self.smoke and self.request.residual_checks != steps * 26)):
            raise ValueError('Incomplete real BF16 branch or token delivery')
