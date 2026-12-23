"""CPU-only tests of the pinned scheduler and the dual-model worker contract."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
except ModuleNotFoundError as error:
    raise unittest.SkipTest('Requires NumPy in the fixed CPU test container') from error

from moe_am import aligned_dali as worker
from moe_am import aligned_dali_runtime as runtime
from moe_am import aligned_dali_source as source


def cpu_policy():
    api = source.bindings(NS(no_grad=lambda: lambda f: f, bfloat16=None, nn=NS(functional=None)))
    runtime.configure_policy(api, [np.empty((64, 2048))]*2, [np.zeros(2048)], 64, 6, 32)
    return api


class Table:
    def __init__(self, *values):
        self.values = np.array(values, dtype=np.float32)

    def numel(self):
        return len(self.values)

    def numpy(self):
        return self.values


class PublicPolicy(unittest.TestCase):
    def test_source_and_environment(self):
        self.assertEqual(len(source.sources()), 10)
        with patch.dict(source.HASHES, {'LICENSE': '0'*64}):
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                source.sources()
        self.assertNotIn('/dali/python', worker.environment('qwen')['PYTHONPATH'])
        self.assertIn('/dali/python', worker.environment('deepseek')['PYTHONPATH'])
        self.assertIn('/dali', dict(worker.mounts()).values())

    def test_flashinfer_workspace_uses_the_executable_mount(self):
        for family in ('deepseek', 'qwen'):
            env = worker.environment(family)
            self.assertEqual(env['FLASHINFER_WORKSPACE_BASE'], '/tmp/aligned-dali-flashinfer')
            self.assertEqual(env['FLASHINFER_CUDA_ARCH_LIST'], '8.9')

    def test_residual_and_history_then_nonresident_candidates(self):
        api = cpu_policy()
        pf = api.prefetch
        counts = np.zeros(64, dtype=np.int32)
        counts[:6] = 1
        cached = np.zeros(64, dtype=np.uint8)
        cached[:2] = 1
        history = np.zeros(64, dtype=np.int32)
        history[5] = 8
        pf.record_actual_workload(1, None, history, set(), 8)
        pf.record_actual_workload(1, None, counts, set(), 1)
        self.assertAlmostEqual(float(pf.prev_workload_np[1][4]), .30)
        ids, scores, full = pf.select_prefetch_from_host(0, counts, cached)
        self.assertEqual(full, [5, 0, 1, 2, 3, 4])
        self.assertEqual(ids, [5, 2, 3, 4])
        self.assertAlmostEqual(scores[0], 1.45, places=5)
        slots = [object() for _ in range(8)]
        api.rt.prefetch_banks[1] = slots
        api.rt.prefetch_launch_done_event = object()
        bank = NS(expert_to_slot=np.full(64, -1), copy_experts_batch_async=Mock())
        pf.launch_dma_transfers(0, ids, scores, full, bank, None, max_dma_experts=1)
        self.assertEqual(api.rt.active_prefetches[1], {5: slots[0]})
        pf.record_actual_workload(1, None, counts, {2}, 1)
        self.assertEqual((pf.pf_activated_total, pf.pf_activated_hits, pf.pf_gpu_used_hits), (1, 1, 0))
        self.assertEqual(pf.acc_topk_total, 4)
        pf.reset_sequence()
        self.assertFalse(pf.prev_workload_np[1].any())

    def test_hot_and_cold_costs_and_miss_limit(self):
        solver = cpu_policy().solver
        solver.t_cpu_table = Table(0, 1, 5)
        solver.compute_gpu_table = Table(0, .2, .4)
        solver.trans_time = 2.
        counts = np.array([1, 1], dtype=np.int32)
        ready = np.array([1, 0], dtype=np.uint8)
        self.assertEqual(solver.assign(counts, ready)[:3], ([0], [], [1]))
        counts[:] = [0, 2]
        self.assertEqual(solver.assign(counts, ready)[1:4], ([1], [], 2.))
        self.assertEqual(solver.assign(counts, ready, 0)[:3], ([], [], [1]))

    def test_staggered_window_and_cache_transfer_priority(self):
        api = cpu_policy()
        manager = api.cache
        pool = NS(cache_size=32, slot_to_expert=np.arange(32), cached_mask_np=np.array([1]*32+[0]*32),
                  replace_cache_slot_from_gpu=Mock(), replace_cache_slot_from_host_async=Mock())
        api.rt.layer_pools = {0: pool, 1: pool}
        counts = np.zeros(64, dtype=np.int32)
        counts[50] = 8
        manager.on_layer_forward(0, counts, [], {}, None, True, 8)
        self.assertAlmostEqual(manager.workload_score[0, 50], .15)
        pool.replace_cache_slot_from_host_async.assert_called_once()
        counts[50] = 1
        for step in range(3):
            for layer in range(2):
                manager.on_layer_forward(layer, counts, [], {50: object()}, None)
        self.assertAlmostEqual(manager.workload_score[0, 50], 3.15)
        self.assertAlmostEqual(manager.workload_score[1, 50], .45)
        pool.replace_cache_slot_from_gpu.assert_called_once()
        self.assertEqual(api.rt.total_cache_swaps, 2)

    def test_full_width_quality_excludes_first_decode(self):
        actual = [[2, 3], [4, 7], [3, 9], [4, 8]]
        _, rows = runtime.quality(actual, [[7, 4], [4, 0]], 2, 2, 2, 1)
        self.assertEqual(rows, [dict(layer=2, first_hits=2, main_hits=1, main_exact=0)])
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            runtime.quality(actual, [], 2, 2, 2, 1)

    def test_worker_uses_selected_backend_and_original_seed_index(self):
        row = dict(id='r2', input_ids=[1, 2], prompt='test')
        for family, factory, budget in [('qwen', '_qwen', 24), ('deepseek', '_deepseek', 13)]:
            measure = Mock(return_value=(dict(generated_ids=[4, 5]), [9, 7]))
            pipeline = NS(top_k=8, profile={}, counters=lambda: dict(cpu=1))
            cfg = dict(model_index_sha256='h', request_ids=['r1', 'r2'], weights='fixture',
                       slots_per_layer=32, gpu_sample_bytes=budget*10**9)
            ctx = NS(family=family, guard=Mock(), emit=Mock(), model_path=Path('/model'), rows=[row],
                     max_new_tokens=9, budget_bytes=budget*10**9)
            with patch.object(worker, 'verify', return_value=cfg), patch.object(worker, 'sha_file', return_value='h'), \
                    patch.object(worker, factory, return_value=(pipeline, measure, 10)):
                summary = worker.run(ctx)
            measure.assert_called_once_with(row, 1)
            self.assertEqual(ctx.emit.call_args.args[1]['model_input_sha256'], worker.digest([9, 7]))
            self.assertEqual(summary['commit'], source.COMMIT)


class CpuEvent:
    def record(self, stream=None):
        return self

    def synchronize(self, *args):
        pass

    def wait_event(self, event):
        pass

    def query(self):
        return True


class CpuTorch:
    """Only redirect CUDA placement, events and pinned allocation for tiny CPU tensors."""
    def __init__(self, torch):
        self.backend = torch
        self.cuda = NS(Event=CpuEvent, Stream=lambda **_: CpuEvent(), current_stream=lambda *_: CpuEvent(),
                       synchronize=lambda *_: None, is_available=lambda: False, stream=lambda _: nullcontext())

    def __getattr__(self, key):
        function = getattr(self.backend, key)
        if key not in ('empty', 'zeros'):
            return function

        def allocate(*args, **kwargs):
            kwargs.pop('pin_memory', None)
            kwargs['device'] = 'cpu'
            return function(*args, **kwargs)
        return allocate


class ForwardOnCpu(unittest.TestCase):
    def test_model_hooks_keep_native_routes_and_one_shared_expert(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Requires the fixed PyTorch worker image')
        torch.set_num_threads(1)
        ids = torch.tensor([[1, 0]])
        weights = torch.tensor([[.8, .2]])
        x = torch.ones(1, 1, 2)
        bank = object()
        seen = []

        def invoke(actual, hidden, routes, probs, shared):
            self.assertIs(actual, bank)
            self.assertIs(routes, ids)
            self.assertIs(probs, weights)
            seen.append(1)
            return 2*hidden + shared()

        class Model(torch.nn.Module):
            def forward(self, hidden):
                return self.model.layers[1].mlp(hidden)

        class Block(torch.nn.Module):
            def forward(self, hidden):
                raise AssertionError('Expected DALI hook')

        block = Block()
        block.config = NS(n_shared_experts=1)
        block.gate = lambda _: (ids, weights, None)
        block.shared_experts = lambda x: 3*x
        block.experts = NS(generate_experts=bank)
        p = runtime.Pipeline.__new__(runtime.Pipeline)
        p.model = Model()
        p.model.model = NS(layers=[None, NS(mlp=block)])
        p.banks, p.offset, p.forward = [bank], 1, invoke
        p.api = NS(rt=Mock(), cache=Mock(), prefetch=Mock())
        with patch.object(torch.cuda, 'synchronize'), p.request(0):
            self.assertTrue(torch.equal(p.model(x), x*5))
        self.assertFalse(p.model._forward_pre_hooks)
        block.gate = lambda _: (None, weights, ids)
        block.shared_expert = lambda x: 6*x
        block.shared_expert_gate = lambda x: torch.zeros_like(x)
        with ExitStack() as stack:
            worker._install_qwen({0: (None, None, block, None)}, p, stack)
            self.assertTrue(torch.equal(block(x), x*5))
        self.assertEqual(len(seen), 2)

    def test_actual_public_forward_submits_before_gpu_then_merges(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Requires the fixed PyTorch worker image')
        api = source.bindings(CpuTorch(torch))
        rt = api.rt
        layout = runtime.Layout(tuple((i*256, 16, torch.float32, (2, 2)) for i in range(3)),
                                768, torch.float32, (2, 2))
        rt.ensure_cuda_initialized(layout, 2, 'cpu')
        pool = api.pool()
        pool.layer_id, pool.expert_num, pool.cache_size, pool.device = 0, 4, 0, 'cpu'
        pool.expert_to_slot = np.full(4, -1, dtype=np.int32)
        pool.cached_mask_np = np.zeros(4, dtype=np.uint8)
        pool.layer_compute_done_event, pool.layout, pool.scale_dtype = CpuEvent(), layout, torch.float32
        pool.host_packed = [torch.full((768,), i, dtype=torch.uint8) for i in range(4)]
        pool.h2d = lambda storage, eid: storage.copy_(pool.host_packed[eid])
        pool.allocate_and_init_cache(np.array([0], dtype=np.int32))
        rt.layer_pools[0] = pool
        op = api.expert()
        op.expert_num, op.layer_id, op.pool, op.out_device, op._has_cpp_moe_batch = 4, 0, pool, 'cpu', False
        op._cpu_mask_np = np.zeros(4, dtype=np.bool_)
        op._cpu_lut_host = torch.zeros(4, dtype=torch.bool)
        api.solver.set_profile(torch.tensor([0., 1.]), torch.tensor([0., .2]), 2.)
        events = []
        op.moe = NS(forward=lambda *args: args)

        def submit(_args):
            events.append('submit')
            rt.pin_output.fill_(3.)
            self.assertEqual(rt.pin_expert_ids[0].tolist(), [2048, 1])

        def expert(x, *args):
            events.append('gpu')
            return x * 2

        op.cpu_infer = NS(submit=submit, sync=lambda: events.append('sync'))
        op._run_expert_mlp = expert
        ids = torch.tensor([[0, 1]])
        out = op.forward(torch.ones(1, 2), ids, torch.ones(1, 2))
        self.assertEqual(events, ['submit', 'gpu', 'sync'])
        self.assertEqual(ids.tolist(), [[0, 1]])
        self.assertEqual(out.tolist(), [[5., 5.]])
        self.assertEqual((rt.total_cpu_experts_assigned, rt.total_gpu_cached_assigned), (1, 1))
        # The unmodified long-prefill branch bypasses the CPU scheduler and streams misses.
        out = op.forward(torch.ones(256, 2), ids.expand(256, -1), torch.ones(256, 2), seq_len_in_step=256)
        self.assertEqual(events[-2:], ['gpu', 'gpu'])
        self.assertEqual(rt.total_gpu_miss_assigned, 1)
        self.assertTrue(torch.equal(out, torch.full_like(out, 4.)))


if __name__ == '__main__':
    unittest.main()
