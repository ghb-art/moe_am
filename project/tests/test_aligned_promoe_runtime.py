"""CPU tests for request isolation, public queue semantics and native BF16 dispatch."""

from contextlib import nullcontext
from threading import Event
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from moe_am.aligned_promoe import LAYOUTS, prompt_ids, stage_profile
from moe_am.aligned_promoe_runtime_cache import FetchScheduler, slot_counts
from moe_am.aligned_promoe_train import SPECS, layer_mapping
from moe_am.common import read_json, sha_file
from moe_am.wc_data import ROOT
from moe_am.wc_promoe import load_predictors, verify

try:
    import torch
except ImportError:
    torch = None


class Scheduling(unittest.TestCase):
    def test_layout_and_mapping(self):
        self.assertEqual([i for i, c in enumerate(slot_counts(428, 26)) if c == 17],
                         [0, 1, 3, 5, 7, 8, 10, 11, 14, 17, 20, 23])
        self.assertEqual(slot_counts(2400, 40), [60] * 40)
        for family, (n, experts, k, _, _) in SPECS.items():
            layout = LAYOUTS[family]
            self.assertLess(layout.slots * layout.expert_bytes, layout.allocator)
            ranges = layer_mapping(n, family)
            self.assertEqual(ranges[0], (0, 0))
            self.assertEqual(ranges[n], (0, 3 if family == 'deepseek' else 1))
            self.assertEqual(ranges[1], (ranges[n][1], 4))
            self.assertEqual(sorted(j for span in ranges.values() for j in range(*span)), list(range(n)))
            self.assertTrue(all(j >= i or i == n for i, span in ranges.items() for j in range(*span)))
            self.assertLessEqual(k, min(slot_counts(layout.slots, n)))

    def test_prompts(self):
        row = dict(input_ids=[9], prompt='A prompt')
        tokenizer = Mock()
        tokenizer.encode.return_value = [3, 4]
        self.assertEqual(prompt_ids('deepseek', row, tokenizer), [9])
        self.assertEqual(prompt_ids('qwen', row, tokenizer), [3, 4])
        tokenizer.encode.assert_called_once_with(row['prompt'], add_special_tokens=True, truncation=False)

    def test_prefill_wider_than_cache(self):
        writes = []
        with FetchScheduler([2, 2], lambda *args: writes.append(args)) as cache:
            for layer in (1, 0):
                for e in cache.demand(layer, list(range(7))):
                    slot = cache.acquire(layer, e)
                    self.assertIn(slot, range(2*layer, 2*layer+2))
                    cache.release(layer, e, ('last_use', layer, e))
            self.assertEqual(cache.finish()['evictions'], 10)
            for layer, e, _, start, stop, fence in writes:
                self.assertEqual((start, stop), (0, 3))
                self.assertEqual(fence, ('last_use', layer, e-2) if e >= 2 else None)
            cache.reset()
            self.assertTrue(all(not table for table in cache.lru))

    def test_preempt_resumes_at_next_projection_and_drops_unstarted_guesses(self):
        copying, resume = Event(), Event()
        writes = []

        def copy(layer, expert, slot, start, stop, fence):
            writes.append((layer, expert, start, stop))
            if expert == 1 and start == 0:
                copying.set()
                if not resume.wait(3):
                    raise TimeoutError()

        with FetchScheduler([3], copy) as cache:
            cache.demand(0, [0])
            cache.acquire(0, 0)
            cache.release(0, 0, None)
            cache.predict(0, [1, 2])
            self.assertTrue(copying.wait(3))
            order = cache.demand(0, [3, 1, 0])
            resume.set()
            self.assertEqual(order, [0, 1, 3])
            for expert in order:
                cache.acquire(0, expert)
                cache.release(0, expert, None)
            stats = cache.finish()
            self.assertEqual(stats['prefetch_projections'], 1)
            self.assertEqual(stats['active_at_gate'], 1)
            self.assertEqual(writes, [(0, 0, 0, 3), (0, 1, 0, 1), (0, 1, 1, 3), (0, 3, 0, 3)])

    def test_priority_across_layers_and_partial_hit(self):
        copying, resume = Event(), Event()
        writes = []

        def copy(layer, expert, slot, start, stop, fence):
            writes.append((layer, expert, start, stop))
            if layer == 2 and expert == 3 and start == 0:
                copying.set()
                if not resume.wait(3):
                    raise TimeoutError()

        with FetchScheduler([2, 2, 3], copy) as cache:
            cache.predict(2, [3, 4])
            self.assertTrue(copying.wait(3))
            cache.predict(1, [0])
            cache.predict(0, [1])
            self.assertEqual(cache.demand(2, [2]), [2])
            resume.set()
            cache.acquire(2, 2)
            cache.release(2, 2, None)
            with cache.cv:
                self.assertTrue(cache.cv.wait_for(lambda: not cache.current and not cache.speculative, 3))
            self.assertEqual([w[0] for w in writes], [2, 2, 0, 0, 0, 1, 1, 1])
            self.assertEqual(cache.demand(2, [7, 3, 2]), [2, 3, 7])
            for expert in [2, 3, 7]:
                cache.acquire(2, expert)
                cache.release(2, expert, None)
            self.assertEqual(cache.finish()['partial_at_gate'], 1)
            self.assertEqual(writes[-2], (2, 3, 1, 3))

    def test_promote_hit_before_first_miss_and_upgrade_last_chunk(self):
        last_copy, resume = Event(), Event()
        writes = []

        def copy(layer, expert, slot, start, stop, fence):
            writes.append((expert, start, stop))
            if expert == 2 and start == 2:
                last_copy.set()
                if not resume.wait(3):
                    raise TimeoutError()

        with FetchScheduler([2], copy) as cache:
            for expert in cache.demand(0, [0, 1]):
                cache.acquire(0, expert)
                cache.release(0, expert, None)
            cache.predict(0, [2, 0])
            self.assertTrue(last_copy.wait(3))
            order = cache.demand(0, [2, 0])
            resume.set()
            self.assertEqual(order, [0, 2])
            for expert in order:
                cache.acquire(0, expert)
                cache.release(0, expert, None)
            self.assertEqual(cache.finish()['evictions'], 1)
            self.assertEqual(writes, [(0, 0, 3), (1, 0, 3), (2, 0, 1), (2, 1, 2), (2, 2, 3)])

    def test_copy_error_wakes_consumer(self):
        with self.assertRaisesRegex(RuntimeError, 'copy failed'):
            with FetchScheduler([1], Mock(side_effect=OSError())) as cache:
                cache.demand(0, [9])
                cache.acquire(0, 9)

    def test_terminal_guesses_are_completed_and_cached(self):
        writes = []
        with FetchScheduler([3], lambda *args: writes.append(args)) as cache:
            cache.begin_request()
            cache.predict(0, [1, 2])
            first = cache.finish(complete_prefetch=True)
            self.assertEqual(first['resident_at_start'], 0)
            self.assertEqual(first['prefetch_projections'], 6)
            cache.begin_request()
            cache.predict(0, [2, 1])  # Hits can complete without a copy-worker callback.
            self.assertEqual(cache.finish(complete_prefetch=True)['resident_at_start'], 2)
            self.assertEqual(list(cache.lru[0]), [2, 1])
            cache.begin_request()
            self.assertEqual(cache.demand(0, [2, 1], 'prefill'), [2, 1])
            for e in (2, 1):
                cache.acquire(0, e, 'prefill')
                cache.release(0, e, None)
            final = cache.finish(complete_prefetch=True)
            self.assertEqual(final['prefill_hits'], 2)
            self.assertEqual(final['prefill_ready'], 2)
            self.assertEqual(len(writes), 6)

    def test_ready_after_gate_is_counted_at_use(self):
        with FetchScheduler([2], lambda *_: None) as cache:
            cache.demand(0, [3], 'decode')
            with cache.cv:
                self.assertTrue(cache.cv.wait_for(lambda: not cache.precise and not cache.current, 3))
            cache.acquire(0, 3, 'decode')
            cache.release(0, 3, None)
            profile = stage_profile(cache.stats)
            self.assertEqual(profile['decode_stage_hit_rate'], 0.)
            self.assertEqual(profile['decode_stage_ready_rate'], 1.)
            self.assertIsNone(profile['prefill_stage_hit_rate'])


def tiny_model(family, max_positions=64):
    from transformers.models.deepseek_v2 import DeepseekV2Config, DeepseekV2ForCausalLM
    from transformers.models.qwen3_5_moe import Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM

    _, experts, k, dense, _ = SPECS[family]
    shared = dict(hidden_size=2048, vocab_size=83, num_hidden_layers=4+dense, num_experts_per_tok=k,
                  num_key_value_heads=2, num_attention_heads=2, moe_intermediate_size=4, bos_token_id=1,
                  pad_token_id=0, eos_token_id=None, max_position_embeddings=max_positions,
                  attn_implementation='eager', experts_implementation='eager')
    if dense:
        cfg = DeepseekV2Config(**shared, intermediate_size=16, n_routed_experts=experts,
                               first_k_dense_replace=1, kv_lora_rank=16, q_lora_rank=16,
                               qk_rope_head_dim=16, qk_nope_head_dim=16, v_head_dim=32)
        model = DeepseekV2ForCausalLM(cfg)
    else:
        cfg = Qwen3_5MoeTextConfig(**shared, num_experts=experts, shared_expert_intermediate_size=4,
                                   head_dim=32, linear_key_head_dim=8, linear_value_head_dim=8,
                                   linear_num_key_heads=2, linear_num_value_heads=2)
        model = Qwen3_5MoeForCausalLM(cfg)
    return model.bfloat16().requires_grad_(False).eval()


class CPUTransfer:
    """Use real tensor slices and CPU completion in place of CUDA for the tiny models."""
    def __init__(self, layers, nslots, experts):
        from moe_am.aligned_promoe_runtime import host_layer, projections
        self.device = torch.device('cpu')
        self.intermediate = 4
        self.masters = [host_layer(l.mlp.experts, experts, 4, lambda: None, False) for l in layers]
        self.views = [projections(torch.empty(3 * 2048 * 4, dtype=torch.bfloat16), 4) for _ in range(nslots)]
        self.snapshots = []

    def copy(self, layer, expert, index, start, stop, fence):
        gu, down = self.views[index]
        src_gu, src_down = self.masters[layer][expert]
        for part in range(start, stop):
            if part == 2:
                down.copy_(src_down)
            else:
                r = slice(part*4, part*4+4)
                gu[r].copy_(src_gu[r])

    def snapshot(self, output):
        self.snapshots.append(output.clone())
        return self, output.reshape(1, 2048).clone()

    def used(self):
        return self

    def synchronize(self):
        pass

    def drain(self):
        pass


@unittest.skipUnless(torch is not None, 'Requires pinned CPU image')
class CPUGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_wildchat_profile_warmup_uses_multitoken_rows_only(self):
        from moe_am import aligned_promoe as adapter

        lengths = [2, 1, 2, 2, 2, 1, 2, 1]
        rows = [dict(id=i, input_ids=[0]*length) for i, length in enumerate(lengths)]
        ctx = SimpleNamespace(family='deepseek', budget_bytes=LAYOUTS['deepseek'].budget, guard=Mock(),
                              max_new_tokens=2, emit=Mock(), options={}, rows=rows)
        engine = MagicMock()
        engine.generate.side_effect = [dict(promoe=dict(decode_hits=i, decode_misses=1,
                                                       decode_ready=1, decode_unready=i))
                                       for i in range(1, len(rows)+1)]
        mapping = layer_mapping(SPECS['deepseek'][0], 'deepseek')
        build = Mock(return_value=(engine, None, 512))
        _, totals, subset = adapter._measure(ctx, build, LAYOUTS['deepseek'], [], {}, mapping, perf_counter_ns())
        self.assertEqual(ctx.emit.call_count, len(rows))
        self.assertEqual(totals['decode_hits'], sum(range(1, len(rows)+1)))
        # Fifth multi-token prompt is row 7. Its decode and the final row both count.
        profile = stage_profile(subset)
        self.assertEqual(profile['decode_stage_experts'], 17)
        self.assertAlmostEqual(profile['decode_stage_hit_rate'], 15/17)
        self.assertAlmostEqual(profile['decode_stage_ready_rate'], 2/17)

    def _exercise(self, family):
        from moe_am.aligned_promoe_runtime import Engine, RoutedExperts, predict_one
        from moe_am.collector import generation_config
        torch.manual_seed(91)
        n, experts, k, dense, _ = SPECS[family]
        assets = ROOT/'assets'/family/'calibrate'
        if not (assets/'measurement.json').is_file():
            self.skipTest('Requires verified WildChat predictors')
        directory = assets/'attempts'/read_json(assets/'measurement.json')['attempt']
        # These immutable v1 files only test compatibility, never D1 execution.
        sealed = {'deepseek': 'b8600dc0c282360e12156e1f6322093a2b4f0a9bf7dcd28edfe4ca48fdc9a8cb',
                  'qwen': '6b195b46dbd1500b0b689e7e66b2ffafc655405ae7a8970045774af0e2667745'}
        self.assertEqual(sha_file(directory/'manifest.json'), sealed[family])
        for name, expected in read_json(directory/'manifest.json')['files'].items():
            self.assertEqual(sha_file(directory/name), expected)
        with self.assertRaisesRegex(ValueError, 'identity'):
            verify(family, directory)
        heads, _ = load_predictors(directory, family)
        self.assertEqual(len(heads), n)
        with torch.inference_mode():
            state = torch.randn(1, 2048)
            for head in heads.values():
                expected = head(state).sort(dim=-1, descending=True).indices[0, :k].tolist()
                self.assertEqual(predict_one(head, state, experts, k), expected)

        # Four decoder blocks retain the real gate widths and one cross-token head per prefix target.
        model = tiny_model(family)
        layers = model.model.layers[dense:]
        inputs = torch.tensor([[8, 7, 15, 22]])
        observed = []

        def capture(_layer, _args, output):
            if output.shape[1] == 1:
                observed.append(output.detach().clone())

        handles = [layers[i].register_forward_hook(capture) for i in (0, 3)]
        native = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                generation_config=generation_config(model, 4)).sequences[0, 4:].tolist()
        for handle in handles:
            handle.remove()
        mapping = layer_mapping(4, family)
        chosen = {(s, t): heads[n if s == 4 else s, t] for s, span in mapping.items() for t in range(*span)}
        transfer = CPUTransfer(layers, 4*k, experts)
        engine = Engine(model, layers, [k]*4, chosen, mapping, experts, k, transfer, lambda: None)
        for i, layer in enumerate(layers):
            block = layer.mlp
            block.experts = RoutedExperts(engine, i, block.experts.act_fn)
        with engine:
            for index in range(2):
                transfer.snapshots.clear()
                result = engine.generate(inputs[0].tolist(), 4)
                self.assertEqual(result['generated_ids'], native)
                self.assertEqual(result['decode_steps'], 3)
                self.assertEqual(result['promoe']['predicted_experts'], k * (12 - mapping[4][1]))
                self.assertEqual(result['promoe']['resident_at_start'], index * 4 * k)
                self.assertEqual(result['promoe']['previous_terminal_layers'], index * mapping[4][1])
                self.assertEqual(result['promoe']['decode_hits'] + result['promoe']['decode_misses'], 12*k)
                self.assertEqual(result['promoe']['decode_ready'] + result['promoe']['decode_unready'], 12*k)
                self.assertEqual(len(transfer.snapshots), 6)
                for got, expected in zip(transfer.snapshots, observed, strict=True):
                    torch.testing.assert_close(got, expected, rtol=0, atol=0)
                self.assertFalse(engine.predictor.jobs)
                self.assertAlmostEqual(result['e2e_ms'], result['prefill_ms'] + result['decode_ms'])
                self.assertAlmostEqual(result['request_ms'], result['e2e_ms'] + result['drain_ms'])
                self.assertEqual(result['ttft_ns'] + result['token_span_ns'], result['e2e_ns'])
            transfer.snapshots.clear()
            one = engine.generate([8], 1)
            self.assertIsNone(one['decode_ms'])
            self.assertEqual(len(transfer.snapshots), 2)
            self.assertEqual(one['promoe'].get('predicted_experts', 0), 0)
            self.assertEqual(one['promoe']['resident_at_start'], 4*k)
            self.assertEqual(one['promoe']['terminal_prediction_layers'], mapping[4][1])
            self.assertEqual(one['promoe']['single_token_prompts'], 1)
            same = engine.generate([8], 3)
            self.assertEqual(same['promoe']['predicted_experts'], 2*4*k)
            self.assertEqual(same['promoe']['decode_hits'] + same['promoe']['decode_misses'], 3*4*k)
            self.assertEqual(same['promoe']['previous_terminal_layers'], mapping[4][1])
            again = engine.generate(inputs[0].tolist(), 1)
            self.assertEqual(again['promoe'].get('predicted_experts', 0), 0)
            self.assertEqual(again['promoe']['terminal_prediction_layers'], 0)

    def test_staged_transfer_slices_and_fences(self):
        from moe_am.aligned_promoe_runtime import Transfer, projections
        # Run the production projection slicing on CPU, replacing the stream context only.
        transfer = Transfer.__new__(Transfer)
        transfer.intermediate = 4
        transfer.stream = Mock()
        source = torch.arange(48)
        transfer.masters = [[projections(source, 4)]]
        transfer.staging = projections(torch.empty_like(source), 4)
        target = torch.empty_like(source)
        transfer.views = [projections(target, 4)]
        fence = object()
        with patch.object(torch.cuda, 'stream', return_value=nullcontext()):
            for transfer.pinned_layers in (0, 1):
                for start, stop in ((0, 1), (1, 2), (2, 3), (1, 3), (0, 3)):
                    target.fill_(-1)
                    transfer.copy(0, 0, 0, start, stop, fence)
                    expected = torch.full_like(target, -1)
                    expected[16*start:16*stop] = source[16*start:16*stop]
                    self.assertTrue(torch.equal(target, expected))
                    transfer.stream.wait_event.assert_called_with(fence)
        self.assertEqual(transfer.stream.synchronize.call_count, 10)

    def test_deepseek(self):
        self._exercise('deepseek')

    def test_qwen(self):
        self._exercise('qwen')
