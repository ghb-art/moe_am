"""CPU-only tests for the shared WildChat trajectory and predictor boundaries."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from moe_am import wc_promoe as wc
from moe_am.wc_data import INPUTS, load, validate, SIZES

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(INPUTS.is_dir(), 'Frozen WildChat inputs required')
class Split(unittest.TestCase):
    def test_boundaries(self):
        sets = {name: load(name) for name in SIZES}
        validate(sets)
        for family in wc.trainer.SPECS:
            meta = wc.identity(family)
            self.assertEqual(meta['train'] + meta['validation'], [r['id'] for r in sets['calibration']])
            self.assertEqual((len(meta['train']), len(meta['validation'])), (45, 5))
            self.assertFalse(set(meta['train'] + meta['validation']) & {r['id'] for r in sets['d3']})
        self.assertEqual(wc.INPUTS['deepseek'],
                         wc.digest([wc.digest(r['input_ids']) for r in sets['calibration']]))

    def test_verify_manifest_without_torch(self):
        # Schema-and-hash fixture only, never passed to torch.
        meta = wc.identity('deepseek')
        records = [dict(id=r['id'], model_input_sha256=wc.digest(r['input_ids']),
                        decode_steps=2, stop_reason='eos') for r in load('calibration')]
        meta.update(records=records, trace_digest=wc.digest(records), dali_tokens=50, heads={},
                    validation_recall=0., files={})
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest/'sep').mkdir()
            for src, span in meta['mapping'].items():
                for dst in range(*span):
                    size = 1 if int(src) == meta['layers'] else 2
                    name = f'{src}-{dst}'
                    meta['heads'][name] = dict(hidden=1024, parameters=2049*1024+1025*64,
                                               last_train_loss=.01, last_validation_loss=.02, epochs=42,
                                               train_examples=size*45, validation_examples=size*5,
                                               total=size*5*6, hits=0)
                    (dest/'sep'/f'{name}.pt').write_bytes(b'fixture')
            (dest/'dali.safetensors').write_bytes(b'fixture')
            meta['files'] = {str(p.relative_to(dest)):wc.sha_file(p) for p in dest.rglob('*') if p.is_file()}
            wc.atomic_json(dest/'manifest.json', meta)
            self.assertEqual(wc.verify('deepseek', dest), meta)
            with self.assertRaises(ValueError):
                wc.verify('qwen', dest)
            (dest/'dali.safetensors').write_bytes(b'modified')
            with self.assertRaises(ValueError):
                wc.verify('deepseek', dest)
            (dest/'dali.safetensors').write_bytes(b'fixture')
            meta['train'][0] = load('d2')[0]['id']
            wc.atomic_json(dest/'manifest.json', meta)
            with self.assertRaises(ValueError):
                wc.verify('deepseek', dest)


@unittest.skipUnless(torch is not None, 'Pinned CPU image required')
class CaptureAndTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_examples_do_not_cross_requests(self):
        traces = []
        for items in ([], [0], [1, 2], [4, 5, 6]):
            row = torch.tensor(items, dtype=torch.long)
            x = row[:, None, None].expand(-1, 3, 2).bfloat16()
            y = (row*10)[:, None, None].expand(-1, 3, 1)
            traces.append((x, y, y.float()))
        current = wc.examples(traces, 1, 1)
        self.assertEqual(current[0][:, 0].tolist(), [0, 1, 2, 4, 5, 6])
        x, y, logits = wc.examples(traces, 3, 0)
        self.assertEqual(x[:, 0].tolist(), [1, 4, 5])
        self.assertEqual(y.flatten().tolist(), [20, 50, 60])
        self.assertTrue(torch.equal(y.float(), logits))
        with self.assertRaises(ValueError):
            wc.examples(traces[:2], 3, 0)

    def test_native_hooks_match_unmodified_model_and_reset(self):
        from tests.test_aligned_promoe_runtime import tiny_model, CPUTransfer
        from moe_am.aligned_promoe_runtime import RoutedExperts
        from moe_am.collector import generation_config
        from moe_am.wc_promoe_capture import Capture

        torch.manual_seed(37)
        for family, (_, experts, k, dense, _) in wc.trainer.SPECS.items():
            with self.subTest(family=family):
                model = tiny_model(family)
                layers = model.model.layers[dense:]
                ids = torch.tensor([[9, 8, 6]])
                outputs, gates, selected, scores = [], [], [], []

                def native_gate(module, args, output):
                    gates.append(args[0].detach().reshape(-1, 2048).clone())
                    scores.append(output[0].detach().float().clone())
                    selected.append(output[2].detach().clone())

                def native_layer(module, args, output):
                    outputs.append(output.detach().reshape(-1, 2048).clone())

                with ExitStack() as stack:
                    for layer in layers:
                        stack.callback(layer.mlp.gate.register_forward_hook(native_gate).remove)
                        stack.callback(layer.register_forward_hook(native_layer).remove)
                    result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                            generation_config=generation_config(model, 5))
                    tokens = result.sequences[0, ids.size(1):].tolist()

                def reshape(values):
                    return torch.cat(values[4:]).view(4, 4, -1)

                expected = reshape(gates)[1:].float().diff(dim=1).sum(dim=0, dtype=torch.float64)
                transfer = CPUTransfer(layers, 4*k, experts)
                engine = Capture(model, layers, [k]*4, None, None, experts, k, transfer, lambda: None)
                for i, layer in enumerate(layers):
                    layer.mlp.experts = RoutedExperts(engine, i, layer.mlp.experts.act_fn)
                with engine:
                    for _ in range(2):
                        x, y, logits, delta, actual, stop = engine.generate(ids[0].tolist(), 5)
                        self.assertEqual(actual, tokens)
                        self.assertEqual(stop, 'length')
                        self.assertTrue(torch.equal(x, reshape(outputs)))
                        self.assertTrue(torch.equal(y, reshape(selected)))
                        self.assertTrue(torch.equal(logits, reshape(scores)))
                        self.assertTrue(torch.equal(delta, expected))
                        x, y, logits, delta, _, _ = engine.generate([9], 1)
                        self.assertEqual(len(logits), 0)
                        self.assertEqual((len(x), len(y), int(delta.count_nonzero())), (0, 0, 0))

    def test_training_and_reloading_one_head(self):
        from safetensors.torch import load_file
        traces = [(torch.randn((3, 2, 2048), dtype=torch.bfloat16), logits.topk(6).indices, logits)
                  for logits in torch.randn(50, 3, 2, 64)]
        residual = torch.randn((1, 2048), dtype=torch.bfloat16)
        meta = dict(layers=2, experts=64, epochs=1, seed_base=1729, dali_shape=[1,2048], dali_tokens=100,
                    training_device='cpu', training_recipe=wc.released.recipe('deepseek'))
        with TemporaryDirectory() as tmp, patch.object(wc.trainer, 'layer_mapping', return_value={2:(0, 1)}):
            context = SimpleNamespace(family='deepseek', output=Path(tmp), guard=Mock())
            wc._fit(context, meta, traces, residual)
            head = wc.load_predictors(context.output, context.family)[0][2, 0]
            self.assertEqual(tuple(head(torch.ones(1, 2048)).shape), (1, 64))
            self.assertEqual(meta['heads']['2-0']['validation_examples'], 10)
            self.assertEqual(meta['heads']['2-0']['hidden'], 1024)
            self.assertEqual(meta['heads']['2-0']['epochs'], 1)
            self.assertTrue(torch.equal(load_file(str(context.output / 'dali.safetensors'))['residual'], residual))
            self.assertGreaterEqual(context.guard.call_count, 3)

    def test_public_early_stopping_and_gate_normalization(self):
        logits = torch.tensor([[.5, -2., .25, 4.]]).repeat(3, 1)
        normalized = wc.released.normalize(logits)
        torch.testing.assert_close(normalized.mean(-1), torch.zeros(3))
        torch.testing.assert_close(normalized.std(-1), torch.ones(3))
        values = (torch.randn(3, 16), logits.topk(2).indices, logits)
        cfg = wc.released.recipe('deepseek')
        self.assertEqual((cfg['hidden_size'], cfg['dropout'], cfg['lr']), (1024, .5, .0005))
        self.assertEqual((cfg['threshold'], cfg['threshold_window'], cfg['batch_size']), (.0005, 20, 8192))
        cfg.update(hidden_size=8, lr=0.)  # Force stable validation loss at the first eligibility point.
        guard = Mock()
        train = wc.released.bind(cfg, 2000, 'cpu', guard)
        model, metrics = wc.released.fit_head(train, values, values, 1, 3, 1729)
        self.assertEqual(metrics['epochs'], 41)
        self.assertEqual(guard.call_count, 41)
        self.assertEqual([m.original_name for m in model.children()],
                         ['Linear', 'LeakyReLU', 'Dropout', 'Linear'])

    def test_qwen_chunked_masters(self):
        from moe_am.wc_promoe_capture import _masters
        original = SimpleNamespace(gate_up_proj=torch.randn(256, 2, 2048, dtype=torch.bfloat16),
                                   down_proj=torch.randn(256, 2048, 1, dtype=torch.bfloat16))
        guard = Mock()
        with patch.object(torch.Tensor, 'pin_memory', lambda t:t.clone()):
            masters = _masters(original, 256, 1, guard, True)
        self.assertTrue(torch.equal(torch.stack([p[0] for p in masters]), original.gate_up_proj))
        self.assertTrue(torch.equal(torch.stack([p[1] for p in masters]), original.down_proj))
        self.assertGreaterEqual(guard.call_count, 16)

    def test_evaluation_imports_only_bound_predictors(self):
        with patch.object(wc, 'checked', return_value=(Path('/tmp'), {})):
            ctx = SimpleNamespace(family='deepseek', budget_bytes=0)
            with self.assertRaisesRegex(ValueError, 'budget'):
                wc.run(ctx)

    def test_native_evaluation_and_token_endpoints(self):
        from tests.test_aligned_promoe_runtime import tiny_model, CPUTransfer
        from moe_am.aligned_promoe_runtime import Engine, RoutedExperts
        from moe_am.collector import generation_config
        from moe_am import wc_promoe_capture
        from moe_am.wc_run import validate_metrics, base, digest

        for family, (_, experts, k, dense, revision) in wc.trainer.SPECS.items():
            with self.subTest(family=family), TemporaryDirectory() as tmp:
                model = tiny_model(family, max_positions=128)
                ids = [7, 6, 9]
                inputs = torch.tensor([ids])
                generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                           generation_config=generation_config(model, 65))
                layers = model.model.layers[dense:]
                tokenizer = Mock()
                tokenizer.encode.return_value = ids
                folder = Path(tmp)
                meta = dict(calibration_sha256='test', train=[], validation=[], layers=4, experts=experts,
                            epochs=1, seed_base=1729, training_device='cpu', training_recipe=wc.released.recipe(family))
                traces = [(torch.randn(3, 4, 2048).bfloat16(), logits.topk(k).indices, logits)
                          for logits in torch.randn(50, 3, 4, experts)]
                ctx = SimpleNamespace(family=family, output=folder, guard=Mock(), emit=Mock(), options={},
                                      budget_bytes=10, max_new_tokens=65,
                                      rows=[dict(id='test', input_ids=ids, prompt='fixture')])
                def evaluator(ctx, layout, counts, heads, mapping):
                    transfer = CPUTransfer(layers, sum(counts), experts)
                    engine = Engine(model, layers, counts, heads, mapping, experts, k, transfer, ctx.guard)
                    for i, layer in enumerate(layers):
                        layer.mlp.experts = RoutedExperts(engine, i, layer.mlp.experts.act_fn)
                    return engine, tokenizer, 128

                spec = (4, experts, k, dense, revision)
                layout = wc.promoe.Layout(10, 9, 4*k, 4, 4)
                with patch.object(wc, 'checked', return_value=(folder, meta)), \
                        patch.dict(wc.trainer.SPECS, {family:spec}), \
                        patch.dict(wc.promoe.LAYOUTS, {family:layout}), \
                        patch.object(wc_promoe_capture, 'evaluator', evaluator):
                    wc._fit(ctx, meta, traces, torch.zeros(3, 2048, dtype=torch.bfloat16),
                            lib=wc.native.library(ctx.guard))
                    settings = wc.run(ctx)
                self.assertEqual(settings['predictor_source'], 'independent WildChat decode traces')
                self.assertTrue(settings['cpp_worker'])
                self.assertEqual(settings['runtime'], wc.runtime_identity(family))
                self.assertEqual(settings['counters']['precise_hits'] + settings['counters']['precise_misses'],
                                 settings['counters']['demand_experts'])
                ctx.emit.assert_called_once()
                result = ctx.emit.call_args[0][1]
                self.assertEqual(result['generated_ids'], generated.sequences[0, len(ids):].tolist())
                self.assertEqual(result['decode_steps'], 64)
                self.assertEqual(result['stop_reason'], 'length')
                source = dict(id='test',category='code',input_ids_sha256=digest(ids))
                base.receipt(0,source,result,digest(ids),'fixture','fixture')
                self.assertGreater(result['promoe']['predicted_experts'], 0)
                validate_metrics(result)
