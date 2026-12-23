"""Host-side launch, evidence and frozen input checks without starting a GPU."""
import tempfile
import unittest
from pathlib import Path
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from moe_am import aligned_five as suite, gamma_async_guard
from moe_am.common import digest, atomic_json, sha_file


class Five(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=str(i), prompt='word '+str(i), input_ids=[i, 2],
                          input_ids_sha256='source'+str(i), category='a') for i in range(2)]
        self.expected = [digest(row['input_ids']) for row in self.rows]
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.cfg = dict(family='deepseek', method='dali', requests=2, options={}, smoke=True,
                        model_directory='model', budget_bytes=13_000_000_000, max_new_tokens=65,
                        rows_sha256=suite.STREAM, public_commit=suite.METHODS['dali'])
        self.job = dict(binding=digest(self.cfg), attempt_nonce='abc', stage='af-smoke-deepseek-dali')
        for name, value in [('ROOT',self.out), ('inputs',lambda:(self.rows, {}, [])),
                            ('fingerprints',lambda family:self.expected)]:
            change = patch.object(suite, name, value)
            change.start()
            self.addCleanup(change.stop)

    def result(self, index=0):
        return dict(input_ids=self.rows[index]['input_ids'], generated_ids=[3,4], decode_steps=1,
                    stop_reason='eos', prefill_ms=10., decode_ms=5., request_ms=15.)

    def test_methods(self):
        self.assertEqual(tuple(suite.METHODS), ('dali','finemoe','fate','mixtral','promoe'))
        with self.assertRaises(ValueError):
            suite.module('infinity')
        for method in suite.METHODS:
            self.assertTrue(callable(suite.module(method).run))
        self.assertNotEqual(suite.ROOT, suite.old.ROOT)
        self.assertNotEqual(suite.location('qwen','fate',True), suite.location('qwen','fate',False))

    def test_fail_closed_on_wrong_tokens_order_length_or_time(self):
        for change in (dict(input_ids=[9]), dict(model_input_sha256='bad'), dict(decode_steps=2),
                       dict(generated_ids=[1]*66,decode_steps=65), dict(prefill_ms=float('nan')),
                       dict(generated_ids=[False, 2]), dict(decode_ms=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                suite.receipt(0, self.rows[0], self.result()|change, self.expected[0], 'b','n')
        data = self.result()|dict(generated_ids=[4], decode_steps=0, decode_ms=None)
        self.assertEqual(suite.receipt(0,self.rows[0],data,self.expected[0],'b','n')['decode_steps'],0)
        for order in ([1,0], [0], [0,0]):
            def fake(ctx):
                for i in order:
                    ctx.emit(ctx.rows[i], self.result(i))
                return {}
            with patch.object(suite, 'module',return_value=SimpleNamespace(run=fake)), self.assertRaises(ValueError):
                suite.measure(self.cfg,self.job,self.out,lambda:None)

    def test_report_requires_guard_receipt_and_unchanged_rows(self):
        folder, label = suite.location('deepseek','dali',True)
        attempt = folder/'attempts'/'abc'
        def fake(ctx):
            for i,row in enumerate(ctx.rows):
                ctx.emit(row, self.result(i))
            return dict(slots=8)
        with patch.object(suite,'module',return_value=SimpleNamespace(run=fake)):
            suite.measure(self.cfg,self.job,attempt,lambda:None)
        atomic_json(folder/'config.json',self.cfg)
        proof = dict(stage=label, binding=self.job['binding'], requests=2, passed=True,
                     peak_sample_bytes=123, attempt='abc',
                     files={str(p.relative_to(folder)):sha_file(p) for p in folder.rglob('*.json')})
        path = folder/'measurement.json'
        atomic_json(path, proof)
        self.assertIsNone(suite.report_one('deepseek','dali',True))
        atomic_json(self.out/'owners'/(label+'.json'),dict(sha256=sha_file(path),attempt='abc'))
        with patch.object(suite.old,'usable',return_value=False), self.assertRaises(ValueError):
            suite.report_one('deepseek','dali',True)
        with patch.object(suite.old,'usable',return_value=True):
            self.assertEqual(suite.report_one('deepseek','dali',True)['decode_ms_per_token'],5.)
            atomic_json(attempt/'0000.json',{})
            with self.assertRaises(ValueError):
                suite.report_one('deepseek','dali',True)

    def test_ten_docker_commands_have_guard_and_read_only_dependencies(self):
        original = gamma_async_guard.build_gpu_command
        for family in suite.INDEX:
            for method in suite.METHODS:
                with self.subTest(family=family, method=method), suite.docker_options(family,method,original):
                    monitor = SimpleNamespace(path='lease',extra_mounts=[])
                    cmd = gamma_async_guard.build_gpu_command(monitor,['python3','-B','-m',suite.ENTRY,'worker'],
                            name='test',attempt_tag='x',token='test',approval='approval')
                    self.assertIn('moe_am.bootstrap',cmd)
                    self.assertIn('64g',cmd)
                    self.assertIn(suite.BASE_IMAGE,cmd)
                    self.assertEqual(cmd.count('--gpus'),1)
                    self.assertEqual(sum(v.startswith('PYTHONPATH=') for v in cmd),1)
                    for src, dst in suite.extra_mounts(family,method):
                        self.assertIn(f'type=bind,src={src},dst={dst},readonly',cmd)
                    self.assertEqual(monitor.extra_mounts, [])
        self.assertIs(original,gamma_async_guard.build_gpu_command)
        self.assertTrue(callable(suite.stage_for(Path('model'))))


class FrozenInputs(unittest.TestCase):
    @unittest.skipUnless(find_spec('transformers') and suite.old.MODELS['qwen'][1].is_dir(),
                         'Requires the fixed CPU image with the model directory')
    def test_both_full_streams_use_exactly_the_original_token_ids(self):
        from transformers import AutoTokenizer
        rows, _, history = suite.inputs()
        self.assertEqual((len(rows),len(history)),(1600,64))
        for family in suite.INDEX:
            path = suite.old.MODELS[family][1]
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            context = SimpleNamespace(family=family, history=history, rows=rows, max_new_tokens=65)
            _, evaluated = suite.module('finemoe').inputs(context,tokenizer,16,1024)
            self.assertEqual([digest(ids) for ids in evaluated],suite.fingerprints(family))

    def test_archive_cannot_populate_five_method_report(self):
        with tempfile.TemporaryDirectory() as root, patch.object(suite,'ROOT',Path(root)):
            for family in suite.INDEX:
                for method in suite.METHODS:
                    self.assertIsNone(suite.report_one(family, method, False))


if __name__ == '__main__':
    unittest.main()
