"""FineMoE history is separately owned and never treated as a timed evaluation."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from moe_am import aligned_five as suite
from moe_am.common import atomic_json, digest, sha_file


class Preparation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        switch = patch.object(suite, 'ROOT', self.root)
        switch.start()
        self.addCleanup(switch.stop)
        self.folder, self.stage = suite.location('deepseek', 'finemoe', False, True)
        self.out = self.folder/'attempts'/'abc'
        self.cfg = dict(prepare=True, family='deepseek', method='finemoe', model_directory='model',
                        public_commit=suite.METHODS['finemoe'], budget_bytes=suite.old.MODELS['deepseek'][2],
                        options={'history_max_tokens': 16}, max_new_tokens=65, rows_sha256=suite.STREAM)

    def test_independent_history_no_emit(self):
        rows, history = list(range(1600)), list(range(64))
        def build(context):
            self.assertIs(context.rows, rows)
            self.assertIs(context.history, history)
            self.assertFalse(hasattr(context, 'emit'))
            self.assertEqual(context.options['map_dir'], str(self.out/'maps'))
            return {'map_size': 1000}
        with patch.object(suite, 'module', return_value=SimpleNamespace(prepare=build)), \
                patch.object(suite, 'inputs', return_value=(rows, {}, history)):
            self.assertIs(suite.prepare_bank(self.cfg, self.out, lambda: None), history)
        self.assertNotIn('map_dir', self.cfg['options'])
        self.assertEqual([p.name for p in self.out.iterdir()], ['settings.json'])

    def test_invalid_combinations(self):
        for method, smoke in (('fate', False), ('finemoe', True)):
            with self.assertRaises(ValueError):
                suite.configuration('deepseek', method, smoke, prepare=True)

    def test_owner_required_and_tamper_detected(self):
        data = self.out/'maps'/'maps.npz'
        data.parent.mkdir(parents=True)
        data.write_bytes(b'npz')
        manifest = {'map_size': 1000}
        for rel in ('maps/manifest.json', 'settings.json', 'memory.json'):
            atomic_json(self.out/rel, manifest)
        atomic_json(self.folder/'config.json', self.cfg)
        files = {str(p.relative_to(self.folder)): sha_file(p) for p in self.folder.rglob('*') if p.is_file()}
        path = self.folder/'measurement.json'
        atomic_json(path, dict(passed=True, requests=64, peak_sample_bytes=100,
                               binding=digest(self.cfg), attempt='abc', stage=self.stage, files=files))
        with self.assertRaises(ValueError):
            suite.verified_bank('deepseek')
        attempt = self.root/'guard'
        for name in ('terminal.json', 'release.json', 'complete.json'):
            atomic_json(attempt/name, dict(passed=True))
        owner = dict(sha256=sha_file(path), gpu=True, attempt=str(attempt), proof=str(path),
                     terminal_sha256=sha_file(attempt/'terminal.json'),
                     release_sha256=sha_file(attempt/'release.json'))
        atomic_json(self.root/'owners'/(self.stage+'.json'), owner)
        adapter = SimpleNamespace(verify_maps=lambda *a: manifest)
        with patch.object(suite, 'module', return_value=adapter), patch.object(suite.old, 'usable', return_value=True):
            self.assertEqual(suite.verified_bank('deepseek')['map_manifest_sha256'], digest(manifest))
            data.write_bytes(b'broken')
            with self.assertRaises(ValueError):
                suite.verified_bank('deepseek')


class AcceptedMaps(unittest.TestCase):
    def check_bank(self, family):
        from importlib.util import find_spec
        from moe_am import aligned_finemoe as fine
        _, label = suite.location(family, 'finemoe', False, True)
        if not (suite.ROOT/'owners'/(label+'.json')).is_file() or not find_spec('torch'):
            self.skipTest('Run the CPU validation image after GPU collection')
        bank = suite.verified_bank(family)
        folder = Path(bank['map_dir'])
        info = fine.verify_maps(family, folder)
        self.assertEqual((info['history_requests'], info['map_observations'], info['map_size']), (64,1984,1000))
        fine.bind_author()
        from moe_am import aligned_finemoe_runtime as runtime
        fresh = runtime.ExpertMapStore(1000, info['layers'], info['experts'], 2048, 6)
        engine = SimpleNamespace(expert_map_store=fresh, predictor=SimpleNamespace(dropped_updates=0),
                                 gpu_predictor=None, options=runtime.FineMoEConfig(eval_mode='online', collect_maps=True))
        frozen = runtime.load_maps(SimpleNamespace(engine=engine), folder, info)
        self.assertEqual(frozen['map_sha256'], info['map_sha256'])
        self.assertEqual(engine.options.eval_mode, 'offline')
        self.assertFalse(engine.options.collect_maps)
        self.assertFalse(runtime.torch.cuda.is_initialized())

    def test_deepseek_offline_import(self):
        self.check_bank('deepseek')

    def test_qwen_offline_import(self):
        self.check_bank('qwen')
