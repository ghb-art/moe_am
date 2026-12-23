"""Isolated identity and receipt tests; no model, GPU, or experiment artifacts."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from moe_am.common import atomic_json, sha_file
from moe_am import coarse1000_layer1_worker as legacy
from coarse1000_select_v2 import runner as old
from . import runtime
from . import selection_provider as provider


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.project, self.root, self.execution, old_result = (base / p for p in ('project', 'results', 'execution', 'old'))
        package = self.project / 'coarse1000_sampled_v1'
        package.mkdir(parents=True)
        (package / 'module.py').write_text('value = 1\n')
        old_result.mkdir()
        atomic_json(old_result / 'checkpoint.json', {'selected': 32})
        baseline = base / 'baseline.json'
        atomic_json(baseline, {'baseline': True})
        self.parent = {'identity': 'parent', 'legacy_identity': 'legacy', 'continuation_identity': 'continuation',
                       'build_manifest_sha256': 'build', 'validation_manifest_sha256': 'validation',
                       'model_receipt_sha256': 'model'}
        patchers = [patch.object(provider, 'PROJECT', self.project), patch.object(provider, 'ROOT', self.root),
                    patch.object(provider, 'EXECUTION', self.execution),
                    patch.object(provider, 'RESULT', self.root / 'selection'),
                    patch.object(old, 'RESULT', old_result), patch.object(old, 'read_config', return_value=self.parent),
                    patch.object(legacy, 'OLD', baseline), patch.object(runtime, 'budget')]
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)

    def test_prepare_reuses_and_detects_source_or_parent_tampering(self):
        config = provider.prepare_config()
        self.assertEqual(config, provider.prepare_config())
        self.assertEqual(config['parent_selection_identity'], 'parent')
        file = self.project / 'coarse1000_sampled_v1/module.py'
        file.write_text('value = 2\n')
        with self.assertRaisesRegex(RuntimeError, 'source or snapshot changed'):
            provider.read_config()
        file.write_text('value = 1\n')
        self.parent['identity'] = 'other'
        with self.assertRaisesRegex(RuntimeError, 'selection source identity differs'):
            provider.read_config()

    def test_budget_refusal_occurs_before_snapshot_creation(self):
        with patch.object(runtime, 'budget', side_effect=RuntimeError('budget')):
            with self.assertRaisesRegex(RuntimeError, 'budget'):
                provider.prepare_config()
        self.assertFalse((self.root / 'config.json').exists())
        self.assertFalse((self.execution / 'source').exists())

    def test_interrupted_copy_resumes_same_verified_snapshot(self):
        (self.project / 'coarse1000_sampled_v1/second.py').write_text('second = 2\n')
        original = provider.shutil.copyfileobj
        calls = []
        def interrupted(inp, out):
            calls.append(inp.name)
            if len(calls) == 2:
                raise OSError('interrupted')
            return original(inp, out)
        with patch.object(provider.shutil, 'copyfileobj', side_effect=interrupted):
            with self.assertRaisesRegex(OSError, 'interrupted'):
                provider.prepare_config()
        self.assertFalse((self.root / 'config.json').exists())
        snapshot_roots = list((self.execution / 'source').iterdir())
        self.assertEqual(len(snapshot_roots), 1)
        self.assertTrue((snapshot_roots[0] / 'coarse1000_sampled_v1/module.py').is_file())
        config = provider.prepare_config()
        self.assertEqual(config['identity'], snapshot_roots[0].name)
        self.assertEqual(config, provider.read_config())

    def test_added_source_after_freezing_is_rejected(self):
        provider.prepare_config()
        (self.project / 'coarse1000_sampled_v1/late.py').write_text('late = True\n')
        with self.assertRaisesRegex(RuntimeError, 'inventory changed'):
            provider.read_config()

    def test_snapshot_tampering_and_config_identity_rejected(self):
        config = provider.prepare_config()
        snapshot = self.execution / 'source' / config['identity'] / 'coarse1000_sampled_v1/module.py'
        snapshot.write_text('changed')
        with self.assertRaisesRegex(RuntimeError, 'source or snapshot changed'):
            provider.read_config()
        snapshot.write_text('value = 1\n')
        bad = dict(config, revision='incorrect')
        atomic_json(self.root / 'config.json', bad)
        with self.assertRaisesRegex(RuntimeError, 'configuration identity differs'):
            provider.read_config()

    def test_receipt_checks_results_and_released_owner(self):
        config = provider.prepare_config()
        result = self.root / 'selection'
        result.mkdir(parents=True)
        selection = {'passed': True, 'model_revision': provider.REVISION,
                     'source_manifest_sha256': config['build_manifest_sha256'],
                     'run_identity': config['identity'], 'selected_count': 1,
                     'representatives': [{'row': 0}]}
        atomic_json(result / 'selection.json', selection)
        (result / 'coverage.json.gz').write_bytes(b'coverage')
        receipt = {'schema': 'coarse1000-sampled-selection-v1', 'passed': True,
                   'identity': config['identity'], 'selection_sha256': sha_file(result / 'selection.json'),
                   'coverage_sha256': sha_file(result / 'coverage.json.gz')}
        for phase, gpu in [('gpu_selection', True), ('gpu_coverage', True)]:
            attempt = self.execution / 'guard' / 'attempts' / phase
            attempt.mkdir(parents=True)
            atomic_json(attempt / 'terminal.json', {'ExitCode': 0, 'Running': False, 'Pid': 0, 'OOMKilled': False})
            atomic_json(attempt / 'release.json', {'released': True, 'gpu_release': {'verified': True}})
            atomic_json(attempt / 'complete.json', {'passed': True, 'GPU': gpu})
            proof = {'passed': True, 'attempt': str(attempt)}
            for name in ('terminal.json', 'release.json', 'complete.json'):
                proof[name + '_sha256'] = sha_file(attempt / name)
            receipt[phase] = proof
        atomic_json(result / 'complete.json', receipt)
        self.assertEqual(provider.verify_selection_receipt(config)['selected_count'], 1)
        (result / 'coverage.json.gz').write_bytes(b'tampered')
        with self.assertRaisesRegex(RuntimeError, 'receipt differs'):
            provider.verify_selection_receipt(config)
        (result / 'coverage.json.gz').write_bytes(b'coverage')
        coverage_release = Path(receipt['gpu_coverage']['attempt']) / 'release.json'
        atomic_json(coverage_release, {'released': True, 'gpu_release': {'verified': False}})
        receipt['gpu_coverage']['release.json_sha256'] = sha_file(coverage_release)
        atomic_json(result / 'complete.json', receipt)
        with self.assertRaisesRegex(RuntimeError, 'not normally released'):
            provider.verify_selection_receipt(config)
        atomic_json(Path(receipt['gpu_selection']['attempt']) / 'release.json', {'released': False})
        atomic_json(coverage_release, {'released': True, 'gpu_release': {'verified': True}})
        receipt['gpu_coverage']['release.json_sha256'] = sha_file(coverage_release)
        atomic_json(result / 'complete.json', receipt)
        with self.assertRaisesRegex(RuntimeError, 'owner evidence changed'):
            provider.verify_selection_receipt(config)


if __name__ == '__main__':
    unittest.main()
