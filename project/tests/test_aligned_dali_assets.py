"""Exercise DALI cold recovery using temporary fixtures with no CUDA or model data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from moe_am import aligned_dali_assets as assets
from moe_am.common import read_json, sha_file


class DaliAssets(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.src, self.dst, self.backup = root/'source', root/'scratch', root/'backup'
        self.backup.mkdir()
        dali = self.src/assets.DALI
        for name in (*assets.TOOLS, 'source/ktransformers/main.py', 'source/third_party/library.txt',
                     'source/greedy_cuda/x.cpp', 'python/module.py', 'source/ktransformers/omit.log',
                     'python/omit.gguf', 'model/base-q4_0.gguf', 'kernel/op.so', 'convert-checkpoint.sh'):
            file = dali/name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(name.encode())
        for name in ('bin/nvcc', 'nvvm/bin/cicc', 'include/crt/x', 'include/cccl/y'):
            file = self.src/assets.COMPILER/'nvidia/cu13'/name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(name.encode())
            file.chmod(0o755)
        (dali/'lib').mkdir()
        for name, target in assets.LINKS.items():
            (dali/'lib'/name).symlink_to(target)
        self.config = dict(vendor_files={'kernel/op.so':sha_file(dali/'kernel/op.so')},
                           gguf_bytes=100, gguf_sha256='0'*64)

    def test_restore_refuses_to_replace_and_excludes_data(self):
        assets.pack(self.src, self.backup, self.config)
        expected = assets.validate(self.backup, self.config)
        report = assets.restore(self.backup, self.dst, self.config)
        self.assertEqual(report['archive_sha256'], expected['archive_sha256'])
        self.assertFalse(report['gguf_restored'])
        dali = self.dst/assets.DALI
        self.assertFalse(list((dali/'model').iterdir()))
        self.assertFalse(list(dali.rglob('*.gguf')))
        self.assertFalse(list(dali.rglob('*.log')))
        self.assertFalse((dali/'convert-checkpoint.sh').exists())
        self.assertTrue((self.dst/assets.COMPILER/'nvidia/cu13/bin/nvcc').stat().st_mode & 0o100)
        self.assertTrue((dali/'lib/libcuda.so').is_symlink())
        sentinel = dali/'prepare-source.py'
        sentinel.write_text('untouched')
        with self.assertRaises(FileExistsError):
            assets.restore(self.backup, self.dst, self.config)
        self.assertEqual(sentinel.read_text(), 'untouched')

    def test_checksum_fails_before_writing(self):
        assets.pack(self.src, self.backup, self.config)
        with (self.backup/assets.ARCHIVE).open('ab') as f:
            f.write(b'x')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            assets.restore(self.backup, self.dst, self.config)
        self.assertFalse(self.dst.exists())

    def test_published_manifest_is_pinned(self):
        assets.pack(self.src, self.backup, self.config)
        with patch.object(assets, 'DESTINATION', self.backup):
            with self.assertRaisesRegex(ValueError, 'manifest'):
                assets.validate(self.backup, self.config)

    def test_member_digest_is_checked(self):
        assets.pack(self.src, self.backup, self.config)
        path = self.backup/assets.RECEIPT
        meta = read_json(path)
        meta['files'][str(assets.DALI/'prepare-source.py')][2] = '1'*64
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            assets.restore(self.backup, self.dst, self.config)
        self.assertFalse(self.dst.exists())

    def test_both_targets_must_be_absent(self):
        target = self.dst/assets.COMPILER
        target.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            assets.restore(self.backup, self.dst, self.config)
        self.assertFalse((self.dst/assets.DALI).exists())

    def test_reject_unsafe_member_names_and_source_links(self):
        for path in ('../escape', '/absolute', 'foreign/file', f'{assets.DALI}/../escape',
                     f'{assets.DALI}/model/malicious', f'{assets.DALI}/lib/file', f'{assets.DALI}//x'):
            with self.assertRaises(ValueError):
                assets.checked_path(path)
        (self.src/assets.DALI/'python/bad_link').symlink_to('module.py')
        with self.assertRaisesRegex(ValueError, 'symlink'):
            assets.pack(self.src, self.backup, self.config)

    def test_budget_failures(self):
        with patch.object(assets, 'budget', side_effect=RuntimeError('disk reserve')) as reserve:
            with self.assertRaisesRegex(ValueError, '230 MiB'):
                assets.allowance(assets.LIMIT+1)
            reserve.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'disk reserve'):
                assets.allowance(10)
            reserve.assert_called_once_with(10, root=assets.RESULTS, execution=assets.EXECUTION)
