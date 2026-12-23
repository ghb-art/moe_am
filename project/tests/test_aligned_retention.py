"""All archive and recovery checks use synthetic proof trees in temporary directories."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from moe_am import aligned_retention as store
from moe_am import aligned_five as suite
from moe_am.common import atomic_json, digest, read_json, sha_file


class Retention(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def prepare(self, smoke=True):
        role, n = ('smoke', 2) if smoke else ('formal', 1600)
        self.folder = self.root/role/'deepseek'/'mixtral'
        self.guard = self.root/'guard'/role
        self.attempt = self.folder/'attempts'/'abc'
        self.archive = self.folder/store.ARCHIVE
        stage = f'af-{role}-deepseek-mixtral'
        self.owner = self.root/'owners'/(stage+'.json')
        stream = [digest([i]) for i in range(n)]
        self.config = dict(smoke=smoke, family='deepseek', method='mixtral', requests=n,
                           public_commit=suite.METHODS['mixtral'], rows_sha256=suite.STREAM,
                           token_stream_sha256=digest(stream), budget_bytes=13_000_000_000)
        self.summary = dict(binding=digest(self.config), requests=n, decode_requests=n//2,
                            request_ms=13., prefill_ms=11., decode_ms_per_token=4.,
                            decode_tokens_per_second=250., peak_sample_bytes=456)
        atomic_json(self.folder/'config.json', self.config)
        atomic_json(self.attempt/'memory.json', dict(peak=456))
        atomic_json(self.attempt/'settings.json', dict(slots=32))
        for i in range(n):
            single = i % 2 == 0
            row = dict(id=f'test-{i}', index=i, attempt='abc', binding=digest(self.config),
                       model_input_sha256=stream[i], source_input_sha256=digest([i, 9]),
                       generated_ids=[6] if single else [6, 7], stop_reason='eos',
                       prefill_ms=11., request_ms=11. if single else 15.,
                       decode_steps=0 if single else 1, decode_ms=None if single else 4.,
                       mixtral_counters=dict(swaps=i+1, generated_ids=[6], trace='must not retain'),
                       category='test', prompt='must not retain')
            atomic_json(self.attempt/f'{i:04d}.json', row)
        self.files = {str(p.relative_to(self.folder)):sha_file(p) for p in self.folder.rglob('*.json')}
        self.proof = dict(passed=True, stage=stage, attempt='abc', files=self.files,
                          binding=digest(self.config), peak_sample_bytes=456, requests=n)
        atomic_json(self.folder/'measurement.json', self.proof)
        atomic_json(self.guard/'complete.json', dict(passed=True))
        atomic_json(self.guard/'terminal.json', dict(ExitCode=0, Running=False, Pid=0, OOMKilled=False))
        atomic_json(self.guard/'release.json', dict(released=True, gpu_release=dict(verified=True)))
        atomic_json(self.owner, dict(attempt=str(self.guard), gpu=True, proof=str(self.folder/'measurement.json'),
                    sha256=sha_file(self.folder/'measurement.json'), terminal_sha256=sha_file(self.guard/'terminal.json'),
                    release_sha256=sha_file(self.guard/'release.json')))

    def save(self):
        return store.compact(self.folder, self.proof, self.summary)

    def load(self):
        return store.load_compact(self.folder, self.proof)

    def test_smoke_and_formal_archive_only_accepted_metrics(self):
        for smoke in (True, False):
            self.prepare(smoke)
            self.assertIsNone(self.load())
            extra = [self.attempt/'other.json', self.attempt/'9999.json',
                     self.folder/'attempts'/'failed'/'0000.json']
            for path in extra:
                atomic_json(path, {'stay': True})
            keep = [self.owner, self.folder/'config.json', self.folder/'measurement.json',
                    self.attempt/'memory.json', self.attempt/'settings.json', *extra]
            before = {p:sha_file(p) for p in keep}
            self.assertEqual(self.save(), self.summary)
            self.assertEqual(self.load(), self.summary)
            self.assertEqual(self.save(), self.summary)
            self.assertEqual(before, {p:sha_file(p) for p in keep})
            self.assertEqual(list(self.attempt.glob('[0-9]*.json')), [self.attempt/'9999.json'])
            data = gzip.decompress(self.archive.read_bytes())
            self.assertNotIn(b'generated_ids', data)
            self.assertNotIn(b'must not retain', data)
            rows = json.loads(data)['data']['metrics']
            self.assertEqual(len(rows), self.proof['requests'])
            self.assertEqual(rows[0]['model_input_sha256'], digest([0]))
            self.assertEqual(rows[1]['generated_sha256'], digest([6, 7]))
            self.assertEqual(rows[1]['mixtral_counters'], dict(swaps=2))

    def test_controller_report_and_finalize(self):
        self.prepare()
        rows = [dict(id=f'test-{i}', category='test', input_ids_sha256=digest([i, 9])) for i in range(2)]
        with (patch.object(suite, 'ROOT', self.root),
              patch.object(suite, 'inputs', return_value=(rows, {}, [])),
              patch.object(suite, 'fingerprints', return_value=[digest([i]) for i in range(2)])):
            args = ('deepseek', 'mixtral', True)
            self.assertEqual(suite.report_one(*args), self.summary)
            self.assertEqual(suite.finalize(*args), self.summary)
            self.assertEqual(suite.report_one(*args), self.summary)
            self.assertEqual(suite.finalize(*args), self.summary)

    def test_rejects_missing_or_modified_receipts_before_deleting(self):
        self.prepare()
        for path in (self.owner, self.folder/'measurement.json', self.guard/'complete.json',
                     self.guard/'terminal.json', self.guard/'release.json', self.attempt/'0001.json',
                     self.attempt/'memory.json', self.attempt/'settings.json', self.folder/'config.json'):
            with self.subTest(path=path):
                prior = path.read_bytes()
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    self.save()
                path.write_bytes(prior + b' ')
                if path == self.owner:
                    atomic_json(path, read_json(path) | dict(gpu=False))
                if path == self.guard/'complete.json':
                    atomic_json(path, dict(passed=False))
                with self.assertRaises(ValueError):
                    self.save()
                self.assertTrue((self.attempt/'0000.json').is_file())
                self.assertFalse(self.archive.exists())
                path.write_bytes(prior)
        for fields in (dict(passed=False), dict(attempt='../abc'), dict(stage='other'),
                       dict(binding='other'), dict(requests=0)):
            with self.assertRaises(ValueError):
                store.compact(self.folder, self.proof | fields, self.summary)
        with self.assertRaises(ValueError):
            store.compact(self.folder, self.proof, self.summary | dict(request_ms=9))
        self.assertFalse(self.archive.exists())
        self.assertTrue((self.attempt/'0000.json').exists())

    def test_rejects_changed_archive_or_retained_provenance(self):
        self.prepare()
        self.save()
        for path in (self.owner, self.folder/'measurement.json', self.guard/'complete.json',
                     self.guard/'terminal.json', self.guard/'release.json', self.folder/'config.json',
                     self.attempt/'settings.json', self.attempt/'memory.json'):
            prior = path.read_bytes()
            path.write_bytes(prior+b' ')
            with self.assertRaises(ValueError):
                self.load()
            path.write_bytes(prior)
        original = self.archive.read_bytes()
        self.archive.write_bytes(original[:-1])
        with self.assertRaises((EOFError, OSError)):
            self.load()
        entry = json.loads(gzip.decompress(original))
        entry['data']['summary']['request_ms'] += 1
        self.archive.write_bytes(gzip.compress(json.dumps(entry).encode()))
        with self.assertRaises(ValueError):
            self.load()
        entry['sha256'] = digest(entry['data'])
        self.archive.write_bytes(gzip.compress(json.dumps(entry).encode()))
        with self.assertRaises(ValueError):
            self.load()

    def test_durability_before_deletion_and_recovery(self):
        self.prepare()
        first, second = self.attempt/'0000.json', self.attempt/'0001.json'
        with patch.object(os, 'replace', side_effect=OSError('interrupted publish')), self.assertRaises(OSError):
            self.save()
        self.assertTrue(first.exists() and second.exists())
        self.assertIsNone(self.load())
        unlink = os.unlink
        def interrupted(name, **kwargs):
            if name == '0001.json':
                raise OSError('interrupted cleanup')
            return unlink(name, **kwargs)
        with patch.object(os, 'unlink', side_effect=interrupted), self.assertRaises(OSError):
            self.save()
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())
        self.assertEqual(self.load(), self.summary)
        original = second.read_bytes()
        second.write_text('{}')
        with self.assertRaises(ValueError):
            self.save()
        self.assertTrue(second.exists())
        second.write_bytes(original)
        archive = sha_file(self.archive)
        self.assertEqual(self.save(), self.summary)
        self.assertEqual(sha_file(self.archive), archive)
        self.assertFalse(second.exists())

    def test_symlink_and_hardlink_escape_refused(self):
        self.prepare()
        external = self.root/'external'
        self.attempt.rename(external)
        self.attempt.symlink_to(external, target_is_directory=True)
        with self.assertRaises(OSError):
            self.save()
        self.assertTrue((external/'0000.json').exists())
        self.attempt.unlink()
        external.rename(self.attempt)
        victim = self.attempt/'0001.json'
        external.write_bytes(victim.read_bytes())
        victim.unlink()
        victim.symlink_to(external)
        with self.assertRaises(OSError):
            self.save()
        victim.unlink()
        victim.hardlink_to(external)
        with self.assertRaises(ValueError):
            self.save()
        self.assertTrue(external.exists() and (self.attempt/'0000.json').exists())
        self.archive.symlink_to(external)
        with self.assertRaises(OSError):
            self.load()

    def test_replaced_directory_cannot_receive_cleanup(self):
        self.prepare()
        external = self.root/'external'
        publish = store._publish
        def moved(fd, data):
            publish(fd, data)
            self.attempt.rename(external)
            self.attempt.mkdir()
        with patch.object(store, '_publish', side_effect=moved), self.assertRaises(ValueError):
            self.save()
        self.assertTrue((external/'0000.json').exists())

    def test_shared_readers_exclude_cleanup_and_writers_serialize(self):
        self.prepare()
        entered = threading.Event()
        def save():
            entered.set()
            return self.save()
        with ThreadPoolExecutor(max_workers=3) as pool:
            with store.read_lock(self.folder):
                self.assertIsNone(self.load())
                writers = [pool.submit(save) for _ in range(2)]
                self.assertTrue(entered.wait(timeout=5))
                self.assertTrue((self.attempt/'0000.json').exists())
                self.assertTrue(all(not w.done() for w in writers))
            self.assertEqual([w.result(timeout=5) for w in writers], [self.summary]*2)
        self.assertEqual(self.load(), self.summary)
