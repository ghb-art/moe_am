import hashlib
import importlib.util
from pathlib import Path
import struct
import unittest

spec = importlib.util.spec_from_file_location('resume_v2', Path(__file__).with_name('resume.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

E = bytes(4096)
K0 = struct.pack('<64f', *([0.25] * 64))
K1 = struct.pack('<64f', *([0.5] * 64))


def rows():
    result = [dict(id=f'request-{i:04d}', trace_sha256='a'*64, n_decode=1) for i in range(800)]
    result[711]['id'] = module.FAILURE_ID
    result[711]['n_decode'] = 2
    return result


def old(row):
    first = row['id'] == 'request-0000'
    return {'decode_steps':[0], 'input_token_ids':[185],
            'embedding_first_occurrences':[(185, hashlib.sha256(E).digest(), K0)] if first else []}


def replay(row):
    n = row['n_decode']
    return dict(decode_steps=list(range(n)), input_token_ids=[185]*n,
                embeddings=[E]*n, keys_a1=[K0]*n, keys_e1=[K1]*n, flags_1=[85]*n)


class ResumeContracts(unittest.TestCase):
    def test_original_token_key_change_is_preserved_and_diagnosed(self):
        all_rows = rows()
        catalog = module.restore_prefix(all_rows, old, lambda _: E, lambda: None)
        payload, diag = module.late_request(all_rows[711], replay, lambda _: E, catalog, lambda: None)
        self.assertEqual(payload['keys_e1'], (K1, K1))
        self.assertEqual(catalog[185][1], K0)
        self.assertTrue(diag[0]['embedding_bitwise_equal'])
        self.assertFalse(diag[0]['fp32_bitwise_equal'])
        self.assertEqual(diag[0]['different_fp32_words'], 64)

    def test_native_embedding_mismatch_cannot_commit_and_keeps_diagnosis(self):
        all_rows = rows(); catalog = module.restore_prefix(all_rows, old, lambda _: E, lambda: None)
        def altered(row):
            value = replay(row); value['embeddings'][0] = b'\x01' + E[1:]; return value
        with self.assertRaises(module.EmbeddingMismatch) as raised:
            module.late_request(all_rows[711], altered, lambda _: E, catalog, lambda: None)
        self.assertFalse(raised.exception.diagnostics[0]['embedding_bitwise_equal'])

    def test_legacy_receipt_geometry_and_embedding_are_enforced(self):
        all_rows = rows()
        with self.assertRaises(ValueError):
            module.restore_prefix(all_rows, old, lambda _: b'x'*4096, lambda: None)
        with self.assertRaises(ValueError):
            module.restore_prefix(all_rows, lambda row: dict(old(row), input_token_ids=[17]),
                                  lambda _: E, lambda: None)

    def test_resume_only_publishes_missing_and_never_old_complete(self):
        published, limits = [], []
        all_rows = rows()
        def existing(row, bind):
            return {'verified':True, 'id':row['id'], 'source_sha256':row['trace_sha256'],
                    'binding':bind, 'receipt_sha256':'b'*64} if row['id'] == all_rows[712]['id'] else None
        def publish(row, bind, payload, diagnostics):
            published.append((row['id'], payload, diagnostics))
            return {'verified':True, 'id':row['id'], 'source_sha256':row['trace_sha256'],
                    'binding':bind, 'receipt_sha256':'c'*64}
        out = module.run_remaining(all_rows, verify_old_identity=lambda _:True,
            load_legacy_verified=old, checkpoint_embedding=lambda _:E, replay=replay,
            load_committed=existing, publish_exclusive=publish, guard=lambda:None,
            budget=lambda n:limits.append(n), bind={'new':'identity'})
        self.assertEqual(out['new_count'], 89)
        self.assertFalse(out['old_supplement_stage_complete'])
        self.assertEqual(len(published), 88)
        self.assertEqual(len(out['receipt_index']), 89)
        self.assertEqual(out['receipt_index'][1]['receipt_sha256'], 'b'*64)
        self.assertEqual(published[0][0], module.FAILURE_ID)
        self.assertEqual(published[0][1]['keys_e1'][0], K1)
        self.assertTrue(all(x >= 0 for x in limits))

    def test_unverified_or_forged_receipt_does_not_progress(self):
        common = dict(load_legacy_verified=old, checkpoint_embedding=lambda _:E, replay=replay,
                      load_committed=lambda *_:{'verified':False}, publish_exclusive=lambda *_:None,
                      guard=lambda:None, budget=lambda _:None, bind={})
        with self.assertRaises(ValueError):
            module.run_remaining(rows(), verify_old_identity=lambda _:False, **common)
        with self.assertRaises(ValueError):
            module.run_remaining(rows(), verify_old_identity=lambda _:True, **common)


if __name__ == '__main__': unittest.main()
