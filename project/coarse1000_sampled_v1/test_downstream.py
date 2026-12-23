from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import downstream as d


class DownstreamIdentityTests(unittest.TestCase):
    def info(self):
        return {'selection_config':{'identity':'a'*64,'continuation_identity':'b'*64,
                    'build_manifest_sha256':'c'*64},'selection_sha256':'d'*64,
                'baseline_sha256':'e'*64,'model_revision':'revision'}

    def test_values_identity_and_source_binding(self):
        info=self.info();row={'id':'request','trace_sha256':'f'*64}
        cfg=d.values_config(info)
        self.assertEqual(len(cfg['identity']),64)
        self.assertEqual(cfg,d.values_config(info))
        binding=d.value_binding(info,row,cfg['identity'])
        self.assertEqual(binding['request_id'],'request')
        self.assertEqual(binding['source_trace_sha256'],'f'*64)
        self.assertEqual(binding['selection_sha256'],'d'*64)
        with self.assertRaises(ValueError):d.value_binding(info,row,'short')

    def test_sidecar_path_stays_in_new_study(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'study';root.mkdir()
            with patch.object(d,'ROOT',root):
                path,receipt=d._paths(root/'supplement','request')
                self.assertTrue(path.is_relative_to(root));self.assertTrue(receipt.is_relative_to(root))
                with self.assertRaises(ValueError):d._paths(Path(folder)/'elsewhere','request')

    def test_short_bank_requires_actual_equal_capacity_report(self):
        # A mocked rendering layer isolates the guard against falsely calling
        # the 1000-row reference a same-capacity result.
        from coarse1000_validation_v2 import report
        with patch.object(report,'render',return_value='reference report'):
            with self.assertRaisesRegex(ValueError,'equal-capacity'):
                d.render_report({'selected_count':500},None,None,None,None,None,None,None,None)
            text=d.render_report({'selected_count':1000},None,None,None,None,None,None,None,None)
            self.assertIn('抽样GPU粗库对照',text)


if __name__ == '__main__': unittest.main()
