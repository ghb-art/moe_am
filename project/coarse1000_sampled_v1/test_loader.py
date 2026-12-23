import sys
import types
import unittest
from unittest.mock import patch

from . import loader


def module(name, **attributes):
    value = types.ModuleType(name)
    value.__dict__.update(attributes)
    return value


class LoaderTests(unittest.TestCase):
    def fixtures(self, *, fail=False):
        original = lambda **kwargs: 'old-selector'
        core = module('coarse1000_select_v2.core', build_and_select=original)
        def compute(config, **kwargs):
            if fail: raise RuntimeError('source verification failed')
            self.assertEqual(config, {'identity':'parent'})
            return core.build_and_select(keys25='original-keys', rows=['row'], source_items=['item'],
                source_counts={'by_request':['count']}, legacy_catalog={'legacy':'verified'},
                load_legacy=lambda row:row, load_resumed=lambda row:row,
                load_source_coordinates=lambda row:row, verified_evidence={'identity':'proof'},
                guard=kwargs['guard'], budget=kwargs['budget'])
        adapter = module('coarse1000_select_v2.adapter', compute=compute)
        runner = module('coarse1000_select_v2.runner', read_config=lambda:{'identity':'parent'})
        pkg = module('coarse1000_select_v2', adapter=adapter, core=core, runner=runner)
        pkg.__path__ = []
        mixed = module('coarse1000_resume_v2.mixed_join',
            legacy_arrays_from_catalog=lambda x:('dictionary',x),
            prepare_join_mixed=lambda *a, **k:({'a':'unchanged-a','m':'unchanged-m'}, 'flags', {'joined':1}))
        resume = module('coarse1000_resume_v2'); resume.__path__ = []; resume.mixed_join = mixed
        population = module('moe_am.coarse1000_layer1_population', summarize_population=lambda *a: {'complete':1})
        selector = module('moe_am.coarse1000_layer1_select', valid_rows=lambda *a, **k:'mask')
        modules = {'coarse1000_select_v2':pkg, 'coarse1000_select_v2.adapter':adapter,
                   'coarse1000_select_v2.core':core, 'coarse1000_select_v2.runner':runner,
                   'coarse1000_resume_v2':resume, 'coarse1000_resume_v2.mixed_join':mixed,
                   'moe_am.coarse1000_layer1_population':population,
                   'moe_am.coarse1000_layer1_select':selector}
        return modules, core, original

    def test_preserves_original_rows_masks_and_restores_callback(self):
        modules, core, original = self.fixtures()
        with patch.dict(sys.modules, modules):
            result = loader.load_pool(guard=lambda:None, budget=lambda _:None)
        self.assertEqual(result['rows'], ['row'])
        self.assertEqual(result['valid_mask'], 'mask')
        self.assertEqual(result['keys'], {'a':'unchanged-a', 'm':'unchanged-m'})
        self.assertEqual(result['audit']['parent_evidence'], {'identity':'proof'})
        self.assertIs(core.build_and_select, original)

    def test_exception_restores_previous_callback(self):
        modules, core, original = self.fixtures(fail=True)
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, 'source verification'):
                loader.load_pool(guard=lambda:None, budget=lambda _:None)
        self.assertIs(core.build_and_select, original)
        with self.assertRaises(ValueError): loader.load_pool(guard=None, budget=lambda _:None)


if __name__ == '__main__':
    unittest.main()
