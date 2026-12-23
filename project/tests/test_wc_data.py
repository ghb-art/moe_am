from copy import deepcopy
from collections import Counter
from pathlib import Path
import unittest

from moe_am import wc_data as d, wc_queue, wc_run


class WildChatTiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets={name:d.load(name) for name in d.SIZES}

    def test_rebuild_matches_exact_frozen_streams(self):
        self.assertEqual(self.sets,d.select())
        d.validate(self.sets)
        for i,group in enumerate(wc_run.TIERS):
            self.assertEqual(dict(Counter(r['category'] for r in self.sets[group])),dict.fromkeys(d.TAGS,(10,50,200)[i]))
        for model in wc_run.FAMILIES:
            hashes=wc_run.tokens(model)
            self.assertEqual(len(set(hashes[r['id']] for r in self.sets['d2'])),400)

    def test_rejects_changed_origin_and_text(self):
        for k,v in (('dataset','other'),('prompt',''),('source',dict(self.sets['d1'][0]['source'],repo='other'))):
            rows=deepcopy(self.sets['d1'])
            rows[0][k]=v
            with self.assertRaises(ValueError):
                d.check('d1',rows)
        with self.assertRaises(ValueError):
            d.load('gsm8k')

    def test_rejects_unpaired_or_leaking_data(self):
        data={k:v.copy() for k,v in self.sets.items()}
        data['d2'][1],data['d2'][0]=data['d2'][0],data['d2'][1]
        with self.assertRaises(ValueError):
            d.validate(data)
        data={k:v.copy() for k,v in self.sets.items()}
        data['history'][0]=next(r for r in data['d3'] if r['category']==data['history'][0]['category'])
        with self.assertRaises(ValueError):
            d.validate(data)

    def test_queue_balanced_and_ordered(self):
        plan=wc_queue.PLAN
        self.assertEqual(len(plan),14)
        self.assertEqual(set(plan),{(f,t) for f in ('deepseek','qwen') for t in (
            'fate','finemoe','mixtral','promoe','dali','maps','calibrate')})
        for f,t in plan:
            if t in wc_queue.REQUIRES:
                self.assertLess(plan.index((f,wc_queue.REQUIRES[t])),plan.index((f,t)))
            folder,_=wc_run.location(f,t,'d2')
            self.assertTrue(folder.is_relative_to(Path('/opt/moe/data/results/wc_only_v2')))
        self.assertEqual(d.ROOT, Path('/opt/moe/data/results/wc_only_v1'))
        for f in wc_run.FAMILIES:
            self.assertIn(wc_run.options(f,'fate')['probe_id'],{r['id'] for r in self.sets['calibration']})
            self.assertEqual(wc_run.mounts(f,'promoe'),[])
