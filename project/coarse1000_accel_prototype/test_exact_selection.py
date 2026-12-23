from __future__ import annotations

import copy
import unittest

import numpy as np

from .exact_selection import select_blocked
from .test_exact_blocked import population
from moe_am.coarse1000_layer1_select import select


class ExactSelectionTests(unittest.TestCase):
    def config(self, pop, *, capacity=24):
        return dict(value_valid=np.ones(len(pop[1]), bool), binding='synthetic-exact-selection',
                    layers=tuple(range(1, len(pop[0]['a']) + 1)),
                    capacity=capacity, quota=1, query_block=7, candidate_block=8)

    def test_seeded_selections_and_filtered_rows(self):
        for seed in (2, 17, 31, 96, 172):
            pop = population(layers=4, rows=32, seed=seed)
            config = self.config(pop, capacity=16)
            config['value_valid'][[2, 19]] = False
            expected = select(*pop, **config)
            actual = select_blocked(*pop, **config)
            self.assertEqual(actual['steps'], expected['steps'])
            self.assertEqual(actual['selected_indices'], expected['selected_indices'])
            self.assertEqual(actual['selected_by_category'], expected['selected_by_category'])
            self.assertEqual(actual['invalid_count'], 2)

    def test_old_to_new_and_new_to_old_checkpoint(self):
        pop = population(layers=26, rows=32, seed=73)
        config = self.config(pop)
        saved_old, saved_new = [], []
        expected = select(*pop, **config,
                          checkpoint=lambda state:saved_old.append(copy.deepcopy(state)))
        actual = select_blocked(*pop, **config,
                               checkpoint=lambda state:saved_new.append(copy.deepcopy(state)))
        self.assertEqual(actual['steps'], expected['steps'])
        before_new = next(x for x in saved_old if len(x.get('chosen', ())) == 16)
        before_old = next(x for x in saved_new if len(x.get('chosen', ())) == 16)
        resumed_new = select_blocked(*pop, **config, resume_state=before_new)
        resumed_old = select(*pop, **config, resume_state=before_old)
        self.assertEqual(resumed_new['steps'], expected['steps'])
        self.assertEqual(resumed_old['steps'], expected['steps'])

    def test_binding_and_heap_corruption_are_rejected(self):
        pop = population(layers=2, rows=32)
        config = self.config(pop, capacity=16)
        saved = []
        select(*pop, **config, checkpoint=lambda state:saved.append(copy.deepcopy(state)))
        checkpoint = next(x for x in saved if len(x.get('chosen', ())) == 16)
        changed = copy.deepcopy(checkpoint); changed['binding'] = 'wrong'
        with self.assertRaises(ValueError): select_blocked(*pop, **config, resume_state=changed)
        changed = copy.deepcopy(checkpoint)
        category = next(name for name, heap in changed['heaps'].items() if heap)
        changed['heaps'][category].pop()
        with self.assertRaises(ValueError): select_blocked(*pop, **config, resume_state=changed)


if __name__ == '__main__':
    unittest.main()
