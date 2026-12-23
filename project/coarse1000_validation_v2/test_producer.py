import unittest
from unittest.mock import patch
from coarse1000_validation_v2.producer import ordered_rows
from moe_am import coarse1000_layer1_eval_worker as old

class ProducerTests(unittest.TestCase):
    def test_smoke_order_is_explicit_and_full_unchanged(self):
        rows=[{'id':'a'},{'id':'b'},{'id':'c'}];data={'traces':rows}
        with patch.object(old,'order_validation',return_value=rows):
            self.assertEqual(ordered_rows(data,mode='full'),rows)
            self.assertEqual([r['id'] for r in ordered_rows(data,mode='smoke',smoke_ids=['b','a'])],['b','a'])
            with self.assertRaises(ValueError):ordered_rows(data,mode='smoke',smoke_ids=['a','a'])
            with self.assertRaises(ValueError):ordered_rows(data,mode='smoke',smoke_ids=['a','z'])
if __name__=='__main__':unittest.main()
