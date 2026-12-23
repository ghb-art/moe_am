import unittest
from importlib.util import find_spec

from moe_am import aligned_promoe_train as t


class PredictorTraining(unittest.TestCase):
    def test_public_mapping_has_complete_causal_coverage(self):
        for family, (n, _, _, _, _) in t.SPECS.items():
            mapping = t.layer_mapping(n, family)
            self.assertEqual(mapping[0],(0,0))
            self.assertEqual(mapping[n],(0,3 if family=='deepseek' else 1))
            self.assertEqual(mapping[1],(mapping[n][1],4))
            self.assertEqual(sorted(j for r in mapping.values() for j in range(*r)),list(range(n)))
            self.assertTrue(all(src==n or src<=j for src,r in mapping.items() for j in range(*r)))

    @unittest.skipUnless(find_spec('torch'), 'Requires the CPU test container')
    def test_cross_token_never_crosses_requests(self):
        import torch
        x = torch.arange(2*3*4).view(2,3,4,1)
        y = x+100
        a,b = t.examples(x,y,4,(0,1))
        self.assertEqual(a.flatten().tolist(),[3,7,15,19])
        self.assertEqual(b.flatten().tolist(),[104,108,116,120])
        a,b = t.examples(x,y,1,(3,4))
        self.assertEqual(a.flatten().tolist(),[0,4,8,12,16,20])
        self.assertEqual(b.flatten().tolist(),[103,107,111,115,119,123])

    @unittest.skipUnless(find_spec('torch'), 'Requires the CPU test container')
    def test_training_exports_a_real_torchscript_head(self):
        import torch
        torch.manual_seed(17)
        sample = (torch.randn(12,2048),torch.randint(8,(12,1,1)))
        head, stats = t.fit_head(sample, sample, 8, 1, 17)
        self.assertIsInstance(head, torch.jit.ScriptModule)
        self.assertTrue(1_900_000 < stats['parameters'] < 2_100_000)
        self.assertEqual(head(sample[0]).shape,(12,8))
        self.assertEqual(stats['total'],12)
