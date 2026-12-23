"""Deterministic scheduler checks without using a GPU."""
from threading import Condition
from types import SimpleNamespace
from unittest import TestCase, TestLoader, TextTestRunner
from .retrace_decode_dispatch import make_scheduler


class Base:
    def drain(self):
        pass
    def check_error(self):
        pass
    def observe_residency(self, it, layer, ids):
        self.seen = it, layer, ids
    def submit_candidate(self, iteration, key):
        epoch, payload, mask = self.forecast_scores[key[0]]
        assert epoch == iteration
        return submit(self.native, self.cache, key, payload, mask, None, iteration) != 0


def submit(native, cache, key, payload, mask, rule, it):
    native.log.append(key)
    return 2


class Checks(TestCase):
    def setUp(self):
        self.ids = tuple(range(6))
        self.packet = (tuple((i,(6-i)/22) for i in self.ids),bytes(64*4),63)
        s = self.s = make_scheduler(Base, self)()
        s._queue, s._pending, s._cv = [], {}, Condition()
        s._closed = s._busy = s._external_scheduler = False
        s._iteration, s._layer, s.first_decode = 7, 0, 6
        s.native = SimpleNamespace(log=[])
        s.model = SimpleNamespace(policy={'boundary_layers':[3]})
        s.events, s.forecast_scores = {}, {}
        s.cache = SimpleNamespace(_native=None, _indices={(l,e):(l,e) for l in (1,2) for e in self.ids},
            contains=lambda k:k==(2,0), expire_prefetches=lambda *args:None)
        s.select('direct')

    def prefetch_probability(self, cache, key, payload, mask, rule, it, wake):
        self.assertTrue(wake)
        self.assertEqual((payload,mask),self.packet[1:])
        self.assertFalse(self.s._cv._is_owned())
        self.s._layer = 1
        return 5

    def test_order(self):
        s = self.s
        for layer in (1,2):
            self.assertTrue(s.offer(7,layer,self.ids,self.packet))
        self.assertEqual(s.seen, (7,2,self.ids))
        self.assertEqual(s.events[1,3]['ranked_prediction_ids'], self.ids)
        self.assertTrue(s._dispatch())
        expected = [(l,i) for l in (1,2) for i in self.ids if (l,i)!=(2,0)]
        self.assertEqual(s.native.log,sorted(expected,key=lambda k:(-dict(self.packet[0])[k[1]]/k[0],k)))
        self.assertFalse(s._pending)

    def test_wake_and_expire(self):
        s = self.s
        s.select('both')
        s.offer(7,1,self.ids,self.packet)
        self.assertTrue(s._dispatch())
        self.assertEqual((s.native.event_wakes,len(s._pending)),(1,6))
        self.assertFalse(s._dispatch())
        self.assertFalse(s._pending)
        self.assertFalse(s.native.log)

    def test_stale_and_invalid(self):
        s = self.s
        self.assertFalse(s.offer(6,1,self.ids,self.packet))
        self.assertFalse(s.offer(7,0,self.ids,self.packet))
        with self.assertRaises(ValueError):
            s.offer(7,1,self.ids,(((0,float('nan')),)+self.packet[0][1:],b'',0))
        self.assertFalse(s._pending)
        s.offer(7,1,self.ids,self.packet)
        with self.assertRaises(RuntimeError):
            s.select('wake')


def run_tests():
    if not TextTestRunner().run(TestLoader().loadTestsFromTestCase(Checks)).wasSuccessful():
        raise RuntimeError('Dispatch contract failed')
