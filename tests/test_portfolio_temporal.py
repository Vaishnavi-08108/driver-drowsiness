import unittest
from src.temporal import TimeClosure

class TemporalTests(unittest.TestCase):
    def test_weighting(self):
        t = TimeClosure()
        t.update(0, True)
        t.update(.1, False)
        value, observed = t.update(.5, False)
        self.assertAlmostEqual(value, .2)
        self.assertAlmostEqual(observed, .5)
    def test_gap(self):
        t = TimeClosure()
        t.update(0, True)
        self.assertEqual(t.update(2, False), (None, 0))
    def test_missing(self):
        t = TimeClosure()
        t.update(0, True)
        self.assertEqual(t.update(.1, None), (None, 0))
