import unittest
from src.evaluate import evaluate

class EvaluationTests(unittest.TestCase):
    def test_empty(self):
        result = evaluate([])
        self.assertEqual(result["samples"], 0)
        self.assertIsNone(result["precision"])
    def test_latency(self):
        result = evaluate([{"actual":"1","predicted":"1","latency_ms":"20"},{"actual":"0","predicted":"0","latency_ms":"40"}])
        self.assertEqual(result["median_latency_ms"], 30)
        self.assertEqual(result["f1"], 1)
    def test_invalid_latency(self):
        with self.assertRaises(ValueError):
            evaluate([{"actual":"1","predicted":"1","latency_ms":"nan"}])
    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            evaluate([{"actual":"unknown","predicted":"1"}])
