import unittest
from src.calibration import calibrated_threshold
from src.evaluate import evaluate
from src.alerts import AlertSender

class HelperTests(unittest.TestCase):
    def test_calibration(self):
        self.assertAlmostEqual(calibrated_threshold([.32]*30), .24)
    def test_insufficient_samples(self):
        with self.assertRaises(ValueError):
            calibrated_threshold([.3])
    def test_evaluation(self):
        result = evaluate([{"actual":"1","predicted":"1"},{"actual":"0","predicted":"1"}])
        self.assertEqual(result["precision"], .5)
        self.assertEqual(result["recall"], 1)
    def test_alert_requires_consent(self):
        self.assertEqual(AlertSender().send(), "disabled")
