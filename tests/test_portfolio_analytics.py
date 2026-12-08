import unittest
from src.analytics import DrowsinessAnalytics
from src import config

class PortfolioAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.a = DrowsinessAnalytics(consec_frames=3, window_size=10)
    def test_open_eyes(self):
        self.assertEqual(self.a.update(.3, .2).state, config.STATE_ALERT)
    def test_closed_streak(self):
        for _ in range(3):
            result = self.a.update(.1, .2)
        self.assertEqual(result.state, config.STATE_CRITICAL_DROWSY)
    def test_missing_face(self):
        self.a.update(.1, .2)
        result = self.a.update(None, None)
        self.assertFalse(result.face_detected)
        self.assertEqual(result.closed_streak, 0)
        self.assertEqual(result.perclos, 1.0)
    def test_yawn_count_once(self):
        for _ in range(8):
            result = self.a.update(.3, .8)
        self.assertEqual(result.yawn_count, 1)
        self.assertEqual(result.state, config.STATE_MILD_FATIGUE)
    def test_reset(self):
        self.a.update(.1, .2)
        self.a.reset()
        self.assertEqual(self.a.compute_perclos(), 0.0)

if __name__ == "__main__":
    unittest.main()
