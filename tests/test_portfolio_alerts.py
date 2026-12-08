import unittest
from unittest.mock import patch
from src.alerts import AlertSender

class AlertTests(unittest.TestCase):
    def test_disabled_does_not_queue(self):
        sender = AlertSender()
        self.addCleanup(sender._executor.shutdown)
        self.assertEqual(sender.submit(), "disabled")
        self.assertIsNone(sender.poll())

    @patch.dict("os.environ", {}, clear=True)
    def test_missing_configuration_is_throttled(self):
        sender = AlertSender(clock=lambda: 100)
        self.addCleanup(sender._executor.shutdown)
        self.assertEqual(sender.submit(consent=True), "queued")
        sender._pending.result(timeout=2)
        self.assertEqual(sender.submit(consent=True), "pending")
        self.assertEqual(sender.poll(), "not configured")
        self.assertEqual(sender.submit(consent=True), "cooldown")
