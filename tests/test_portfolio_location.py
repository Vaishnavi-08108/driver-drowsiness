import json
import unittest
from unittest.mock import patch, MagicMock
from src.alerts import AlertSender
from src.analytics import DrowsinessAnalytics

class LocationTests(unittest.TestCase):
    @patch.dict("os.environ", {"DRIVEGUARD_TELEGRAM_TOKEN":"fake","DRIVEGUARD_TELEGRAM_CHAT_ID":"1"}, clear=True)
    @patch("src.alerts.urlopen")
    def test_location(self, request):
        request.return_value.__enter__.return_value.read.return_value = b'{"ok":true}'
        sender = AlertSender()
        self.addCleanup(sender._executor.shutdown)
        self.assertEqual(sender.send(consent=True, location=(12.0,77.0)), "sent")
        self.assertIn("not live GPS", json.loads(request.call_args.args[0].data)["text"])
    def test_invalid_measurement(self):
        self.assertFalse(DrowsinessAnalytics().update(float("nan"), .2).face_detected)
