import unittest
from unittest.mock import patch, MagicMock
from src.alerts import AlertSender

class RecipientTests(unittest.TestCase):
    @patch.dict("os.environ", {"DRIVEGUARD_TELEGRAM_TOKEN":"fake", "DRIVEGUARD_TELEGRAM_CHAT_ID":"1,2,1"}, clear=True)
    @patch("src.alerts.urlopen")
    def test_partial(self, request):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"ok":true}'
        request.side_effect = [response, OSError("offline")]
        sender = AlertSender()
        self.addCleanup(sender._executor.shutdown)
        self.assertEqual(sender.send(consent=True), "partial delivery")
        self.assertEqual(request.call_count, 2)
