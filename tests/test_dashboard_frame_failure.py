import unittest
from unittest.mock import patch, MagicMock
from streamlit.testing.v1 import AppTest

class FrameFailure(unittest.TestCase):
    def test_failed_read(self):
        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.return_value = (False, None)
        with patch("cv2.VideoCapture", return_value=camera), patch("src.detector.FaceFeatureExtractor"):
            app = AppTest.from_file("src/app.py").run(timeout=30)
            app.button[0].click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Camera frame unavailable" in e.value for e in app.error))
        camera.release.assert_called_once()
