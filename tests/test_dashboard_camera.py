import unittest
from unittest.mock import patch, MagicMock
from streamlit.testing.v1 import AppTest

class CameraAcceptance(unittest.TestCase):
    def test_unavailable_camera_released(self):
        camera = MagicMock()
        camera.isOpened.return_value = False
        with patch("cv2.VideoCapture", return_value=camera):
            app = AppTest.from_file("src/app.py").run(timeout=30)
            app.button[0].click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Cannot open webcam" in e.value for e in app.error))
        camera.release.assert_called_once()
