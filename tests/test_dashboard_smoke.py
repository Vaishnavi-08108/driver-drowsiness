import unittest
from streamlit.testing.v1 import AppTest

class DashboardSmoke(unittest.TestCase):
    def test_initial_render(self):
        app = AppTest.from_file("src/app.py").run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "DriveGuard")
        self.assertTrue(all(not item.value for item in app.checkbox))
        self.assertEqual(app.button[0].label, "Start monitoring")
