import unittest
from nifty import stalled


class StopTests(unittest.TestCase):
    def test_patience(self):
        self.assertFalse(stalled(10, 2, 9))
        self.assertTrue(stalled(11, 2, 9))
        self.assertFalse(stalled(11, 11, 9))
        self.assertFalse(stalled(2000, 2, None))
