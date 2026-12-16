import unittest
import tensorflow as tf
from hedging.india import minimum_margin, fees, features


class IndiaTests(unittest.TestCase):
    def test_margin(self):
        self.assertIsNone(minimum_margin(25000, 25000, 50)['minimum'])
        self.assertEqual(minimum_margin(25000, 25000, 50, 1000)['minimum'], 4876000)

    def test_fees(self):
        parts = fees(tf.constant(100.), tf.constant(-100.), True, True)
        self.assertEqual(float(parts['brokerage']), 80)
        self.assertEqual(float(parts['stamp']), 0)
        self.assertAlmostEqual(float(parts['stt']), 650, places=3)
        self.assertEqual(float(fees(tf.constant(25700.), tf.constant(0.))), 0.)

    def test_remaining_value(self):
        _, mark = features(tf.constant(25700.), tf.constant(3/252))
        self.assertGreater(float(mark), 0)

    def test_band(self):
        from hedging.india import band_target
        previous = tf.constant([.50, .50, .50, .50])
        target = tf.constant([.52, .49, .521, .47])
        tf.debugging.assert_near(band_target(target, previous, .02), [.50, .50, .521, .47])
