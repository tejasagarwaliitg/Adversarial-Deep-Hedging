import unittest

import numpy as np
import tensorflow as tf

from hedging.engine import STRIKE, ledger, positions, cvar_loss
from hedging.market import black_scholes
from hedging.models import build_deep_hedger_model


class HedgingTests(unittest.TestCase):
    def test_cashflows(self):
        # Half a unit held for both intervals. Only open and close incur fees.
        p, fees, n, account = ledger(tf.constant([[100., 104., 110.]]),
                                      tf.constant([[.5, .5]]), 3., 6., .01)
        np.testing.assert_allclose(account, [[2.5, 4.5, 6.95]])
        self.assertAlmostEqual(float(p[0]), .95, places=5)
        self.assertAlmostEqual(float(fees[0]), 1.05, places=5)
        self.assertEqual(int(n[0]), 2)

    def test_tail(self):
        self.assertEqual(float(cvar_loss(tf.range(-8., 12.))), 8.)

    def test_no_future_information(self):
        paths = tf.constant([[25700., 25720., 25900.], [25700., 25720., 25400.]])
        for model in [None, build_deep_hedger_model()]:
            held = positions(paths, model, .02)
            np.testing.assert_allclose(held[0], held[1], atol=1e-6)

    def test_grid_and_band(self):
        for steps in (50, 250):
            paths = tf.fill([2, steps+1], STRIKE)
            held = positions(paths, None, .02)
            self.assertEqual(held.shape, (2, steps))
            np.testing.assert_array_equal(ledger(paths, held)[2], [2, 2])

    def test_delta(self):
        delta = black_scholes(STRIKE, STRIKE, 1/252, 0, .6, 'call')[1]
        self.assertAlmostEqual(float(positions(tf.constant([[STRIKE, STRIKE]]))[0, 0]), delta, delta=1e-6)
