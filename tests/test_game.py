import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from hedging.game import Contract, game, risk
from hedging.models import build_generator_model, draw


class AdversarialTests(unittest.TestCase):
    def test_causal_prices(self):
        generator = build_generator_model(5)
        noise = tf.random.normal([3, 5, 4])
        changed = tf.concat([noise[:, :3], noise[:, 3:] + 2], axis=1)
        a, b = [draw(generator, x, 1.).numpy() for x in (noise, changed)]
        np.testing.assert_array_equal(a[:, :4], b[:, :4])
        self.assertTrue(np.all(a > 0))
        self.assertTrue(np.any(a[:, 4:] != b[:, 4:]))

    def test_constant_loss(self):
        for name in ('erm1', 'erm10', 'erm100', 'cvar90', 'cvar95'):
            self.assertAlmostEqual(float(risk(-tf.ones(100), name)), 1., places=5)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for epochs in (1, 2):
                game(Contract(steps=3, lookback=True, objective='erm10'),
                     epochs, 100, 1, folder, resume=True)
            rows = (folder / 'history.csv').read_text().splitlines()
            self.assertEqual(len(rows), 3)
            self.assertTrue(rows[-1].endswith(',10,2'))
