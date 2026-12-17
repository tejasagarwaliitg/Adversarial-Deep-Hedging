# Pair paths and checkpoint weights across bands to isolate execution effects.
"""Paired execution experiment on frozen NIFTY checkpoints."""
from pathlib import Path
import numpy as np
import tensorflow as tf

from hedging.india import K, STEPS, VOL, UNITS, MAX_LOTS, simulate, fees
from hedging.market import generate_gbm_path
from hedging.models import build_deep_hedger_model, build_generator_model, draw
from replay import replay, save


def main():
    folder = Path('results/nifty-full')
    if len(list(Path('data').glob('2026020[45]_option*.csv'))) == 2:
        replay(folder, .02)
    n = 10000
    days = tf.cast(3 + tf.range(n) % 2, tf.float32)
    prices = tf.constant(generate_gbm_path(K, 0, VOL, 1/(375*252), STEPS,
                                           np.random.default_rng(926), n))
    generator = build_generator_model(STEPS, bound=.05 / np.sqrt(375.))
    generator.load_weights(str(folder / 'generator.weights.h5'))
    stress = draw(generator, tf.random.stateless_normal([n, STEPS, 4], [926, 0]), K)
    rows = []
    for source in ('selected', 'latest'):
        model = build_deep_hedger_model(with_time=True)
        if source == 'selected':
            model.load_weights(str(folder / 'hedger.weights.h5'))
        else:
            path = tf.train.latest_checkpoint(str(folder / 'restart'))
            if path:
                tf.train.Checkpoint(model=model).restore(path).expect_partial().assert_existing_objects_matched()
            else:
                model.load_weights(str(folder / 'epoch100-hedger.weights.h5'))
        for name, p in [('GBM', prices), ('selected_generator', stress)]:
            for band in (0., .02):
                mark, q, gains, cost = simulate(p, days, model, band)
                charges = tf.reduce_sum(cost, 1) + fees(mark[:, 0], tf.constant(-100.), True) + fees(mark[:, -1], tf.constant(100.), True)
                loss = mark[:, -1]-mark[:, 0]+(charges-tf.reduce_sum(gains, 1))/UNITS
                row = dict(policy=source, market=name, band=band,
                           cvar=float(tf.reduce_mean(tf.math.top_k(loss, n//20).values)),
                           fees=float(tf.reduce_mean(charges)/UNITS),
                           orders=float(tf.reduce_mean(tf.reduce_sum(tf.math.ceil(tf.abs(q)/MAX_LOTS), 1))),
                           lots=float(tf.reduce_mean(tf.reduce_sum(tf.abs(q), 1))))
                print(row, flush=True)
                rows.append(row)
    save(folder / 'bands.csv', rows)


if __name__ == '__main__':
    main()
