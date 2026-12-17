# Verify the checkpoint against the training log before testing on fresh draws.
"""Verify the 100-epoch run and evaluate both saved policies on new common paths."""
from pathlib import Path
import csv

import numpy as np
import tensorflow as tf

from hedging.india import K, STEPS, VOL, losses
from hedging.market import generate_gbm_path
from hedging.models import build_deep_hedger_model, build_generator_model
from replay import save

ROOT = Path('results/nifty-full')


def verify():
    with (ROOT / 'history.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 100
    for i, row in enumerate(rows, 1):
        assert (int(row['epoch']), int(row['H_updates']), int(row['G_updates'])) == (i, 5*i, i)
        assert np.isfinite([float(row[k]) for k in ('G_cost', 'validation', 'seconds')]).all()
    best = min(rows, key=lambda r: float(r['validation']))
    assert (ROOT / 'selected.txt').read_text().split()[0] == 'epoch=' + best['epoch']
    return best


def main():
    best = verify()
    selected, final = [build_deep_hedger_model(with_time=True) for _ in range(2)]
    selected.load_weights(str(ROOT / 'hedger.weights.h5'))
    generator = build_generator_model(STEPS, bound=.05 / np.sqrt(375.))
    last = tf.train.Checkpoint(model=final, generator=generator)
    if (ROOT / 'restart/ckpt-100.index').exists():
        last.restore(str(ROOT / 'restart/ckpt-100')).expect_partial().assert_existing_objects_matched()
        for net, name in [(final, 'hedger'), (generator, 'generator')]:
            net.save_weights(str(ROOT / f'epoch100-{name}.weights.h5'))
    else:
        final.load_weights(str(ROOT / 'epoch100-hedger.weights.h5'))
        generator.load_weights(str(ROOT / 'epoch100-generator.weights.h5'))

    # Fresh common draws, independent of seed 591 used for epoch selection.
    n = 10000
    days = tf.cast(3 + tf.range(n) % 2, tf.float32)
    paths = tf.constant(generate_gbm_path(K, 0, VOL, 1/(375*252), STEPS,
                                         np.random.default_rng(316071), n))
    results = []
    for policy, epoch, model in [('selected', best['epoch'], selected), ('last', 100, final)]:
        for band in [0., .02]:
            loss = losses(paths, days, model, band).numpy()
            assert np.isfinite(loss).all()
            results.append(dict(policy=policy, epoch=epoch, band=band, paths=n,
                                mean_net_pnl=-float(loss.mean()),
                                cvar95=float(np.sort(loss)[-500:].mean())))
    save(ROOT / 'independent.csv', results)
    print('Verified all epochs and restored both networks.', results)


if __name__ == '__main__':
    main()
