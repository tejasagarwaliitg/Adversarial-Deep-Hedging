# Cross-evaluate frozen generators and policies to check transfer.
"""Compare frozen intraday policies on common unseen draws. No training or market data."""
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

from hedging.india import K, STEPS, VOL, UNITS, simulate, losses
from hedging.market import generate_gbm_path
from hedging.models import build_deep_hedger_model, build_generator_model, draw


def main():
    tf.keras.utils.set_random_seed(867)
    folder = Path('results/nifty-full')
    n = 5000
    days = tf.cast(3 + tf.range(n) % 2, tf.float32)
    noise = tf.random.stateless_normal([n, STEPS, 4], [867, 0])
    markets = {'GBM': tf.constant(generate_gbm_path(K, 0, VOL, 1/(375*252), STEPS,
                                                   np.random.default_rng(867), n))}
    policies = {}
    for source in ['selected', 'latest']:
        model = build_deep_hedger_model(with_time=True)
        generator = build_generator_model(STEPS, bound=.05 / np.sqrt(375.))
        if source == 'selected':
            model.load_weights(str(folder / 'hedger.weights.h5'))
            generator.load_weights(str(folder / 'generator.weights.h5'))
            epoch = (folder / 'selected.txt').read_text().split()[0]
        else:
            path = tf.train.latest_checkpoint(str(folder / 'restart'))
            if path:
                status = tf.train.Checkpoint(model=model, generator=generator).restore(path)
                status.expect_partial().assert_existing_objects_matched()
                epoch = 'epoch=' + path.split('-')[-1]
            else:
                model.load_weights(str(folder / 'epoch100-hedger.weights.h5'))
                generator.load_weights(str(folder / 'epoch100-generator.weights.h5'))
                epoch = 'epoch=100' 
        policies[source + ' ' + epoch] = model
        markets[source + ' ' + epoch] = draw(generator, noise, K)
    rows = []
    for market, prices in markets.items():
        returns = np.diff(np.log(prices.numpy().astype(float)), axis=1)
        for name, policy in policies.items():
            marks, changes, gains, charges = simulate(prices, days, policy)
            total = losses(prices, days, policy).numpy()
            tail = np.argsort(total)[-n//20:]
            gross = (marks[:, -1]-marks[:, 0]-tf.reduce_sum(gains, 1)/UNITS).numpy()
            row = dict(market=market, policy=name, annual_vol=returns.std()*np.sqrt(375*252),
                       lag1=np.corrcoef(returns[:, :-1].ravel(), returns[:, 1:].ravel())[0, 1],
                       cvar=total[tail].mean(), gross_loss_same_tail=gross[tail].mean(),
                       fees_same_tail=(total-gross)[tail].mean(),
                       avg_lots=np.abs(changes.numpy()).sum(1).mean())
            print(row, flush=True)
            rows.append(row)
    with (folder / 'diagnostics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
