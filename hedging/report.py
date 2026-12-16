"""Paired comparisons on fresh GBM paths, shock scenarios and local quotes."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .engine import STRIKE, YEAR, VOL, positions, ledger, cvar_loss
from .market import generate_gbm_path, black_scholes
from .models import build_deep_hedger_model, build_generator_model, generate_adversarial_paths

NAMES = ['Black-Scholes', 'Hedger RNN', 'More Experienced Hedger', 'Adversarial Deep Hedger']


def sessions():
    for file in sorted(Path('data').glob('2026020[45]_option*.csv')):
        quotes = {}
        with file.open() as stream:
            for row in csv.DictReader(stream):
                quotes.setdefault(row['minute_end'], {})[row['symbol']] = float(row['last_trade_price']) / 100
        future, call = 'NIFTY26FEBFUT', 'NIFTY2621025700CE'
        pairs = [(q[future], q[call]) for _, q in sorted(quotes.items()) if future in q and call in q]
        prices, options = np.asarray(pairs, dtype=np.float32).T
        yield file.name[:8], tf.constant(prices[None, :]), options[0], options[-1]


def evaluate(directory, files, steps, spot):
    policies = [None] + [build_deep_hedger_model() for _ in range(3)]
    generator = build_generator_model(steps)
    for model, file in zip(policies[1:] + [generator], files):
        model.load_weights(str(file))
    premium = black_scholes(spot, STRIKE, YEAR, 0, VOL, 'call')[0]
    paths = generate_gbm_path(spot, 0, VOL, YEAR/steps, steps, np.random.default_rng(44), 10000)
    shocked = paths.copy()
    shocked[:, steps//2:] *= np.where(np.arange(len(paths))[:, None] % 2, 1.05, .95)
    generated = generate_adversarial_paths(generator, spot, 1000)
    scenarios = [('GBM', tf.constant(paths)), ('Jump', tf.constant(shocked)), ('Generator', generated)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    with (directory / 'metrics.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('scenario model band n mean_pnl rmse cvar_loss_95 downside_rms fees trades'.split())
        for scenario, prices in scenarios:
            for name, model in zip(NAMES, policies):
                for i, band in enumerate([0., .02]):
                    held = positions(prices, model, band)
                    pnl, fees, trades, _ = ledger(prices, held, premium)
                    p = pnl.numpy()
                    values = [p.mean(), np.sqrt(np.mean(p**2)), float(cvar_loss(pnl)),
                              np.sqrt(np.mean(np.minimum(p, 0)**2)), fees.numpy().mean(), trades.numpy().mean()]
                    if not np.isfinite(values).all():
                        raise ArithmeticError(name)
                    writer.writerow([scenario, name, band, len(p)] + [round(float(v), 4) for v in values])
                    if scenario == 'GBM':
                        axes[i].hist(p, bins=90, histtype='step', label=name, linewidth=1.5)
    for ax, title in zip(axes, ['Every target change', '0.02 no-trade band']):
        ax.set(title=title, xlabel='Net P&L per call (₹)', ylabel='Paths')
        ax.axvline(0, color='black', lw=.7)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory / 'pnl.png', dpi=160)
    plt.close(fig)
    # A session close is a mark, not necessarily option settlement.
    with (directory / 'sessions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'quotes', 'model', 'band', 'net_pnl', 'fees', 'trades'])
        for date, prices, opening, closing in sessions():
            for name, model in zip(NAMES, policies):
                for band in (0., .02):
                    held = positions(prices, model, band)
                    p, costs, count, _ = ledger(prices, held, opening, closing)
                    writer.writerow([date, prices.shape[1], name, band, float(p[0]), float(costs[0]), int(count[0])])
    print('Saved results to', directory)
