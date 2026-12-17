# Use the same quote grid, fills and fees to compare all frozen policies.
"""Evaluate four frozen policies with identical execution. No fitting or model selection."""
import argparse
import csv
from pathlib import Path
import numpy as np
import tensorflow as tf
from hedging.india import K, LOT, LOTS, UNITS, STEPS, VOL, MAX_LOTS, fees, simulate, minimum_margin
from hedging.models import build_deep_hedger_model, build_generator_model, draw
from hedging.market import generate_gbm_path
from replay import DATES, save

ROOT = Path('results/nifty-full')


def policies():
    def delta(inputs):
        return inputs[1]
    yield 'Black-Scholes', delta
    for label, file in [('GBM RNN', 'small.weights.h5'), ('Frozen-generator RNN', 'large.weights.h5')]:
        original = build_deep_hedger_model()
        original.load_weights(file)
        # The earlier cells only consume moneyness, delta and previous position.
        def adapted(inputs, net=original):
            return net(inputs[:3])
        yield label, adapted
    model = build_deep_hedger_model(with_time=True)
    model.load_weights(str(ROOT / 'hedger.weights.h5'))
    yield 'ADH', model


def sessions(directory):
    for date, (days, prior) in DATES.items():
        file, = directory.glob(date + '_option*.csv')
        with file.open() as stream:
            data = {(r['minute_end'], r['symbol']): float(r['last_trade_price'])/100
                    for r in csv.DictReader(stream) if r['date'] == date}
        times = [f'{i//60:02}{i%60:02}00' for i in range(556,931)]
        prices, marks = np.array([[data[t,s] for t in times]
                                  for s in ('NIFTY26FEBFUT','NIFTY2621025700CE')])
        yield date, days, prior, prices, marks


def historical(directory, models):
    output = []
    for date, days, prior, prices, marks in sessions(directory):
        for label, model in models:
            for band in [0., .02]:
                _, trades, _, _ = simulate(tf.constant(prices[None], tf.float32),
                                            tf.constant([float(days)]), model, band)
                q = trades.numpy()[0].round().astype(int)
                held = q.cumsum()
                assert held[-1] == 0
                opt = np.zeros_like(q)
                opt[0], opt[-1] = -LOTS, LOTS
                def parts(p, x, option):
                    return fees(tf.constant(p, tf.float32), tf.constant(x, tf.float32), option, True)
                f, o = parts(prices, q, False), parts(marks, opt, True)
                items = {k:(f[k]+o[k]).numpy().astype(float) for k in f}
                costs = sum(items.values())
                gross = (marks[0]-marks)*UNITS + np.r_[0,np.cumsum(np.diff(prices)*held[:-1]*LOT)]
                net = gross - costs.cumsum()
                peak = max(minimum_margin(prior,p,h)['elm'] for p,h in zip(prices[:-1],held[:-1]))
                output.append(dict(date=date, model=label, band=band, gross=gross[-1], fees=costs.sum(),
                                   net=net[-1], drawdown=max(np.maximum.accumulate(np.r_[0,net])[1:]-net),
                                   futures_orders=int(np.ceil(abs(q)/MAX_LOTS).sum()), lots=abs(q).sum(),
                                   peak_elm=peak, **{k:v.sum() for k,v in items.items()}))
    save(Path('comparison.csv'), output)


def stress(models):
    n = 10000
    days = tf.cast(3 + tf.range(n)%2, tf.float32)
    paths = generate_gbm_path(K,0,VOL,1/(375*252),STEPS,np.random.default_rng(926),n)
    jump = paths.copy()
    jump[:, STEPS//2:] *= np.where((np.arange(n)//2 % 2)[:,None],1.02,.98)
    generator = build_generator_model(STEPS,bound=.05/np.sqrt(375.))
    generator.load_weights(str(ROOT/'generator.weights.h5'))
    adv = draw(generator,tf.random.stateless_normal([n,STEPS,4],[926,0]),K)
    output = []
    for label, model in models:
        for band in [0., .02]:
            for market, p in [('GBM',tf.constant(paths)), ('Jump',tf.constant(jump)), ('Generator',adv)]:
                mark, _, gains, cost = simulate(p,days,model,band)
                options = fees(mark[:,0],tf.constant(-100.),True)+fees(mark[:,-1],tf.constant(100.),True)
                loss = mark[:,-1]-mark[:,0]+(tf.reduce_sum(cost,1)+options-tf.reduce_sum(gains,1))/UNITS
                assert np.isfinite(loss.numpy()).all()
                output.append(dict(model=label,band=band,market=market,mean_loss=float(tf.reduce_mean(loss)),
                                   cvar95=float(tf.reduce_mean(tf.math.top_k(loss,n//20).values))))
        print(label, flush=True)
    save(Path('robustness.csv'), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,help='Optional private quote folder')
    args = parser.parse_args()
    models = list(policies())
    if args.data:
        historical(args.data,models)
    stress(models)
