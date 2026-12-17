# Start flat each day and use the previous futures position for the next price move.
"""Frozen model, one independent portfolio per day, no overnight inventory."""
import argparse
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

from hedging.india import LOT, LOTS, MAX_LOTS, UNITS, simulate, fees, minimum_margin
from hedging.models import build_deep_hedger_model

# Complete sessions after close and previous NIFTY cash index close for ELM.
DATES = {'20260204': (4, 25727.55), '20260205': (3, 25776.)}


def save(file, rows):
    with file.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def replay(folder, band=0.):
    output = folder / f"band-{band:g}" if band else folder
    output.mkdir(exist_ok=True)
    model = build_deep_hedger_model(with_time=True)
    model.load_weights(str(folder / 'hedger.weights.h5'))
    summary = []
    for date, (days, prior) in DATES.items():
        file, = Path('data').glob(date + '_option*.csv')
        quotes = {}
        with file.open() as stream:
            for row in csv.DictReader(stream):
                if row['date'] != date:
                    raise ValueError('Date mismatch')
                key = (row['minute_end'], row['symbol'])
                if key in quotes:
                    raise ValueError('Duplicate quote')
                quotes[key] = float(row['last_trade_price']) / 100
        times = [f'{i//60:02}{i%60:02}00' for i in range(556, 931)]
        future, call = np.array([[quotes[t, s] for t in times]
                                 for s in ('NIFTY26FEBFUT', 'NIFTY2621025700CE')])
        if not np.all(np.isfinite([future, call])) or min(future.min(), call.min()) <= 0:
            raise ValueError('Invalid quote')
        _, trades, _, _ = simulate(tf.constant(future[None], tf.float32), tf.constant([float(days)]), model, band)
        trade = trades.numpy()[0].round().astype(int)
        position = trade.cumsum()
        assert position[-1] == 0
        changes = np.zeros(len(times))
        changes[0], changes[-1] = -LOTS, LOTS
        def detail(p, q, opt):
            return fees(tf.constant(p, tf.float32), tf.constant(q, tf.float32), opt, True)
        futures, options = detail(future, trade, False), detail(call, changes, True)
        charges = {k: (futures[k] + options[k]).numpy().astype(float) for k in futures}
        costs = sum(charges.values())
        gains = np.r_[0, np.cumsum(np.diff(future) * position[:-1] * LOT)]
        gross = gains + (call[0] - call)*UNITS
        net = gross - costs.cumsum()
        elm = [minimum_margin(prior, f, q, short_lots=0 if i == 374 else LOTS)['elm']
               for i, (f, q) in enumerate(zip(future, position))]
        rows = [dict(time=t, future=future[i], call=call[i], order_lots=trade[i], held=position[i],
                     gross=gross[i], net=net[i], elm_only=elm[i], **{k:v[i] for k,v in charges.items()})
                for i,t in enumerate(times)]
        save(output / (date + '.csv'), rows)
        summary.append(dict(date=date, gross=gross[-1], fees=costs.sum(), net=net[-1],
                            drawdown=max(np.maximum.accumulate(np.r_[0,net])[1:] - net),
                            futures_orders=int(np.ceil(abs(trade)/MAX_LOTS).sum()), option_orders=8,
                            lots_traded=abs(trade).sum(), peak_elm_only=max(elm), minimum_margin='SPAN unavailable'))
    save(output / 'sessions.csv', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--band', type=float, default=0.)
    args = parser.parse_args()
    replay(Path('results') / ('nifty-full' if args.full else 'nifty-benchmark'), args.band)
