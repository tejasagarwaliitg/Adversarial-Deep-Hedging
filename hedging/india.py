# Compute options charges on premium turnover and futures charges on contract turnover.
"""February 2026 NIFTY intraday extension. Monetary inputs are rupees."""
import math
import tensorflow as tf

K, LOT, LOTS = 25700., 65, 100
UNITS = LOT * LOTS
MAX_LOTS = 1800 // LOT
STEPS = 374
VOL = .20


def minimum_margin(previous_index_close, future_price, future_lots,
                   portfolio_initial_margin=None, additional=0., short_lots=100):
    """Upfront IM + ELM for this non-expiry weekly short call and monthly future.

    Supply portfolio initial margin from the historical clearing SPAN calculation
    for this exact position, excluding ELM. Never infer it from the CSV.
    """
    if not all(math.isfinite(v) for v in (previous_index_close, future_price, additional,
                                          future_lots, short_lots)) or min(previous_index_close, future_price) <= 0:
        raise ValueError('Invalid reference data')
    if additional < 0 or short_lots < 0 or any(int(n) != n for n in (future_lots, short_lots)):
        raise ValueError('Invalid lots or add-ons')
    if portfolio_initial_margin is not None and (
            not math.isfinite(portfolio_initial_margin) or portfolio_initial_margin < 0):
        raise ValueError('Invalid portfolio IM')
    rate = .03 if K > previous_index_close * 1.10 else .02
    elm = LOT * (rate * previous_index_close * short_lots + .02 * future_price * abs(future_lots))
    return dict(elm=elm, initial=portfolio_initial_margin, additional=additional,
                minimum=None if portfolio_initial_margin is None else portfolio_initial_margin + elm + additional)


def fees(price, lots, option=False, breakdown=False):
    """Signed lots. Each child order is capped at 27 lots. No contract-note rounding."""
    qty = tf.abs(lots)
    value = price * qty * LOT
    orders = tf.math.ceil(qty / MAX_LOTS)
    # One NIFTY futures lot already exceeds the brokerage cap at realistic prices.
    if option:
        brokerage = 20. * orders
    else:
        whole = tf.floor(qty / MAX_LOTS)
        unit = price * LOT * .0003
        brokerage = whole * tf.minimum(20., unit * MAX_LOTS) + tf.minimum(20., unit * (qty - whole * MAX_LOTS))
    exchange = value * (3503 if option else 173) / 1e7
    ipft = value * (50 if option else 10) / 1e7
    sebi = value * 1e-6
    gst = .18 * (brokerage + exchange + ipft + sebi)
    stt = tf.where(lots < 0, value * (.001 if option else .0002), 0.)
    stamp = tf.where(lots > 0, value * (.00003 if option else .00002), 0.)
    if breakdown:
        return dict(brokerage=brokerage, exchange=exchange, ipft=ipft, sebi=sebi, gst=gst, stt=stt, stamp=stamp)
    return brokerage + exchange + ipft + sebi + gst + stt + stamp


def features(price, tau):
    """Zero-rate futures proxy. Never use observed closing prices in the policy."""
    scale = VOL * tf.sqrt(tau)
    d = tf.math.log(price / K) / scale + .5 * scale
    delta = .5 * (1 + tf.math.erf(d / math.sqrt(2)))
    mark = price * delta - K * .5 * (1 + tf.math.erf((d-scale) / math.sqrt(2)))
    return delta, mark


def band_target(target, previous, band):
    """Compare unrounded model delta with executed inventory before lot rounding."""
    return tf.where(tf.abs(target - previous) > band + 1e-7, target, previous)


@tf.function(reduce_retracing=True)
def simulate(paths, remaining, model, band=0.):
    if not 0 <= band <= 1:
        raise ValueError("Band must be between zero and one")
    # remaining counts full trading sessions AFTER today's close.
    tau = (remaining[:, None] + tf.range(STEPS, -1, -1, dtype=tf.float32)[None, :] / 375.) / 252.
    bs, marks = features(paths, tau)
    previous = tf.zeros_like(paths[:, :1])
    history = tf.TensorArray(tf.float32, size=STEPS)
    for t in tf.range(STEPS):
        target = model([paths[:, t:t+1]/K - 1., bs[:, t:t+1], previous, tau[:, t:t+1]])
        if band:
            target = tf.where(t == 0, target, band_target(target, previous, band))
        # Hard integer positions in forward pass, straight-through derivative.
        executed = target + tf.stop_gradient(tf.round(target * LOTS)/LOTS - target)
        previous = tf.ensure_shape(executed, previous.shape)
        history = history.write(t, previous[:, 0])
    held = tf.transpose(history.stack()) * LOTS
    padded = tf.pad(held, [[0, 0], [1, 1]])
    changes = padded[:, 1:] - padded[:, :-1]
    changes += tf.stop_gradient(tf.round(changes) - changes)
    gains = LOT * held * (paths[:, 1:] - paths[:, :-1])
    return marks, changes, gains, fees(paths, changes)


def losses(paths, remaining, model, band=0.):
    mark, _, gains, charges = simulate(paths, remaining, model, band)
    options = fees(mark[:, 0], tf.constant(-100.), True) + fees(mark[:, -1], tf.constant(100.), True)
    return mark[:, -1] - mark[:, 0] + (tf.reduce_sum(charges, 1) + options - tf.reduce_sum(gains, 1))/UNITS
