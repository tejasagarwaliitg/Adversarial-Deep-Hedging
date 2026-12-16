"""Shared short-call accounting for training and evaluation (cells 40, 53, 72, 75)."""
import tensorflow as tf

STRIKE = 25700.
VOL = 0.60
YEAR = 1 / 252
FEE = 0.001


def deltas(paths, maturity=YEAR, strike=STRIKE, vol=VOL):
    """Zero-rate BS call delta. Exclude maturity, when we liquidate."""
    steps = tf.shape(paths)[1] - 1
    tau = maturity * tf.cast(tf.range(steps, 0, -1), tf.float32) / tf.cast(steps, tf.float32)
    scale = vol * tf.sqrt(tau)
    d1 = tf.math.log(paths[:, :-1] / strike) / scale + 0.5 * scale
    return 0.5 * (1 + tf.math.erf(d1 / tf.sqrt(2.)))


@tf.function(reduce_retracing=True)
def positions(paths, model=None, band=0., maturity=YEAR, strike=STRIKE, vol=VOL):
    """Feed back the executed position, including skipped trades."""
    bs = deltas(paths, maturity, strike, vol)
    if model is None and not band:
        return bs
    previous = tf.zeros_like(paths[:, :1])
    history = tf.TensorArray(tf.float32, size=tf.shape(bs)[1])
    for t in tf.range(tf.shape(bs)[1]):
        target = bs[:, t:t+1]
        if model is not None:
            target = model([paths[:, t:t+1] / strike - 1, target, previous])
        if band:
            target = tf.where(tf.abs(target - previous) > band, target, previous)
        previous = tf.ensure_shape(target, previous.shape)
        history = history.write(t, previous[:, 0])
    return tf.transpose(history.stack())


def ledger(paths, held, premium=0., liability=None, fee=FEE):
    """Return terminal P&L, total fees, trade count and hedge account over time."""
    padded = tf.pad(held, [[0, 0], [1, 1]])
    trades = tf.abs(padded[:, 1:] - padded[:, :-1])
    costs = fee * paths * trades
    gains = held * (paths[:, 1:] - paths[:, :-1])
    account = premium + tf.cumsum(tf.pad(gains, [[0, 0], [1, 0]]) - costs, axis=1)
    if liability is None:
        liability = tf.nn.relu(paths[:, -1] - STRIKE)
    return (account[:, -1] - liability, tf.reduce_sum(costs, 1),
            tf.math.count_nonzero(trades, axis=1), account)


def cvar_loss(pnl_values, alpha=0.05):
    """Mean loss of the worst ceil(alpha * n) outcomes."""
    n = tf.cast(tf.shape(pnl_values)[0], tf.float32)
    return -tf.reduce_mean(tf.sort(pnl_values)[:tf.cast(tf.math.ceil(n * alpha), tf.int32)])
