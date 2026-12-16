"""Hirano et al., equations 1–9 and Section 6. All paper prices are normalized."""
import csv
from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from .engine import ledger, positions, cvar_loss
from .market import generate_gbm_path
from .models import build_deep_hedger_model, build_generator_model, draw


@dataclass(frozen=True)
class Contract:
    steps: int = 20
    spot: float = 1.
    strike: float = 1.
    maturity: float = 20/252
    vol: float = .2
    fee: float = .0001
    lookback: bool = False
    objective: str = 'cvar95'


def risk(pnl, objective):
    if objective in ('cvar90', 'cvar95'):
        return cvar_loss(pnl, .1 if objective == 'cvar90' else .05)
    lam = {'erm1': 1., 'erm10': 10., 'erm100': 100.}[objective]
    return (tf.reduce_logsumexp(-lam * pnl) - tf.math.log(tf.cast(tf.size(pnl), tf.float32))) / lam


def cost(paths, model, spec):
    held = positions(paths, model, 0., spec.maturity, spec.strike, spec.vol)
    end = tf.reduce_max(paths, axis=1) if spec.lookback else paths[:, -1]
    payoff = tf.nn.relu(end - spec.strike)
    return risk(ledger(paths, held, liability=payoff, fee=spec.fee)[0], spec.objective)


def brownian(spec, n, rng):
    return tf.constant(generate_gbm_path(spec.spot, 0, spec.vol, spec.maturity/spec.steps,
                                         spec.steps, rng, n))


def game(spec, epochs, size, trials, directory, resume=False):
    """Five disjoint hedger minibatches, then replay all innovations for G."""
    if size % 5 or min(epochs, size, trials) < 1:
        raise ValueError('Use positive counts and a training size divisible by five')
    model = build_deep_hedger_model()
    generator = build_generator_model(spec.steps)
    opt_h, opt_g = [tf.keras.optimizers.Adam(.001) for _ in range(2)]

    @tf.function
    def defend(noise):
        paths = draw(generator, noise, spec.spot)
        with tf.GradientTape() as tape:
            loss = cost(paths, model, spec)
        opt_h.apply_gradients(zip(tape.gradient(loss, model.trainable_weights), model.trainable_weights))

    @tf.function
    def attack(noise):
        with tf.GradientTape() as tape:
            loss = -cost(draw(generator, noise, spec.spot), model, spec)
        opt_g.apply_gradients(zip(tape.gradient(loss, generator.trainable_weights), generator.trainable_weights))
        return -loss

    @tf.function
    def validate(paths):
        return cost(paths, model, spec)

    # Common validation draws stabilize snapshot rankings. Never update on GBM.
    rng = np.random.default_rng(591)
    validation = [brownian(spec, 10000, rng) for _ in range(trials)]
    start, best = 0, np.inf
    history = directory / 'history.csv'
    if resume:
        # Persist both optimizers, not just inference weights.
        opt_h.build(model.trainable_variables)
        opt_g.build(generator.trainable_variables)
        state = tf.train.Checkpoint(hedger=model, market=generator, h=opt_h, g=opt_g)
        manager = tf.train.CheckpointManager(state, str(directory / 'restart'), 2)
        if manager.latest_checkpoint:
            state.restore(manager.latest_checkpoint).assert_existing_objects_matched()
            start = int(opt_g.iterations.numpy())
            rows = history.read_text().splitlines()[:start + 1]
            history.write_text('\n'.join(rows) + '\n')
            best = float((directory / 'selected.txt').read_text().split('validation=')[1])
    with history.open('a' if start else 'w', newline='') as stream:
        writer = csv.writer(stream)
        if not start:
            writer.writerow(['epoch', 'adversarial_cost', 'validation_cost', 'H_updates', 'G_updates'])
        for epoch in range(start + 1, epochs + 1):
            shape = [size, spec.steps, 4]
            noise = tf.random.stateless_normal(shape, [42, epoch]) if resume else tf.random.normal(shape)
            for batch in tf.split(noise, 5):
                defend(batch)
            loss = float(attack(noise))
            score = np.mean([float(validate(x)) for x in validation])
            if not np.isfinite([score, loss]).all():
                raise ArithmeticError('Nonfinite game cost')
            writer.writerow([epoch, loss, score, int(opt_h.iterations.numpy()), int(opt_g.iterations.numpy())])
            stream.flush()
            if score < best:
                best = score
                for net, name in [(model, 'game'), (generator, 'generator')]:
                    net.save_weights(str(directory / (name + '.weights.h5')))
                (directory / 'selected.txt').write_text(f'epoch={epoch} validation={score}\n')
            if resume and (epoch == 1 or epoch % 25 == 0 or epoch == epochs):
                manager.save(checkpoint_number=epoch)
            if epoch == 1 or epoch % 10 == 0:
                print(epoch, loss, score, flush=True)
    for net, name in [(model, 'game'), (generator, 'generator')]:
        net.load_weights(str(directory / (name + '.weights.h5')))
    return model, generator
