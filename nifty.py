# Select the tail across the full batch before recomputing it with gradients.
"""Train the intraday game without reading either historical session."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from hedging.india import K, STEPS, VOL, losses
from hedging.models import build_deep_hedger_model, build_generator_model, draw
from hedging.market import generate_gbm_path


def stalled(epoch, best_epoch, patience):
    """Count epochs since the best validation score, including before a restart."""
    return patience is not None and epoch - best_epoch >= patience


def train(full=False, pilot=False, until=None, patience=None):
    if until is not None:
        full = True
    tf.keras.utils.set_random_seed(42)
    epochs, size, nval, trials = (5000, 50000, 10000, 20) if full or pilot else (10, 500, 500, 2)
    if until is not None:
        epochs = until
    if pilot:
        epochs = 10
    folder = Path('results') / ('nifty-full' if full or pilot else 'nifty-benchmark')
    folder.mkdir(exist_ok=True, parents=True)
    model = build_deep_hedger_model(with_time=True)
    generator = build_generator_model(STEPS, bound=.05 / np.sqrt(375.))
    h, g = [tf.keras.optimizers.Adam(.001) for _ in range(2)]
    h.build(model.trainable_variables)
    g.build(generator.trainable_variables)
    rng = np.random.default_rng(591)
    validation = [tf.constant(generate_gbm_path(K, 0, VOL, 1/(375*252), STEPS, rng, nval))
                  for _ in range(trials)]

    def clock(n):
        return tf.cast(3 + tf.range(n) % 2, tf.float32)

    @tf.function
    def score(paths, days):
        return losses(paths, days, model)

    @tf.function
    def forward(z, days):
        return score(draw(generator, z, K), days)

    @tf.function
    def update(z, days, attack):
        # Recompute only the global worst 5% to bound backpropagation memory.
        with tf.GradientTape() as tape:
            value = tf.reduce_mean(forward(z, days)) * (-1. if attack else 1.)
        net, optimizer = (generator, g) if attack else (model, h)
        grads = tape.gradient(value, net.trainable_weights)
        tf.debugging.assert_all_finite(tf.linalg.global_norm(grads), 'Invalid game gradient')
        optimizer.apply_gradients(zip(grads, net.trainable_weights))

    def step(z, attack):
        n = len(z)
        days = clock(n)
        values = tf.concat([forward(z[i:i+1000], days[i:i+1000]) for i in range(0, n, 1000)], 0)
        tail = tf.math.top_k(values, n//20)
        update(tf.gather(z, tail.indices), tf.gather(days, tail.indices), attack)
        return float(tf.reduce_mean(tail.values))

    best = np.inf
    done = best_epoch = 0
    history = folder / 'history.csv'
    if full or pilot:
        state = tf.train.Checkpoint(model=model, generator=generator, h=h, g=g)
        manager = tf.train.CheckpointManager(state, str(folder / 'restart'), 2)
        if manager.latest_checkpoint:
            state.restore(manager.latest_checkpoint).assert_existing_objects_matched()
            done = int(g.iterations.numpy())
            rows = history.read_text().splitlines()[:done+1]
            history.write_text('\n'.join(rows)+'\n')
            best_epoch = int((folder / "selected.txt").read_text().split()[0].split("=")[1])
            best = float((folder / 'selected.txt').read_text().split('validation=')[1])
    with history.open('a' if done else 'w', newline='') as stream:
        writer = csv.writer(stream)
        if not done:
            writer.writerow(['epoch', 'G_cost', 'validation', 'seconds', 'H_updates', 'G_updates'])
        for epoch in range(done+1, epochs+1):
            if stalled(epoch - 1, best_epoch, patience):
                print(f'Stopped at {epoch-1}. Best validation epoch {best_epoch}.')
                break
            start = time.monotonic()
            z = tf.random.stateless_normal([size, STEPS, 4], [42, epoch])
            for batch in tf.split(z, 5):
                step(batch, False)
            loss = step(z, True)
            val = np.mean([float(tf.reduce_mean(tf.math.top_k(score(p, clock(nval)), nval//20).values))
                           for p in validation])
            if not np.isfinite([loss, val]).all():
                raise ArithmeticError('Nonfinite game or validation cost')
            if val < best:
                best_epoch = epoch
                best = val
                model.save_weights(str(folder / 'hedger.weights.h5'))
                generator.save_weights(str(folder / 'generator.weights.h5'))
                (folder / 'selected.txt').write_text(f'epoch={epoch} validation={val}\n')
            row = [epoch, loss, val, time.monotonic()-start, int(h.iterations.numpy()), int(g.iterations.numpy())]
            writer.writerow(row)
            stream.flush()
            if full or pilot:
                manager.save(checkpoint_number=epoch)
            print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--full', action='store_true')
    mode.add_argument('--pilot', action='store_true')
    mode.add_argument('--until', type=int, help='Absolute target epoch at full batch size')
    parser.add_argument('--patience', type=int, help='Stop after N epochs without improvement')
    args = parser.parse_args()
    if any(v is not None and v < 1 for v in (args.until, args.patience)):
        parser.error('Epoch target and patience must be positive')
    train(**vars(args))
