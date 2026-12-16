"""Shared training loop for the fixed GBM and generated datasets."""
import tensorflow as tf

from .engine import positions, ledger, cvar_loss
from .models import build_deep_hedger_model, build_generator_model, generate_adversarial_paths


def trainer(model):
    """Bind each optimizer to one set of weights before tracing."""
    network = model
    optimizer = tf.keras.optimizers.Adam(1e-3)

    @tf.function(reduce_retracing=True)
    def update(batch):
        with tf.GradientTape() as tape:
            paths = batch
            pnl = ledger(paths, positions(paths, model))[0]
            # A fixed premium shifts CVaR by a constant and has zero gradient.
            loss = cvar_loss(pnl)
        gradients = tape.gradient(loss, network.trainable_variables)
        gradients, norm = tf.clip_by_global_norm(gradients, 1.)
        tf.debugging.assert_all_finite(norm, "Invalid gradient")
        optimizer.apply_gradients(zip(gradients, network.trainable_variables))
        return loss
    return update


def fit(paths, epochs, rng):
    model = build_deep_hedger_model()
    update = trainer(model)
    for epoch in range(epochs):
        shuffled = rng.permutation(paths)
        for start in range(0, len(paths), 256):
            update(tf.constant(shuffled[start:start+256]))
        print(f'{len(paths)} paths, epoch {epoch+1}/{epochs}', flush=True)
    return model


