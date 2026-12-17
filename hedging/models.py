# The hedge recurs through executed inventory. The market generator carries separate price and hidden state.
"""Workbook cells 38, 56 and 57. The previous holding supplies recurrence."""
import tensorflow as tf
from tensorflow.keras import layers, models

def build_deep_hedger_model(with_time=False):
    # Inputs at time step t
    moneyness_input_t = layers.Input(shape=(1,), name='moneyness_t')   # (S_t / K) - 1.0
    bs_delta_input_t = layers.Input(shape=(1,), name='bs_delta_t')     # Black-Scholes delta
    prev_delta_input_t = layers.Input(shape=(1,), name='prev_delta_t') # Previous hedge delta_{t-1}

    inputs = [moneyness_input_t, bs_delta_input_t, prev_delta_input_t]
    if with_time:
        inputs.append(layers.Input(shape=(1,), name="remaining_years"))
    concat = layers.Concatenate()(inputs)

    h = layers.Dense(32, activation='tanh')(concat)
    h = layers.Dense(32, activation='tanh')(h)

    # Small kernel initialization so the initial policy starts near BS delta
    delta_adjustment = layers.Dense(
        1,
        activation='tanh',
        kernel_initializer=tf.keras.initializers.RandomNormal(stddev=1e-3),
        bias_initializer='zeros'
    )(h)

    # Residual connection around BS delta, clipped to valid [-1, 1] hedge bounds
    output_delta_t = layers.Lambda(
        lambda x: tf.clip_by_value(x[0] + x[1], -1.0, 1.0),
        name='output_delta_t'
    )([bs_delta_input_t, delta_adjustment])

    return models.Model(
        inputs=inputs,
        outputs=output_delta_t,
        name='deep_hedger_cell'
    )


class MarketCell(layers.Layer):
    """Equation 8. State is (log price relative to start, recurrent memory)."""
    state_size = [1, 16]
    output_size = 1

    def __init__(self, bound=.05):
        super().__init__()
        self.bound = bound
        self.hidden = layers.Dense(16, activation='tanh')
        self.increment = layers.Dense(1, activation='tanh')

    def build(self, input_shape):
        self.hidden.build((None, 17 + input_shape[-1]))
        self.increment.build((None, 16))
        super().build(input_shape)

    def call(self, noise, states):
        log_price, memory = states
        h = self.hidden(tf.concat([log_price, memory, noise], axis=1))
        next_log = log_price + self.bound * self.increment(h)
        return next_log, [next_log, h]


def build_generator_model(num_steps, bound=.05):
    noise = layers.Input((num_steps, 4))
    logs = layers.RNN(MarketCell(bound), return_sequences=True)(noise)
    return models.Model(noise, logs, name='causal_market')


def draw(generator, noise, spot):
    logs = generator(noise)[:, :, 0]
    return spot * tf.exp(tf.pad(logs, [[0, 0], [1, 0]]))


def generate_adversarial_paths(generator_model, S0, batch_size):
    noise = tf.random.normal([batch_size, generator_model.input_shape[1], 4])
    return draw(generator_model, noise, S0)
