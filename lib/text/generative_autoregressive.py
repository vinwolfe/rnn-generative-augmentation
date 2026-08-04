"""Second text VAE variant (`vae_autoregressive`): an autoregressive, sampling-based decoder that fixes TextVAE's posterior collapse."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, losses, models

from lib.common.generation import balanced_binary_labels

TEMPERATURE = 0.8  # below 1.0 to stay close to the model's learned distribution, but > 0 so sampling still breaks greedy decoding's looping
TOP_K = 40  # caps sampling to plausible next-tokens, avoiding the long low-probability tail of a 10,000-word vocabulary


class TextVAEAutoregressive(models.Model):
    """Same encoder and KL loss as TextVAE - only the decoder changes."""

    def __init__(self, vocab_size, seq_len, embedding_dim=64, latent_dim=32, rnn_units=64, n_classes=2, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.n_classes = n_classes

        self.embedding = layers.Embedding(vocab_size, embedding_dim)
        self.encoder_rnn = layers.LSTM(rnn_units)
        self.z_mean = layers.Dense(latent_dim)
        self.z_log_var = layers.Dense(latent_dim)

        self.decoder_cell = layers.LSTMCell(rnn_units)
        self.decoder_rnn = layers.RNN(self.decoder_cell, return_sequences=True, return_state=True)
        self.decoder_output = layers.Dense(vocab_size, activation="softmax")

    def encode(self, x):
        h = self.encoder_rnn(self.embedding(x))
        return self.z_mean(h), self.z_log_var(h)

    def reparameterize(self, mean, log_var):
        eps = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps

    def decode_teacher_forced(self, z, labels, x):
        """Training-time decode: true previous token in, true next token predicted (position 0 uses the padding id as start-of-sequence)."""
        batch = tf.shape(x)[0]
        start = tf.zeros((batch, 1), dtype=x.dtype)
        shifted = tf.concat([start, x[:, :-1]], axis=1)
        embedded = self.embedding(shifted)

        label_onehot = tf.one_hot(labels, self.n_classes)
        z_cond = tf.concat([z, label_onehot], axis=-1)
        z_cond_seq = tf.repeat(z_cond[:, None, :], self.seq_len, axis=1)

        decoder_input = tf.concat([embedded, z_cond_seq], axis=-1)
        seq_output, _, _ = self.decoder_rnn(decoder_input)
        return self.decoder_output(seq_output)

    def call(self, inputs):
        x, labels = inputs
        mean, log_var = self.encode(x)
        z = self.reparameterize(mean, log_var)
        recon = self.decode_teacher_forced(z, labels, x)

        recon_loss = tf.reduce_mean(tf.reduce_sum(losses.sparse_categorical_crossentropy(x, recon), axis=1))
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + log_var - tf.square(mean) - tf.exp(log_var), axis=1))
        self.add_loss(recon_loss + kl_loss)
        return recon

    def generate_autoregressive(self, z, labels, seq_len=None, temperature=None, top_k=0):
        """Generation-time decode: feeds its own previous prediction back in; temperature/top_k sampling replaces greedy argmax."""
        seq_len = seq_len or self.seq_len
        batch = tf.shape(z)[0]
        label_onehot = tf.one_hot(labels, self.n_classes)
        z_cond = tf.concat([z, label_onehot], axis=-1)

        state = self.decoder_cell.get_initial_state(batch_size=batch)
        token = tf.zeros((batch,), dtype=tf.int32)
        tokens = []
        for _ in range(seq_len):
            embedded = self.embedding(token)
            step_input = tf.concat([embedded, z_cond], axis=-1)
            output, state = self.decoder_cell(step_input, state)
            probs = self.decoder_output(output)
            if temperature is None:
                token = tf.argmax(probs, axis=-1, output_type=tf.int32)
            else:
                logits = tf.math.log(probs + 1e-9) / temperature
                if top_k > 0:
                    top_vals, top_idx = tf.math.top_k(logits, k=top_k)
                    mask = tf.fill(tf.shape(logits), -1e9)
                    logits = tf.tensor_scatter_nd_update(
                        mask,
                        tf.stack([tf.repeat(tf.range(batch), top_k), tf.reshape(top_idx, [-1])], axis=1),
                        tf.reshape(top_vals, [-1]),
                    )
                token = tf.random.categorical(logits, num_samples=1, dtype=tf.int32)[:, 0]
            tokens.append(token)
        return tf.stack(tokens, axis=1)


def build_vae_autoregressive(seq_len, vocab_size, latent_dim=32, n_classes=2):
    vae = TextVAEAutoregressive(vocab_size=vocab_size, seq_len=seq_len, latent_dim=latent_dim, n_classes=n_classes)
    vae.compile(optimizer="adam")
    return vae


def train_vae_autoregressive(vae, X_train, y_train, epochs=10, batch_size=64):
    return vae.fit([X_train, y_train], epochs=epochs, batch_size=batch_size)


def generate_synthetic_samples(vae, n_samples, label=None, batch_size=256):
    """Same signature and chunking pattern as text/generative.py's generate_synthetic_samples; decodes with sampling, not argmax."""
    if label is None:
        labels = balanced_binary_labels(n_samples)
    else:
        labels = np.full(n_samples, label)

    token_chunks = []
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        z = tf.random.normal(shape=(end - start, vae.latent_dim))
        tokens = vae.generate_autoregressive(z, labels[start:end], temperature=TEMPERATURE, top_k=TOP_K)
        token_chunks.append(tokens.numpy().astype("int32"))

    return np.concatenate(token_chunks), labels
