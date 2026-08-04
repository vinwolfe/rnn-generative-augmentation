import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, losses, models

from lib.common.generation import balanced_binary_labels


class TextVAE(models.Model):
    """Conditional VAE over token sequences, so synthetic samples come out with a known class for augmentation."""

    def __init__(self, vocab_size, seq_len, embedding_dim=64, latent_dim=32, rnn_units=64, n_classes=2, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.n_classes = n_classes

        self.embedding = layers.Embedding(vocab_size, embedding_dim)
        self.encoder_rnn = layers.LSTM(rnn_units)
        self.z_mean = layers.Dense(latent_dim)
        self.z_log_var = layers.Dense(latent_dim)

        self.decoder_repeat = layers.RepeatVector(seq_len)
        self.decoder_rnn = layers.LSTM(rnn_units, return_sequences=True)
        self.decoder_output = layers.TimeDistributed(layers.Dense(vocab_size, activation="softmax"))

    def encode(self, x):
        h = self.encoder_rnn(self.embedding(x))
        return self.z_mean(h), self.z_log_var(h)

    def reparameterize(self, mean, log_var):
        eps = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps

    def decode(self, z, labels):
        label_onehot = tf.one_hot(labels, self.n_classes)
        z_cond = tf.concat([z, label_onehot], axis=-1)
        h = self.decoder_rnn(self.decoder_repeat(z_cond))
        return self.decoder_output(h)

    def call(self, inputs):
        x, labels = inputs
        mean, log_var = self.encode(x)
        z = self.reparameterize(mean, log_var)
        recon = self.decode(z, labels)

        recon_loss = tf.reduce_mean(tf.reduce_sum(losses.sparse_categorical_crossentropy(x, recon), axis=1))
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + log_var - tf.square(mean) - tf.exp(log_var), axis=1))
        self.add_loss(recon_loss + kl_loss)
        return recon


def build_vae(seq_len, vocab_size, latent_dim=32, n_classes=2):
    vae = TextVAE(vocab_size=vocab_size, seq_len=seq_len, latent_dim=latent_dim, n_classes=n_classes)
    vae.compile(optimizer="adam")
    return vae


def train_vae(vae, X_train, y_train, epochs=10, batch_size=64):
    return vae.fit([X_train, y_train], epochs=epochs, batch_size=batch_size)


def generate_synthetic_samples(vae, n_samples, label=None, batch_size=256):
    """Samples latent vectors, decodes to token sequences in chunks to avoid materializing one huge logits tensor."""
    if label is None:
        labels = balanced_binary_labels(n_samples)
    else:
        labels = np.full(n_samples, label)

    token_chunks = []
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        z = tf.random.normal(shape=(end - start, vae.latent_dim))
        logits = vae.decode(z, labels[start:end])
        token_chunks.append(tf.argmax(logits, axis=-1).numpy().astype("int32"))

    return np.concatenate(token_chunks), labels
