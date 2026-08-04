import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from lib.common.generation import even_multiclass_labels, oversample_to_balance


class EcgVAE(models.Model):
    """Conditional VAE over raw ECG waveforms, so underrepresented heartbeat classes can be specifically oversampled."""

    def __init__(self, seq_len, latent_dim=16, n_classes=5, hidden_units=64, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.n_classes = n_classes

        self.encoder_dense = layers.Dense(hidden_units, activation="relu")
        self.z_mean = layers.Dense(latent_dim)
        self.z_log_var = layers.Dense(latent_dim)

        self.decoder_dense = layers.Dense(hidden_units, activation="relu")
        self.decoder_output = layers.Dense(seq_len, activation="sigmoid")

    def encode(self, x):
        h = self.encoder_dense(x)
        return self.z_mean(h), self.z_log_var(h)

    def reparameterize(self, mean, log_var):
        eps = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps

    def decode(self, z, labels):
        label_onehot = tf.one_hot(labels, self.n_classes)
        h = self.decoder_dense(tf.concat([z, label_onehot], axis=-1))
        return self.decoder_output(h)

    def call(self, inputs):
        x, labels = inputs
        mean, log_var = self.encode(x)
        z = self.reparameterize(mean, log_var)
        recon = self.decode(z, labels)

        recon_loss = tf.reduce_mean(tf.reduce_sum(tf.square(x - recon), axis=1))
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + log_var - tf.square(mean) - tf.exp(log_var), axis=1))
        self.add_loss(recon_loss + kl_loss)
        return recon


def build_vae(seq_len, latent_dim=16, n_classes=5):
    vae = EcgVAE(seq_len=seq_len, latent_dim=latent_dim, n_classes=n_classes)
    vae.compile(optimizer="adam")
    return vae


def train_vae(vae, X_train, y_train, epochs=20, batch_size=128):
    # Without this, the VAE reconstructs minority classes poorly - exactly what generate_to_balance leans on hardest.
    X_bal, y_bal = oversample_to_balance(X_train, y_train, n_classes=vae.n_classes)
    return vae.fit([X_bal, y_bal], epochs=epochs, batch_size=batch_size)


def generate_synthetic_samples(vae, n_samples, label=None):
    """Generates per-class so augmentation can target underrepresented classes; label=None means an even split."""
    if label is None:
        labels = even_multiclass_labels(n_samples, vae.n_classes)
    else:
        labels = np.full(n_samples, label)

    z = tf.random.normal(shape=(len(labels), vae.latent_dim))
    X_synthetic = vae.decode(z, labels).numpy()
    return X_synthetic, labels
