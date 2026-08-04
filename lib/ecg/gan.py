import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, losses, models, optimizers

from lib.common.generation import even_multiclass_labels, oversample_to_balance


class EcgGAN(models.Model):
    """Conditional GAN over raw ECG waveforms; Dense layers suffice since each sample is just a 187-length vector."""

    def __init__(self, seq_len, latent_dim=16, n_classes=5, hidden_units=64, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.n_classes = n_classes

        self.generator = models.Sequential([
            layers.Dense(hidden_units, activation="relu"),
            layers.Dense(hidden_units, activation="relu"),
            layers.Dense(seq_len, activation="sigmoid"),
        ])

        self.discriminator = models.Sequential([
            layers.Dense(hidden_units, activation="relu"),
            layers.Dense(hidden_units, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ])

    def generate(self, z, labels):
        label_onehot = tf.one_hot(labels, self.n_classes)
        return self.generator(tf.concat([z, label_onehot], axis=-1))

    def discriminate(self, x, labels):
        label_onehot = tf.one_hot(labels, self.n_classes)
        return self.discriminator(tf.concat([x, label_onehot], axis=-1))

    def compile(self, g_optimizer="adam", d_optimizer="adam"):
        super().compile()
        self.g_optimizer = optimizers.get(g_optimizer)
        self.d_optimizer = optimizers.get(d_optimizer)
        self.loss_fn = losses.BinaryCrossentropy()

    def train_step(self, data):
        x, labels = data[0]
        batch_size = tf.shape(x)[0]

        z = tf.random.normal((batch_size, self.latent_dim))
        with tf.GradientTape() as d_tape:
            fake = self.generate(z, labels)
            real_pred = self.discriminate(x, labels)
            fake_pred = self.discriminate(fake, labels)
            d_loss = self.loss_fn(tf.ones_like(real_pred), real_pred) + self.loss_fn(tf.zeros_like(fake_pred), fake_pred)
        d_grads = d_tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.d_optimizer.apply_gradients(zip(d_grads, self.discriminator.trainable_variables))

        z2 = tf.random.normal((batch_size, self.latent_dim))
        with tf.GradientTape() as g_tape:
            fake = self.generate(z2, labels)
            fake_pred = self.discriminate(fake, labels)
            g_loss = self.loss_fn(tf.ones_like(fake_pred), fake_pred)
        g_grads = g_tape.gradient(g_loss, self.generator.trainable_variables)
        self.g_optimizer.apply_gradients(zip(g_grads, self.generator.trainable_variables))

        return {"d_loss": d_loss, "g_loss": g_loss}


def build_gan(seq_len, latent_dim=16, n_classes=5):
    gan = EcgGAN(seq_len=seq_len, latent_dim=latent_dim, n_classes=n_classes)
    gan.compile()
    return gan


def train_gan(gan, X_train, y_train, epochs=20, batch_size=128):
    # Without this, the GAN learns minority classes poorly - exactly what generate_to_balance leans on hardest.
    X_bal, y_bal = oversample_to_balance(X_train, y_train, n_classes=gan.n_classes)
    return gan.fit([X_bal, y_bal], epochs=epochs, batch_size=batch_size)


def generate_synthetic_samples(gan, n_samples, label=None):
    """Same interface as ecg/generative.py so run scripts can swap VAE <-> GAN freely."""
    if label is None:
        labels = even_multiclass_labels(n_samples, gan.n_classes)
    else:
        labels = np.full(n_samples, label)

    z = tf.random.normal(shape=(len(labels), gan.latent_dim))
    X_synthetic = gan.generate(z, labels).numpy()
    return X_synthetic, labels
