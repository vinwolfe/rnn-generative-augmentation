import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, losses, models, optimizers

from lib.common.generation import balanced_binary_labels


class TextGAN(models.Model):
    """Conditional GAN over token sequences; the generator produces soft (softmax) token distributions to stay differentiable."""

    def __init__(self, vocab_size, seq_len, latent_dim=32, embedding_dim=64, rnn_units=64, n_classes=2, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.n_classes = n_classes

        self.shared_embedding = layers.Embedding(vocab_size, embedding_dim)

        self.generator = models.Sequential([
            layers.Dense(rnn_units, activation="relu"),
            layers.RepeatVector(seq_len),
            layers.LSTM(rnn_units, return_sequences=True),
            layers.TimeDistributed(layers.Dense(vocab_size, activation="softmax")),
        ])

        self.discriminator = models.Sequential([
            layers.LSTM(rnn_units),
            layers.Dense(1, activation="sigmoid"),
        ])

    def embed_soft(self, soft_tokens):
        """soft_tokens: (batch, seq_len, vocab_size) -> (batch, seq_len, embedding_dim)."""
        return tf.matmul(soft_tokens, self.shared_embedding.embeddings)

    def generate(self, z, labels):
        label_onehot = tf.one_hot(labels, self.n_classes)
        gen_input = tf.concat([z, label_onehot], axis=-1)
        return self.generator(gen_input)

    def discriminate(self, token_embed, labels):
        label_onehot = tf.one_hot(labels, self.n_classes)
        label_seq = tf.repeat(label_onehot[:, None, :], self.seq_len, axis=1)
        disc_input = tf.concat([token_embed, label_seq], axis=-1)
        return self.discriminator(disc_input)

    def compile(self, g_optimizer="adam", d_optimizer="adam"):
        super().compile()
        self.g_optimizer = optimizers.get(g_optimizer)
        self.d_optimizer = optimizers.get(d_optimizer)
        self.loss_fn = losses.BinaryCrossentropy()

    def train_step(self, data):
        x, labels = data[0]
        batch_size = tf.shape(x)[0]
        real_embed = self.shared_embedding(x)

        z = tf.random.normal((batch_size, self.latent_dim))
        with tf.GradientTape() as d_tape:
            fake_embed = self.embed_soft(self.generate(z, labels))
            real_pred = self.discriminate(real_embed, labels)
            fake_pred = self.discriminate(fake_embed, labels)
            d_loss = self.loss_fn(tf.ones_like(real_pred), real_pred) + self.loss_fn(tf.zeros_like(fake_pred), fake_pred)
        d_grads = d_tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.d_optimizer.apply_gradients(zip(d_grads, self.discriminator.trainable_variables))

        z2 = tf.random.normal((batch_size, self.latent_dim))
        with tf.GradientTape() as g_tape:
            fake_embed = self.embed_soft(self.generate(z2, labels))
            fake_pred = self.discriminate(fake_embed, labels)
            g_loss = self.loss_fn(tf.ones_like(fake_pred), fake_pred)
        g_grads = g_tape.gradient(g_loss, self.generator.trainable_variables)
        self.g_optimizer.apply_gradients(zip(g_grads, self.generator.trainable_variables))

        return {"d_loss": d_loss, "g_loss": g_loss}


def build_gan(seq_len, vocab_size, latent_dim=32, n_classes=2):
    gan = TextGAN(vocab_size=vocab_size, seq_len=seq_len, latent_dim=latent_dim, n_classes=n_classes)
    gan.compile()
    return gan


def train_gan(gan, X_train, y_train, epochs=10, batch_size=64):
    return gan.fit([X_train, y_train], epochs=epochs, batch_size=batch_size)


def generate_synthetic_samples(gan, n_samples, label=None, batch_size=256):
    """Same interface as text/generative.py; decodes in chunks (see its generate_synthetic_samples for why)."""
    if label is None:
        labels = balanced_binary_labels(n_samples)
    else:
        labels = np.full(n_samples, label)

    token_chunks = []
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        z = tf.random.normal(shape=(end - start, gan.latent_dim))
        soft = gan.generate(z, labels[start:end])
        token_chunks.append(tf.argmax(soft, axis=-1).numpy().astype("int32"))

    return np.concatenate(token_chunks), labels
