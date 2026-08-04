"""Third text VAE variant (`vae_klanneal`): a beta-annealed KL term, kept only to document that it doesn't fix TextVAE's collapse either."""
import tensorflow as tf
from tensorflow.keras import callbacks, losses

from lib.text.generative import TextVAE


class TextVAEKLAnneal(TextVAE):
    """Same architecture as TextVAE - only the loss changes: the KL term is scaled by self.beta, ramped 0->1 by KLAnnealCallback."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = tf.Variable(0.0, trainable=False, dtype=tf.float32)

    def call(self, inputs):
        x, labels = inputs
        mean, log_var = self.encode(x)
        z = self.reparameterize(mean, log_var)
        recon = self.decode(z, labels)

        recon_loss = tf.reduce_mean(tf.reduce_sum(losses.sparse_categorical_crossentropy(x, recon), axis=1))
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + log_var - tf.square(mean) - tf.exp(log_var), axis=1))
        self.add_loss(recon_loss + self.beta * kl_loss)
        return recon


class KLAnnealCallback(callbacks.Callback):
    """Ramps model.beta linearly from 0 to 1 over the first warmup_fraction of training."""

    def __init__(self, total_epochs, warmup_fraction=0.5):
        super().__init__()
        self.warmup_epochs = max(1, int(total_epochs * warmup_fraction))

    def on_epoch_begin(self, epoch, logs=None):
        beta = min(1.0, epoch / self.warmup_epochs)
        self.model.beta.assign(beta)
        print(f"[kl_anneal] epoch {epoch}: beta={beta:.2f}")


def build_vae_klanneal(seq_len, vocab_size, latent_dim=32, n_classes=2):
    vae = TextVAEKLAnneal(vocab_size=vocab_size, seq_len=seq_len, latent_dim=latent_dim, n_classes=n_classes)
    vae.compile(optimizer="adam")
    return vae


def train_vae_klanneal(vae, X_train, y_train, epochs=10, batch_size=64):
    return vae.fit([X_train, y_train], epochs=epochs, batch_size=batch_size,
                    callbacks=[KLAnnealCallback(total_epochs=epochs)])
