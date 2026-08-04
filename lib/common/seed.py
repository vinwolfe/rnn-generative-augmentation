import random

import numpy as np
import tensorflow as tf


def set_global_seed(seed=42):
    """Seeds Python/NumPy/TensorFlow so reruns are far less noisy - not a hard determinism guarantee (that needs op-determinism/thread-pinning, which risks crashing on other GPUs), just a portable reduction in variance."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
