import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, models

from lib.common.rnn_layers import add_recurrent_block
from lib.common.splits import split_train_test


def _apply_projection(x, projection, rnn_units):
    """Dense/Conv1D give the raw waveform a richer per-step representation, playing the role text's Embedding plays."""
    if projection == "none":
        return x
    elif projection == "dense":
        return layers.Dense(rnn_units)(x)
    elif projection == "conv1d":
        return layers.Conv1D(rnn_units, kernel_size=5, padding="same")(x)
    else:
        raise ValueError(f"unknown projection: {projection}")


def build_rnn_classifier(seq_len, n_classes=5, rnn_units=64, architecture="lstm", bidirectional=False,
                          projection="none"):
    """Heartbeat classifier. architecture: "lstm", "gru", or "attention" (LSTM + self-attention pooling)."""
    inputs = layers.Input(shape=(seq_len,))
    x = layers.Reshape((seq_len, 1))(inputs)
    x = _apply_projection(x, projection, rnn_units)
    x, attention_scores = add_recurrent_block(x, architecture, rnn_units, bidirectional=bidirectional)

    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    if attention_scores is not None:
        # Shares the same trained layers as `model` - call after training for attention heatmap weights.
        model.attention_model = models.Model(inputs, attention_scores)

    return model


def train_rnn(model, X_train, y_train, epochs=10, batch_size=128, validation_split=0.1, validation_data=None,
              class_weight=None):
    """Weights the loss per class and stratified-splits validation, unless already given (augment_rnn.py passes both computed from its real-only split, so neither is diluted by synthetic rows)."""
    if validation_data is None:
        X_train, X_val, y_train, y_val = split_train_test(X_train, y_train, test_size=validation_split)
        validation_data = (X_val, y_val)

    if class_weight is None:
        classes = np.unique(y_train)
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
        class_weight = dict(zip(classes.tolist(), weights.tolist()))

    early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    return model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        class_weight=class_weight,
        callbacks=[early_stop],
    )
