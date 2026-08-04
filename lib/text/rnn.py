from tensorflow.keras import callbacks, layers, models

from lib.common.rnn_layers import add_recurrent_block
from lib.common.splits import split_train_test


def build_rnn_classifier(vocab_size, max_len, embedding_dim=128, rnn_units=64, architecture="lstm",
                          bidirectional=False):
    """Sentiment classifier. architecture: "lstm", "gru", or "attention" (LSTM + self-attention pooling)."""
    inputs = layers.Input(shape=(max_len,))
    x = layers.Embedding(vocab_size, embedding_dim)(inputs)
    x, attention_scores = add_recurrent_block(x, architecture, rnn_units, bidirectional=bidirectional)

    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    if attention_scores is not None:
        # Shares the same trained layers as `model` - call after training for attention heatmap weights.
        model.attention_model = models.Model(inputs, attention_scores)

    return model


def train_rnn(model, X_train, y_train, epochs=5, batch_size=64, validation_split=0.1, validation_data=None):
    """Stratified-splits validation (see ecg/rnn.py's train_rnn for why), unless validation_data is already given (augment_rnn.py's real-only split)."""
    if validation_data is None:
        X_train, X_val, y_train, y_val = split_train_test(X_train, y_train, test_size=validation_split)
        validation_data = (X_val, y_val)
    early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    return model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        callbacks=[early_stop],
    )
