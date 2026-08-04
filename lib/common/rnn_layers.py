from tensorflow.keras import layers


def add_recurrent_block(x, architecture, rnn_units, bidirectional=False):
    """Shared lstm/gru/attention block used by both text/rnn.py and ecg/rnn.py; returns (pooled_output, attention_scores)."""
    def wrap(layer):
        return layers.Bidirectional(layer) if bidirectional else layer

    if architecture == "lstm":
        return wrap(layers.LSTM(rnn_units))(x), None
    elif architecture == "gru":
        return wrap(layers.GRU(rnn_units))(x), None
    elif architecture == "attention":
        x = wrap(layers.LSTM(rnn_units, return_sequences=True))(x)
        pooled, scores = layers.MultiHeadAttention(num_heads=4, key_dim=rnn_units // 4)(
            x, x, return_attention_scores=True
        )
        return layers.GlobalAveragePooling1D()(pooled), scores
    else:
        raise ValueError(f"unknown architecture: {architecture}")
