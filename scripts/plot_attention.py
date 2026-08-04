"""Generates attention heatmap figures from train_rnn.py's already-cached attention model weights."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import RESULTS_DIR
from lib.common.model_io import load_trained
from lib.text.prepare import decode_tokens, get_text_data
from lib.text.rnn import build_rnn_classifier as build_text_rnn

FIGURES_DIR = RESULTS_DIR / "figures"


def plot_text_attention():
    X_train, X_test, y_train, y_test, tokenizer = get_text_data()
    # Functional RNN classifiers are already built at construction, so no warmup_fn is needed.
    model = load_trained(
        "rnn_attention_text", build_text_rnn,
        build_kwargs={"vocab_size": 10000, "max_len": 200, "architecture": "attention"},
        hint="uv run train_rnn.py --architecture attention --dataset text",
    )

    idx = 0
    tokens = X_test[idx]
    real_len = int(np.count_nonzero(tokens))
    scores = model.attention_model.predict(tokens[None, :], verbose=0)[0]  # (heads, query, key)
    weight_per_token = scores.mean(axis=(0, 1))[:real_len]
    words = decode_tokens(tokenizer, tokens[None, :real_len])[0].split()
    pred = float(model.predict(tokens[None, :], verbose=0)[0, 0])

    top_n = min(15, len(words))
    order = np.argsort(weight_per_token)[::-1][:top_n]
    top_words = [words[i] for i in order]
    top_weights = weight_per_token[order]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(range(top_n), top_weights[::-1], color="#4C72B0")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_words[::-1])
    ax.set_xlabel("Average attention weight received")
    ax.set_title(f"IMDB attention model - top attended words\n(true label={y_test[idx]}, predicted={pred:.2f})")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "text_attention.png", dpi=150)
    plt.close(fig)


def main():
    plot_text_attention()
    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
