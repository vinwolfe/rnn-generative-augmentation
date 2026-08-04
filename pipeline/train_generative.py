"""Trains the dreamers, caches them, and scores each one's synthetic-sample fidelity against an already-trained reader."""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import lib.common.model_io as model_io
from config import RESULTS_DIR
from lib.common.metrics import evaluate_classifier
from lib.common.model_io import get_or_train, load_trained
from lib.common.seed import set_global_seed
from lib.ecg.gan import build_gan as build_ecg_gan
from lib.ecg.gan import generate_synthetic_samples as ecg_gan_samples
from lib.ecg.gan import train_gan as train_ecg_gan
from lib.ecg.generative import build_vae as build_ecg_vae
from lib.ecg.generative import generate_synthetic_samples as ecg_vae_samples
from lib.ecg.generative import train_vae as train_ecg_vae
from lib.ecg.prepare import get_ecg_data
from lib.ecg.rnn import build_rnn_classifier as build_ecg_rnn
from lib.text.gan import build_gan as build_text_gan
from lib.text.gan import generate_synthetic_samples as text_gan_samples
from lib.text.gan import train_gan as train_text_gan
from lib.text.generative import build_vae as build_text_vae
from lib.text.generative import generate_synthetic_samples as text_vae_samples
from lib.text.generative import train_vae as train_text_vae
from lib.text.generative_autoregressive import build_vae_autoregressive
from lib.text.generative_autoregressive import generate_synthetic_samples as text_vae_ar_samples
from lib.text.generative_autoregressive import train_vae_autoregressive
from lib.text.generative_klanneal import build_vae_klanneal, train_vae_klanneal
from lib.text.prepare import decode_tokens, get_text_data
from lib.text.rnn import build_rnn_classifier as build_text_rnn
from pipeline.train_rnn import PRODUCTION_DEFAULTS
from pipeline.train_rnn import _model_name as _reader_model_name

GENERATORS = ["vae", "gan", "vae_autoregressive", "vae_klanneal"]
DATASETS = ["text", "ecg"]
TEXT_ONLY_GENERATORS = {"vae_autoregressive", "vae_klanneal"}

# Highest fidelity accuracy in generative_comparison.csv's 6-combo sweep: vae_autoregressive/text (0.632) and vae/ecg (0.836).
GENERATIVE_DEFAULTS = {"text": "vae_autoregressive", "ecg": "vae"}

RESULTS_PATH = RESULTS_DIR / "generative_comparison.csv"
ASSETS_DIR = RESULTS_DIR / "generative"
_DATASET_LABELS = {"text": "IMDB (text)", "ecg": "ECG (MIT-BIH)"}

def _judge_config(dataset, build_fn, extra_build_kwargs=None):
    """Derives the judge's name/build_kwargs from train_rnn.py's actual PRODUCTION_DEFAULTS, so a change there can't silently leave this judging a stale model."""
    cfg = PRODUCTION_DEFAULTS[dataset]
    bidirectional = cfg.get("bidirectional", False)
    projection = cfg.get("projection", "none")
    build_kwargs = {"architecture": cfg["architecture"], "bidirectional": bidirectional, **(extra_build_kwargs or {})}
    if dataset == "ecg":
        build_kwargs["projection"] = projection
    return {"name": _reader_model_name(cfg["architecture"], dataset, bidirectional, projection),
            "build_fn": build_fn, "build_kwargs": build_kwargs}


# The judge for each dataset is train_rnn.py's PRODUCTION_DEFAULTS reader, loaded read-only.
_JUDGE = {
    "text": _judge_config("text", build_text_rnn, {"vocab_size": 10000, "max_len": 200}),
    "ecg": _judge_config("ecg", build_ecg_rnn),
}

_BUILDERS = {
    ("vae", "text"): (build_text_vae, train_text_vae, text_vae_samples, {"seq_len": 200, "vocab_size": 10000}),
    ("gan", "text"): (build_text_gan, train_text_gan, text_gan_samples, {"seq_len": 200, "vocab_size": 10000}),
    ("vae_autoregressive", "text"): (build_vae_autoregressive, train_vae_autoregressive, text_vae_ar_samples,
                                      {"seq_len": 200, "vocab_size": 10000}),
    ("vae_klanneal", "text"): (build_vae_klanneal, train_vae_klanneal, text_vae_samples,
                                {"seq_len": 200, "vocab_size": 10000}),
    ("vae", "ecg"): (build_ecg_vae, train_ecg_vae, ecg_vae_samples, None),  # seq_len filled in at call time
    ("gan", "ecg"): (build_ecg_gan, train_ecg_gan, ecg_gan_samples, None),
}


def _save_merged(rows):
    """Same merge-on-save pattern as train_rnn.py's _save_merged: only replaces the (dataset, generator) rows this run computed."""
    new_table = pd.DataFrame(rows)
    key_cols = ["dataset", "generator"]
    if RESULTS_PATH.exists():
        existing = pd.read_csv(RESULTS_PATH, keep_default_na=False)
        new_keys = set(map(tuple, new_table[key_cols].values.tolist()))
        existing = existing[~existing[key_cols].apply(tuple, axis=1).isin(new_keys)]
        merged = pd.concat([existing, new_table], ignore_index=True)
    else:
        merged = new_table
    merged = merged.sort_values(key_cols).reset_index(drop=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(RESULTS_PATH, index=False)
    return merged


def _judge_synthetic(dataset, samples_fn, model, seq_len=None, n_samples=500):
    """Scores synthetic-label fidelity against train_rnn.py's already-trained default reader for this dataset."""
    judge_cfg = _JUDGE[dataset]
    build_kwargs = dict(judge_cfg["build_kwargs"])
    if dataset == "ecg":
        build_kwargs["seq_len"] = seq_len
    judge = load_trained(judge_cfg["name"], judge_cfg["build_fn"], build_kwargs=build_kwargs,
                          hint="uv run train_rnn.py")

    if dataset == "text":
        synth_X, synth_y = samples_fn(model, n_samples=n_samples)
        preds = (judge.predict(synth_X, verbose=0) >= 0.5).astype(int).reshape(-1)
    else:
        synth_X, synth_y = samples_fn(model, n_samples=n_samples, label=None)
        preds = judge.predict(synth_X, verbose=0).argmax(axis=1)

    return evaluate_classifier(synth_y, preds)


def _write_text_artifact(samples_fn, model, tokenizer, path):
    synth_X, synth_y = samples_fn(model, n_samples=5)
    reviews = decode_tokens(tokenizer, synth_X)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "review"])
        for label, review in zip(synth_y, reviews):
            writer.writerow([label, review])


def _write_ecg_artifact(generator, samples_fn, model, path):
    synth_X, synth_y = samples_fn(model, n_samples=5, label=None)
    fig, axes = plt.subplots(1, 5, figsize=(15, 2.5), sharey=True)
    for i, ax in enumerate(axes):
        ax.plot(synth_X[i], color="black", linewidth=1)
        ax.set_title(f"class {synth_y[i]}")
    fig.suptitle(f"{generator.upper()} synthetic ECG waveforms")
    fig.tight_layout()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_one(generator, dataset, train_kwargs=None, force=False):
    if dataset == "ecg" and generator in TEXT_ONLY_GENERATORS:
        raise SystemExit(f"--generator {generator} is text-only (no distinct ECG architecture)")

    if dataset == "text":
        X_train, X_test, y_train, y_test, tokenizer = get_text_data()
        build_fn, train_fn, samples_fn, build_kwargs = _BUILDERS[(generator, "text")]
    else:
        X_train, X_test, y_train, y_test = get_ecg_data()
        build_fn, train_fn, samples_fn, _ = _BUILDERS[(generator, "ecg")]
        build_kwargs = {"seq_len": X_train.shape[1]}

    name = f"{generator}_{dataset}"
    # Skip-if-cached (text_gan alone takes ~70min): check cache before get_or_train so a hit is recorded as "cached", not near-zero.
    was_cached = (model_io.MODELS_DIR / f"{name}.weights.h5").exists()
    t0 = time.time()
    # Cache keys don't encode hyperparameters, so a latent_dim/epochs tweak needs --force or it silently reloads old weights.
    model = get_or_train(name, build_fn, train_fn, X_train, y_train,
                          build_kwargs=build_kwargs, train_kwargs=train_kwargs, force=force)
    train_seconds = "cached" if (was_cached and not force) else round(time.time() - t0, 2)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if dataset == "text":
        _write_text_artifact(samples_fn, model, tokenizer, ASSETS_DIR / f"{generator}_text.csv")
        metrics = _judge_synthetic("text", samples_fn, model)
    else:
        _write_ecg_artifact(generator, samples_fn, model, ASSETS_DIR / f"{generator}_ecg.png")
        metrics = _judge_synthetic("ecg", samples_fn, model, seq_len=X_train.shape[1])

    row = {
        "dataset": _DATASET_LABELS[dataset],
        "generator": generator,
        "train_seconds": train_seconds,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **metrics,
    }
    _save_merged([row])
    return model


def main(generator=None, dataset=None, force=False):
    set_global_seed()
    if generator in TEXT_ONLY_GENERATORS and dataset == "ecg":
        raise SystemExit(f"--generator {generator} is text-only (no distinct ECG architecture)")

    no_flags = generator is None
    if no_flags:
        for d, g in GENERATIVE_DEFAULTS.items():
            if dataset in (None, d):
                train_one(g, d, force=force)
    else:
        generators = [generator] if generator else GENERATORS
        datasets = [dataset] if dataset else DATASETS
        for g in generators:
            for d in datasets:
                if d == "ecg" and g in TEXT_ONLY_GENERATORS:
                    continue  # silently skip in an all-combos run
                train_one(g, d, force=force)

    if RESULTS_PATH.exists():
        table = pd.read_csv(RESULTS_PATH, keep_default_na=False)
        print(table)
        print(f"Saved: {RESULTS_PATH}")
        print(f"Assets: {ASSETS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", choices=GENERATORS, default=None,
                        help="train only this generator (default with no flags at all: just "
                             "GENERATIVE_DEFAULTS' 2 combos; otherwise, all four). "
                             "vae_autoregressive/vae_klanneal are text-only")
    parser.add_argument("--dataset", choices=DATASETS, default=None,
                        help="train only this dataset (default with no flags at all: just "
                             "GENERATIVE_DEFAULTS' 2 combos; otherwise, both)")
    parser.add_argument("--force", action="store_true",
                        help="retrain even if cached weights exist (cache keys don't encode "
                             "hyperparameters, so a latent_dim/epochs change needs this to take effect)")
    args = parser.parse_args()
    main(generator=args.generator, dataset=args.dataset, force=args.force)
