"""Loads a trained dreamer, augments a reader's training data with its synthetic samples, and records a baseline-vs-augmented comparison row."""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from config import RESULTS_DIR
from lib.common.generation import generate_to_balance
from lib.common.metrics import evaluate_classifier
from lib.common.model_io import MODELS_DIR, get_or_train, load_trained
from lib.common.seed import set_global_seed
from lib.common.splits import split_train_test
from lib.ecg.gan import build_gan as build_ecg_gan
from lib.ecg.gan import generate_synthetic_samples as ecg_gan_samples
from lib.ecg.gan import train_gan as train_ecg_gan
from lib.ecg.generative import build_vae as build_ecg_vae
from lib.ecg.generative import generate_synthetic_samples as ecg_vae_samples
from lib.ecg.generative import train_vae as train_ecg_vae
from lib.ecg.prepare import get_ecg_data
from lib.ecg.rnn import build_rnn_classifier as build_ecg_rnn
from lib.ecg.rnn import train_rnn as train_ecg_rnn
from lib.text.gan import build_gan as build_text_gan
from lib.text.gan import generate_synthetic_samples as text_gan_samples
from lib.text.gan import train_gan as train_text_gan
from lib.text.generative import build_vae as build_text_vae
from lib.text.generative import generate_synthetic_samples as text_vae_samples
from lib.text.generative import train_vae as train_text_vae
from lib.text.generative_autoregressive import build_vae_autoregressive as build_text_vae_ar
from lib.text.generative_autoregressive import generate_synthetic_samples as text_vae_ar_samples
from lib.text.generative_autoregressive import train_vae_autoregressive as train_text_vae_ar
from lib.text.prepare import get_text_data
from lib.text.rnn import build_rnn_classifier as build_text_rnn
from lib.text.rnn import train_rnn as train_text_rnn
from pipeline import train_rnn
from pipeline.train_generative import GENERATIVE_DEFAULTS
from pipeline.train_rnn import PRODUCTION_DEFAULTS, PROJECTIONS

READERS = ["lstm", "gru", "attention"]
DREAMERS = ["vae", "gan", "vae_autoregressive"]
HINT = "uv run train_generative.py"

RESULTS_PATH = RESULTS_DIR / "augment_comparison.csv"
_TEXT_LABEL = "IMDB (text)"
_ECG_LABEL = "ECG (MIT-BIH)"
_METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1"]


def _model_name(reader, dreamer, dataset, bidirectional, projection):
    """Suffixes bidirectional/projection variants so they never overwrite the canonical augment_{reader}_{dreamer}_{dataset} weights."""
    suffix = []
    if bidirectional:
        suffix.append("bidirectional")
    if projection != "none":
        suffix.append(projection)
    base = f"augment_{reader}_{dreamer}_{dataset}"
    return base + ("_" + "_".join(suffix) if suffix else "")


def _lookup_baseline(dataset_label, reader, processing, projection):
    """Reads the matching already-computed row straight out of train_rnn.py's rnn_comparison.csv, never re-evaluates that model."""
    path = train_rnn.RESULTS_PATH
    hint = f"uv run train_rnn.py --architecture {reader}"
    if processing == "bidirectional":
        hint += " --bidirectional"
    if projection not in ("none", "n/a"):
        hint += f" --projection {projection}"
    hint += f" --dataset {'text' if dataset_label == _TEXT_LABEL else 'ecg'}"

    if not path.exists():
        raise SystemExit(f"[augment_rnn] no baseline results found at {path}. Run: {hint}")

    table = pd.read_csv(path, keep_default_na=False)
    match = table[(table["dataset"] == dataset_label) & (table["architecture"] == reader) &
                  (table["processing"] == processing) & (table["projection"] == projection)]
    if match.empty:
        raise SystemExit(f"[augment_rnn] no baseline row for {dataset_label}/{reader}/"
                          f"{processing}/{projection} in {path}. Run: {hint}")
    return match.iloc[0]


def _save_merged(rows):
    """Same merge-on-save pattern as train_rnn.py's/train_generative.py's _save_merged."""
    new_table = pd.DataFrame(rows)
    key_cols = ["dataset", "reader", "dreamer", "processing", "projection"]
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


def _record_comparison(dataset_label, reader, dreamer, bidirectional, projection,
                        augmented_metrics, train_seconds):
    processing = "bidirectional" if bidirectional else "forward"
    baseline_projection = "n/a" if dataset_label == _TEXT_LABEL else projection
    baseline = _lookup_baseline(dataset_label, reader, processing, baseline_projection)

    row = {
        "dataset": dataset_label,
        "reader": reader,
        "dreamer": dreamer,
        "processing": processing,
        "projection": projection if dataset_label == _ECG_LABEL else "n/a",
        "train_seconds": train_seconds,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    for metric in _METRICS:
        row[f"baseline_{metric}"] = baseline[metric]
        row[f"augmented_{metric}"] = augmented_metrics[metric]
        row[f"delta_{metric}"] = augmented_metrics[metric] - baseline[metric]
    return _save_merged([row])

# text-side fns per dreamer.
_TEXT_FNS = {
    "vae": (build_text_vae, train_text_vae, text_vae_samples),
    "gan": (build_text_gan, train_text_gan, text_gan_samples),
    "vae_autoregressive": (build_text_vae_ar, train_text_vae_ar, text_vae_ar_samples),
}


def augment_text(reader, dreamer, X_train, y_train, X_test=None, y_test=None, bidirectional=False,
                  train_kwargs=None, force=False):
    build_fn, train_fn, samples_fn = _TEXT_FNS[dreamer]

    model = load_trained(f"{dreamer}_text", build_fn, build_kwargs={"seq_len": 200, "vocab_size": 10000},
                          warmup_fn=train_fn, warmup_X=X_train, warmup_y=y_train, hint=HINT)

    # Held out BEFORE synthetic data is added, so validation stays 100% real, matching the baseline reader.
    X_fit, X_val, y_fit, y_val = split_train_test(X_train, y_train, test_size=0.1)
    synth_X, synth_y = samples_fn(model, n_samples=len(X_fit))

    name = _model_name(reader, dreamer, "text", bidirectional, "none")
    was_cached = (MODELS_DIR / f"{name}.weights.h5").exists()
    t0 = time.time()
    reader_model = get_or_train(
        name, build_text_rnn, train_text_rnn,
        np.concatenate([X_fit, synth_X]), np.concatenate([y_fit, synth_y]),
        build_kwargs={"vocab_size": 10000, "max_len": 200, "architecture": reader, "bidirectional": bidirectional},
        train_kwargs={**(train_kwargs or {}), "validation_data": (X_val, y_val)},
        force=force,
    )
    train_seconds = "cached" if (was_cached and not force) else round(time.time() - t0, 2)

    if X_test is not None:
        metrics = evaluate_classifier(y_test, (reader_model.predict(X_test) >= 0.5).astype(int))
        _record_comparison(_TEXT_LABEL, reader, dreamer, bidirectional, "none", metrics, train_seconds)
    return reader_model


def augment_ecg(reader, dreamer, X_train, y_train, X_test=None, y_test=None, bidirectional=False,
                 projection="none", train_kwargs=None, force=False):
    seq_len = X_train.shape[1]
    # vae_autoregressive has no distinct ECG architecture - load the real vae_ecg weights under their real name.
    load_name = "vae" if dreamer == "vae_autoregressive" else dreamer
    build_fn = build_ecg_gan if dreamer == "gan" else build_ecg_vae
    train_fn = train_ecg_gan if dreamer == "gan" else train_ecg_vae
    samples_fn = ecg_gan_samples if dreamer == "gan" else ecg_vae_samples

    model = load_trained(f"{load_name}_ecg", build_fn, build_kwargs={"seq_len": seq_len},
                          warmup_fn=train_fn, warmup_X=X_train, warmup_y=y_train, hint=HINT)

    # Held out BEFORE synthetic data is added, so validation stays 100% real, matching the baseline reader.
    X_fit, X_val, y_fit, y_val = split_train_test(X_train, y_train, test_size=0.1)
    # Computed on the real-only split too, so class reweighting reflects the actual imbalance, not the
    # partly-synthetic, more-balanced set below - otherwise augmentation and reweighting-strength both
    # change at once, and the baseline vs. augmented comparison stops isolating augmentation alone.
    fit_classes = np.unique(y_fit)
    fit_weights = compute_class_weight(class_weight="balanced", classes=fit_classes, y=y_fit)
    real_class_weight = dict(zip(fit_classes.tolist(), fit_weights.tolist()))
    # Targets the real per-class deficit, not an even split. n_classes=5: MIT-BIH's fixed diagnostic class count.
    synth_X, synth_y = generate_to_balance(
        lambda n, cls: samples_fn(model, n, label=cls), y_fit, feature_dim=seq_len, n_classes=5)

    name = _model_name(reader, dreamer, "ecg", bidirectional, projection)
    was_cached = (MODELS_DIR / f"{name}.weights.h5").exists()
    t0 = time.time()
    reader_model = get_or_train(
        name, build_ecg_rnn, train_ecg_rnn,
        np.concatenate([X_fit, synth_X]), np.concatenate([y_fit, synth_y]),
        build_kwargs={"seq_len": seq_len, "architecture": reader, "bidirectional": bidirectional,
                      "projection": projection},
        train_kwargs={**(train_kwargs or {}), "validation_data": (X_val, y_val), "class_weight": real_class_weight},
        force=force,
    )
    train_seconds = "cached" if (was_cached and not force) else round(time.time() - t0, 2)

    if X_test is not None:
        metrics = evaluate_classifier(y_test, reader_model.predict(X_test).argmax(axis=1))
        _record_comparison(_ECG_LABEL, reader, dreamer, bidirectional, projection, metrics, train_seconds)
    return reader_model


def main(reader=None, dreamer=None, dataset=None, bidirectional=False, projection="none", force=False):
    """reader/dreamer: None to use each dataset's actual best pick (PRODUCTION_DEFAULTS + GENERATIVE_DEFAULTS)."""
    set_global_seed()
    if projection != "none" and dataset == "text":
        raise SystemExit("--projection only applies to --dataset ecg (text already has an Embedding projection)")

    no_flags = reader is None and dreamer is None and not bidirectional and projection == "none"

    if no_flags:
        if dataset in (None, "text"):
            X_train, X_test, y_train, y_test, tokenizer = get_text_data()
            text_cfg = PRODUCTION_DEFAULTS["text"]
            augment_text(text_cfg["architecture"], GENERATIVE_DEFAULTS["text"], X_train, y_train,
                          X_test, y_test, bidirectional=text_cfg["bidirectional"], force=force)
        if dataset in (None, "ecg"):
            Xe_train, Xe_test, ye_train, ye_test = get_ecg_data()
            ecg_cfg = PRODUCTION_DEFAULTS["ecg"]
            augment_ecg(ecg_cfg["architecture"], GENERATIVE_DEFAULTS["ecg"], Xe_train, ye_train,
                        Xe_test, ye_test, bidirectional=ecg_cfg["bidirectional"], projection=ecg_cfg["projection"],
                        force=force)
    else:
        reader = reader or "lstm"
        dreamer = dreamer or "vae"
        if dataset in (None, "text"):
            X_train, X_test, y_train, y_test, tokenizer = get_text_data()
            augment_text(reader, dreamer, X_train, y_train, X_test, y_test, bidirectional=bidirectional, force=force)
        if dataset in (None, "ecg"):
            Xe_train, Xe_test, ye_train, ye_test = get_ecg_data()
            augment_ecg(reader, dreamer, Xe_train, ye_train, Xe_test, ye_test,
                        bidirectional=bidirectional, projection=projection, force=force)

    if RESULTS_PATH.exists():
        print(pd.read_csv(RESULTS_PATH, keep_default_na=False))
        print(f"Saved: {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", choices=READERS, default=None,
                        help="build this reader (default: None, meaning PRODUCTION_DEFAULTS' "
                             "per-dataset pick - attention/forward for text, gru/bidirectional/dense for ecg)")
    parser.add_argument("--dreamer", choices=DREAMERS, default=None,
                        help="use this dreamer (default: None, meaning GENERATIVE_DEFAULTS' "
                             "per-dataset pick - vae_autoregressive for text, vae for ecg)")
    parser.add_argument("--dataset", choices=["text", "ecg"], default=None,
                        help="augment/evaluate only this dataset (default: None, meaning both - "
                             "also skips loading the other dataset's data entirely)")
    parser.add_argument("--bidirectional", action="store_true",
                        help="wrap the reader's recurrent layer(s) bidirectionally (both datasets; "
                             "only applied when --reader is also given)")
    parser.add_argument("--projection", choices=PROJECTIONS, default="none",
                        help="ECG-only input projection before the recurrent block (only applied "
                             "when --reader is also given)")
    parser.add_argument("--force", action="store_true",
                        help="retrain the augmented reader even if cached weights exist (needed once "
                             "to bust any weights cached before the validation-split fix)")
    args = parser.parse_args()
    main(reader=args.reader, dreamer=args.dreamer, dataset=args.dataset,
         bidirectional=args.bidirectional, projection=args.projection, force=args.force)
