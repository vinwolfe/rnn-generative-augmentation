"""Trains and evaluates RNN readers; with no flags, builds only PRODUCTION_DEFAULTS' 2 combos."""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import RESULTS_DIR
from lib.common.metrics import evaluate_classifier
from lib.common.model_io import get_or_train
from lib.common.seed import set_global_seed
from lib.ecg.prepare import get_ecg_data
from lib.ecg.rnn import build_rnn_classifier as build_ecg_rnn
from lib.ecg.rnn import train_rnn as train_ecg_rnn
from lib.text.prepare import get_text_data
from lib.text.rnn import build_rnn_classifier as build_text_rnn
from lib.text.rnn import train_rnn as train_text_rnn

ARCHITECTURES = ["lstm", "gru", "attention"]
PROJECTIONS = ["none", "dense", "conv1d"]
RESULTS_PATH = RESULTS_DIR / "rnn_comparison.csv"

# Best confirmed combo per dataset, from a full bidirectional/projection sweep.
PRODUCTION_DEFAULTS = {
    "text": {"architecture": "attention", "bidirectional": False},
    "ecg": {"architecture": "gru", "bidirectional": True, "projection": "dense"},
}


def _model_name(arch, dataset, bidirectional, projection):
    """Suffixes bidirectional/projection variants so they never overwrite the canonical rnn_{arch}_{dataset} weights."""
    suffix = []
    if bidirectional:
        suffix.append("bidirectional")
    if projection != "none":
        suffix.append(projection)
    return f"rnn_{arch}_{dataset}" + ("_" + "_".join(suffix) if suffix else "")


def _save_merged(rows):
    """Overwrites only the (dataset, architecture, processing, projection) rows this run computed; every other row is kept as-is."""
    new_table = pd.DataFrame(rows)
    key_cols = ["dataset", "architecture", "processing", "projection"]
    if RESULTS_PATH.exists():
        # keep_default_na=False: avoids pandas turning the literal "n/a" string into NaN.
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


def compare_text_rnn(X_train, X_test, y_train, y_test, architectures=ARCHITECTURES, bidirectional=False):
    rows = []
    processing = "bidirectional" if bidirectional else "forward"
    for arch in architectures:
        t0 = time.time()
        # force=True: this script measures fresh training time, so a cache hit must not be recorded as near-zero.
        model = get_or_train(
            _model_name(arch, "text", bidirectional, "none"), build_text_rnn, train_text_rnn, X_train, y_train,
            build_kwargs={"vocab_size": 10000, "max_len": 200, "architecture": arch, "bidirectional": bidirectional},
            force=True,
        )
        train_seconds = round(time.time() - t0, 2)
        metrics = evaluate_classifier(y_test, (model.predict(X_test) >= 0.5).astype(int))
        rows.append({
            "dataset": "IMDB (text)",
            "architecture": arch,
            "processing": processing,
            "projection": "n/a",  # text already has an Embedding - see ecg/rnn.py::_apply_projection
            "params": model.count_params(),
            "train_seconds": train_seconds,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **metrics,
        })
    return rows


def compare_ecg_rnn(X_train, X_test, y_train, y_test, architectures=ARCHITECTURES, bidirectional=False,
                     projection="none"):
    rows = []
    seq_len = X_train.shape[1]
    processing = "bidirectional" if bidirectional else "forward"
    for arch in architectures:
        t0 = time.time()
        model = get_or_train(
            _model_name(arch, "ecg", bidirectional, projection), build_ecg_rnn, train_ecg_rnn, X_train, y_train,
            build_kwargs={"seq_len": seq_len, "architecture": arch, "bidirectional": bidirectional,
                          "projection": projection},
            force=True,
        )
        train_seconds = round(time.time() - t0, 2)
        metrics = evaluate_classifier(y_test, model.predict(X_test).argmax(axis=1))
        rows.append({
            "dataset": "ECG (MIT-BIH)",
            "architecture": arch,
            "processing": processing,
            "projection": projection,
            "params": model.count_params(),
            "train_seconds": train_seconds,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **metrics,
        })
    return rows


def main(architecture=None, dataset=None, bidirectional=False, projection="none"):
    """With every arg left at its default, builds only PRODUCTION_DEFAULTS' 2 combos; projection is ECG-only."""
    set_global_seed()
    if projection != "none" and dataset == "text":
        raise SystemExit("--projection only applies to --dataset ecg (text already has an Embedding projection)")

    no_flags = architecture is None and not bidirectional and projection == "none"
    rows = []
    if no_flags:
        if dataset in (None, "text"):
            X_train, X_test, y_train, y_test = get_text_data()[:4]
            text_cfg = PRODUCTION_DEFAULTS["text"]
            rows += compare_text_rnn(X_train, X_test, y_train, y_test,
                                     architectures=[text_cfg["architecture"]], bidirectional=text_cfg["bidirectional"])

        if dataset in (None, "ecg"):
            X_train_e, X_test_e, y_train_e, y_test_e = get_ecg_data()
            ecg_cfg = PRODUCTION_DEFAULTS["ecg"]
            rows += compare_ecg_rnn(X_train_e, X_test_e, y_train_e, y_test_e,
                                     architectures=[ecg_cfg["architecture"]], bidirectional=ecg_cfg["bidirectional"],
                                     projection=ecg_cfg["projection"])
    else:
        architectures = [architecture] if architecture else ARCHITECTURES

        if dataset in (None, "text"):
            X_train, X_test, y_train, y_test = get_text_data()[:4]
            rows += compare_text_rnn(X_train, X_test, y_train, y_test, architectures, bidirectional=bidirectional)

        if dataset in (None, "ecg"):
            X_train_e, X_test_e, y_train_e, y_test_e = get_ecg_data()
            rows += compare_ecg_rnn(X_train_e, X_test_e, y_train_e, y_test_e, architectures,
                                     bidirectional=bidirectional, projection=projection)

    table = _save_merged(rows)
    print(table)

    for ds in table["dataset"].unique():
        subset = table[table["dataset"] == ds]
        best = subset.loc[subset["f1"].idxmax()]
        print(f"Best RNN combo for {ds}: {best['architecture']}/{best['processing']}/{best['projection']} "
              f"(f1={best['f1']:.4f})")

    print(f"Saved: {RESULTS_PATH}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=ARCHITECTURES, default=None,
                        help="train/evaluate only this architecture (default with no flags at "
                             "all: just PRODUCTION_DEFAULTS' 2 combos; otherwise, all three)")
    parser.add_argument("--dataset", choices=["text", "ecg"], default=None,
                        help="train/evaluate only this dataset (default with no flags at all: "
                             "just PRODUCTION_DEFAULTS' 2 combos; otherwise, both)")
    parser.add_argument("--bidirectional", action="store_true",
                        help="wrap the recurrent layer(s) bidirectionally (both datasets)")
    parser.add_argument("--projection", choices=PROJECTIONS, default="none",
                        help="ECG-only input projection before the recurrent block (default: none, "
                             "the original unprojected behaviour)")
    args = parser.parse_args()
    main(architecture=args.architecture, dataset=args.dataset,
         bidirectional=args.bidirectional, projection=args.projection)
