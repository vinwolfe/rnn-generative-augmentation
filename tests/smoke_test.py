"""Fast, rerunnable smoke test across every module in the pipeline: checks wiring, not model quality. Run: uv run tests/smoke_test.py"""
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import lib.common.model_io as model_io

# Isolate the smoke test's model cache from the real models/ directory.
model_io.MODELS_DIR = Path(tempfile.mkdtemp(prefix="smoke_test_models_"))

from lib.ecg.prepare import get_ecg_data
from lib.text.prepare import get_text_data

_text_data = None
_ecg_data = None


def text_data():
    global _text_data
    if _text_data is None:
        _text_data = get_text_data()
    X_train, X_test, y_train, y_test, tok = _text_data
    return X_train[:200], X_test[:50], y_train[:200], y_test[:50], tok


def _sample_per_class(X, y, n_per_class, seed=42):
    """A fixed count per class, not a proportional sample, so every class stays represented despite the real ~113:1 imbalance."""
    rng = np.random.RandomState(seed)
    idx = np.concatenate([
        rng.choice(np.flatnonzero(y == c), size=min(n_per_class, (y == c).sum()), replace=False)
        for c in np.unique(y)
    ])
    rng.shuffle(idx)
    return X[idx], y[idx]


def ecg_data():
    global _ecg_data
    if _ecg_data is None:
        _ecg_data = get_ecg_data()
    X_train, X_test, y_train, y_test = _ecg_data
    # A naive head-slice (X_train[:200]) is 100% class 0 - mitbih_train.csv is sorted by class.
    X_train_small, y_train_small = _sample_per_class(X_train, y_train, n_per_class=40)
    X_test_small, y_test_small = _sample_per_class(X_test, y_test, n_per_class=10)
    return X_train_small, X_test_small, y_train_small, y_test_small


def test_text_prepare():
    X_train, X_test, y_train, y_test, tok = text_data()
    assert X_train.shape[1] == 200
    assert set(np.unique(y_train)).issubset({0, 1})


def test_ecg_prepare():
    X_train, X_test, y_train, y_test = ecg_data()
    assert X_train.shape[1] == 187
    assert set(np.unique(y_train)).issubset({0, 1, 2, 3, 4})
    # Must be a genuine multi-class sample, not an artifact of mitbih_train.csv's class-sorted row order.
    assert len(np.unique(y_train)) > 1


def test_text_rnn_architectures():
    from lib.text.rnn import build_rnn_classifier, train_rnn

    X_train, X_test, y_train, y_test, tok = text_data()
    for arch in ["lstm", "gru", "attention"]:
        model = build_rnn_classifier(vocab_size=10000, max_len=200, architecture=arch)
        train_rnn(model, X_train, y_train, epochs=1, batch_size=32)
        preds = model.predict(X_test, verbose=0)
        assert preds.shape == (len(X_test), 1), arch


def test_ecg_rnn_architectures():
    from lib.ecg.rnn import build_rnn_classifier, train_rnn

    X_train, X_test, y_train, y_test = ecg_data()
    for arch in ["lstm", "gru", "attention"]:
        model = build_rnn_classifier(seq_len=X_train.shape[1], architecture=arch)
        train_rnn(model, X_train, y_train, epochs=1, batch_size=32)
        preds = model.predict(X_test, verbose=0)
        assert preds.shape == (len(X_test), 5), arch


def test_text_vae():
    from lib.text.generative import build_vae, generate_synthetic_samples, train_vae

    X_train, X_test, y_train, y_test, tok = text_data()
    vae = build_vae(seq_len=200, vocab_size=10000)
    train_vae(vae, X_train, y_train, epochs=1, batch_size=32)
    synth_X, synth_y = generate_synthetic_samples(vae, n_samples=10)
    assert synth_X.shape == (10, 200)
    assert synth_y.shape == (10,)


def test_ecg_vae():
    from lib.ecg.generative import build_vae, generate_synthetic_samples, train_vae

    X_train, X_test, y_train, y_test = ecg_data()
    vae = build_vae(seq_len=X_train.shape[1])
    train_vae(vae, X_train, y_train, epochs=1, batch_size=32)
    synth_X, synth_y = generate_synthetic_samples(vae, n_samples=10, label=None)
    assert synth_X.shape == (10, X_train.shape[1])
    synth_X2, synth_y2 = generate_synthetic_samples(vae, n_samples=5, label=3)
    assert (synth_y2 == 3).all()


def test_text_gan():
    from lib.text.gan import build_gan, generate_synthetic_samples, train_gan

    X_train, X_test, y_train, y_test, tok = text_data()
    gan = build_gan(seq_len=200, vocab_size=10000)
    train_gan(gan, X_train, y_train, epochs=1, batch_size=32)
    synth_X, synth_y = generate_synthetic_samples(gan, n_samples=10)
    assert synth_X.shape == (10, 200)


def test_ecg_gan():
    from lib.ecg.gan import build_gan, generate_synthetic_samples, train_gan

    X_train, X_test, y_train, y_test = ecg_data()
    gan = build_gan(seq_len=X_train.shape[1])
    train_gan(gan, X_train, y_train, epochs=1, batch_size=32)
    synth_X, synth_y = generate_synthetic_samples(gan, n_samples=10, label=None)
    assert synth_X.shape == (10, X_train.shape[1])


def test_train_rnn():
    from pipeline import train_rnn

    X_train, X_test, y_train, y_test, tok = text_data()
    rows = train_rnn.compare_text_rnn(X_train, X_test, y_train, y_test)
    assert len(rows) == 3 and "params" in rows[0] and "train_seconds" in rows[0] and "timestamp" in rows[0]

    Xe_train, Xe_test, ye_train, ye_test = ecg_data()
    ecg_rows = train_rnn.compare_ecg_rnn(Xe_train, Xe_test, ye_train, ye_test)
    assert len(ecg_rows) == 3

    # _save_merged: a filtered re-run must overwrite only its own rows, leaving the rest untouched.
    with tempfile.TemporaryDirectory(prefix="smoke_rnn_comparison_") as tmp:
        train_rnn.RESULTS_PATH = Path(tmp) / "rnn_comparison.csv"
        full = train_rnn._save_merged(rows + ecg_rows)
        assert len(full) == 6

        updated_lstm_row = dict(rows[0])
        updated_lstm_row["accuracy"] = -1.0
        merged = train_rnn._save_merged([updated_lstm_row])
        assert len(merged) == 6
        lstm_text = merged[(merged.dataset == "IMDB (text)") & (merged.architecture == "lstm")].iloc[0]
        assert lstm_text["accuracy"] == -1.0
        other_row = merged[(merged.dataset == "IMDB (text)") & (merged.architecture == rows[1]["architecture"])].iloc[0]
        assert other_row["accuracy"] == rows[1]["accuracy"]


def test_train_rnn_defaults():
    """No flags at all -> exactly PRODUCTION_DEFAULTS' 2 combos, not the full 3-architecture grid."""
    from pipeline import train_rnn

    train_rnn.get_text_data = text_data
    train_rnn.get_ecg_data = ecg_data
    with tempfile.TemporaryDirectory(prefix="smoke_train_rnn_defaults_") as tmp:
        train_rnn.RESULTS_PATH = Path(tmp) / "rnn_comparison.csv"
        table = train_rnn.main()
        assert len(table) == 2

        text_row = table[table.dataset == "IMDB (text)"].iloc[0]
        assert text_row["architecture"] == "attention" and text_row["processing"] == "forward"

        ecg_row = table[table.dataset == "ECG (MIT-BIH)"].iloc[0]
        assert ecg_row["architecture"] == "gru" and ecg_row["processing"] == "bidirectional"
        assert ecg_row["projection"] == "dense"


def test_train_generative():
    from pipeline import train_generative as tg
    from pipeline import train_rnn

    # train_one()'s fidelity scoring needs these judge classifiers already cached under their real names.
    X_train, X_test, y_train, y_test, tok = text_data()
    train_rnn.compare_text_rnn(X_train, X_test, y_train, y_test, architectures=["attention"])
    Xe_train, Xe_test, ye_train, ye_test = ecg_data()
    train_rnn.compare_ecg_rnn(Xe_train, Xe_test, ye_train, ye_test, architectures=["gru"],
                               bidirectional=True, projection="dense")

    tg.get_text_data = text_data
    tg.get_ecg_data = ecg_data
    with tempfile.TemporaryDirectory(prefix="smoke_generative_comparison_") as tmp:
        tg.RESULTS_PATH = Path(tmp) / "generative_comparison.csv"
        tg.ASSETS_DIR = Path(tmp) / "generative"

        for generator in ["vae", "gan"]:
            for dataset in ["text", "ecg"]:
                model = tg.train_one(generator, dataset, train_kwargs={"epochs": 1, "batch_size": 32})
                assert model.built

        # vae_autoregressive/vae_klanneal are text-only - ecg must raise, not silently no-op.
        for generator in ["vae_autoregressive", "vae_klanneal"]:
            model = tg.train_one(generator, "text", train_kwargs={"epochs": 1, "batch_size": 32})
            assert model.built
            try:
                tg.train_one(generator, "ecg", train_kwargs={"epochs": 1, "batch_size": 32})
                assert False, f"{generator} on ecg should have raised"
            except SystemExit:
                pass

        table = pd.read_csv(tg.RESULTS_PATH, keep_default_na=False)
        assert len(table) == 6 and "macro_f1" in table.columns
        assert (tg.ASSETS_DIR / "vae_text.csv").exists()
        assert (tg.ASSETS_DIR / "vae_ecg.png").exists()
        assert (tg.ASSETS_DIR / "vae_klanneal_text.csv").exists()


def test_train_generative_defaults():
    """No flags at all -> exactly GENERATIVE_DEFAULTS' 2 combos; stubs train_one to check only routing, not a real training run."""
    from pipeline import train_generative as tg

    calls = []
    original_train_one = tg.train_one
    tg.train_one = lambda generator, dataset, train_kwargs=None, force=False: calls.append((generator, dataset))
    try:
        tg.main()
    finally:
        tg.train_one = original_train_one

    assert set(calls) == {("vae_autoregressive", "text"), ("vae", "ecg")}, calls


def test_augment_rnn():
    from pipeline import augment_rnn
    from pipeline import train_rnn

    X_train, X_test, y_train, y_test, tok = text_data()
    Xe_train, Xe_test, ye_train, ye_test = ecg_data()

    with tempfile.TemporaryDirectory(prefix="smoke_rnn_comparison_for_augment_") as tmp:
        # Populate the (lstm, forward, none) baseline row for both datasets first, isolated from the real file.
        train_rnn.RESULTS_PATH = Path(tmp) / "rnn_comparison.csv"
        text_rows = train_rnn.compare_text_rnn(X_train, X_test, y_train, y_test, architectures=["lstm"])
        ecg_rows = train_rnn.compare_ecg_rnn(Xe_train, Xe_test, ye_train, ye_test, architectures=["lstm"])
        train_rnn._save_merged(text_rows + ecg_rows)

        with tempfile.TemporaryDirectory(prefix="smoke_augment_comparison_") as tmp2:
            augment_rnn.RESULTS_PATH = Path(tmp2) / "augment_comparison.csv"

            m1 = augment_rnn.augment_text("lstm", "vae", X_train, y_train, X_test, y_test,
                                           train_kwargs={"epochs": 1, "batch_size": 32})
            assert m1.built

            m2 = augment_rnn.augment_ecg("lstm", "vae", Xe_train, ye_train, Xe_test, ye_test,
                                          train_kwargs={"epochs": 1, "batch_size": 32})
            assert m2.built

            # vae_autoregressive's ECG branch must load the real vae_ecg weights, not create a separately-named file.
            before = set(model_io.MODELS_DIR.glob("*.weights.h5"))
            m3 = augment_rnn.augment_ecg("lstm", "vae_autoregressive", Xe_train, ye_train, Xe_test, ye_test,
                                          train_kwargs={"epochs": 1, "batch_size": 32})
            assert m3.built
            after = set(model_io.MODELS_DIR.glob("*.weights.h5"))
            new_files = {f.name for f in after - before}
            assert new_files == {"augment_lstm_vae_autoregressive_ecg.weights.h5"}, new_files

            table = pd.read_csv(augment_rnn.RESULTS_PATH, keep_default_na=False)
            assert len(table) == 3
            assert {"baseline_macro_f1", "augmented_macro_f1", "delta_macro_f1"} <= set(table.columns)


TESTS = [
    test_text_prepare,
    test_ecg_prepare,
    test_text_rnn_architectures,
    test_ecg_rnn_architectures,
    test_text_vae,
    test_ecg_vae,
    test_text_gan,
    test_ecg_gan,
    test_train_rnn,
    test_train_rnn_defaults,
    test_train_generative,
    test_train_generative_defaults,
    test_augment_rnn,
]


def main():
    failures = []
    for test in TESTS:
        name = test.__name__
        try:
            test()
            print(f"PASS  {name}")
        except Exception:
            failures.append(name)
            print(f"FAIL  {name}")
            traceback.print_exc()

    print(f"\n{len(TESTS) - len(failures)}/{len(TESTS)} passed")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
