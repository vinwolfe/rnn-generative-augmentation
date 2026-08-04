"""Fast deterministic unit tests for the pure-logic helpers in common/, no ML training involved. Run: uv run tests/test_common.py"""
import shutil
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from lib.common.generation import (
    balanced_binary_labels,
    class_deficits,
    even_multiclass_labels,
    generate_to_balance,
)
from lib.common.metrics import evaluate_classifier
from lib.common.model_io import get_or_train, load_trained
from lib.common.splits import split_train_test


@contextmanager
def _tmp_models_dir():
    path = tempfile.mkdtemp(prefix="test_model_io_")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class _FakeModel:
    """Stands in for a functional Keras RNN classifier: already built at construction, no real TensorFlow training needed."""

    def __init__(self):
        self.built = True
        self.weight = None

    def save_weights(self, path):
        with open(path, "w") as f:
            f.write(self.weight)

    def load_weights(self, path):
        with open(path) as f:
            self.weight = f.read()


class _FakeUnbuiltModel(_FakeModel):
    """Stands in for a subclassed VAE/GAN: not built until put through a training step."""

    def __init__(self):
        super().__init__()
        self.built = False


def test_metrics_perfect_predictions():
    y_true = [0, 1, 1, 0, 1]
    metrics = evaluate_classifier(y_true, y_true)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_metrics_all_wrong_binary():
    y_true = [0, 1, 0, 1]
    y_pred = [1, 0, 1, 0]
    metrics = evaluate_classifier(y_true, y_pred)
    assert metrics["accuracy"] == 0.0


def test_metrics_known_values():
    # 3 correct, 1 wrong out of 4 -> accuracy 0.75
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 0]
    metrics = evaluate_classifier(y_true, y_pred)
    assert metrics["accuracy"] == 0.75


def test_metrics_multiclass_no_crash():
    y_true = [0, 1, 2, 3, 4, 0, 1]
    y_pred = [0, 1, 2, 3, 3, 0, 2]
    metrics = evaluate_classifier(y_true, y_pred)
    assert 0.0 <= metrics["f1"] <= 1.0


def test_split_proportions():
    X = np.arange(100).reshape(-1, 1)
    y = np.array([0, 1] * 50)
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2)
    assert len(X_train) == 80
    assert len(X_test) == 20


def test_split_is_stratified():
    X = np.arange(100).reshape(-1, 1)
    y = np.array([0] * 90 + [1] * 10)
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2)
    # 10% minority class in the full set -> ~10% in each split
    assert abs((y_test == 1).mean() - 0.1) < 0.05


def test_split_is_reproducible():
    X = np.arange(50).reshape(-1, 1)
    y = np.array([0, 1] * 25)
    X_train1, X_test1, _, _ = split_train_test(X, y, test_size=0.2, random_state=42)
    X_train2, X_test2, _, _ = split_train_test(X, y, test_size=0.2, random_state=42)
    assert np.array_equal(X_train1, X_train2)
    assert np.array_equal(X_test1, X_test2)


def test_split_no_overlap():
    X = np.arange(50).reshape(-1, 1)
    y = np.array([0, 1] * 25)
    X_train, X_test, _, _ = split_train_test(X, y, test_size=0.2)
    train_ids = set(X_train.ravel().tolist())
    test_ids = set(X_test.ravel().tolist())
    assert train_ids.isdisjoint(test_ids)


def test_metrics_includes_macro_f1():
    # Weighted F1 can look unchanged here even when minority-class predictions flip - macro_f1 must move.
    y_true = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    all_majority = [0] * 10
    minority_caught = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    assert evaluate_classifier(y_true, all_majority)["macro_f1"] < evaluate_classifier(y_true, minority_caught)["macro_f1"]


def test_balanced_binary_labels():
    labels = balanced_binary_labels(11)
    assert len(labels) == 11
    assert (labels == 0).sum() == 5
    assert (labels == 1).sum() == 6


def test_even_multiclass_labels():
    labels = even_multiclass_labels(11, n_classes=5)
    assert len(labels) == 11
    counts = {c: (labels == c).sum() for c in range(5)}
    assert min(counts.values()) == 2
    assert max(counts.values()) - min(counts.values()) <= 1


def test_class_deficits():
    y = np.array([0] * 90 + [1] * 8 + [2] * 2)
    deficits = class_deficits(y)
    assert deficits == {1: 82, 2: 88}


def test_class_deficits_already_balanced():
    y = np.array([0, 1] * 25)
    assert class_deficits(y) == {}


def test_generate_to_balance_targets_deficit():
    y = np.array([0] * 90 + [1] * 10)

    def fake_generate(n, class_label):
        return np.full((n, 3), class_label), np.full(n, class_label)

    synth_X, synth_y = generate_to_balance(fake_generate, y, feature_dim=3)
    assert len(synth_y) == 80
    assert (synth_y == 1).all()
    assert synth_X.shape == (80, 3)


def test_generate_to_balance_empty_when_already_balanced():
    y = np.array([0, 1] * 25)
    synth_X, synth_y = generate_to_balance(lambda n, class_label: (None, None), y, feature_dim=3)
    assert synth_X.shape == (0, 3)
    assert synth_y.shape == (0,)


def test_get_or_train_trains_then_caches():
    calls = []

    def train_fn(model, X, y, epochs=10):
        calls.append(epochs)
        model.weight = f"trained(epochs={epochs},n={len(X)})"

    with _tmp_models_dir() as models_dir:
        m1 = get_or_train("fake", _FakeModel, train_fn, [1, 2, 3], [0, 1, 0], models_dir=models_dir)
        assert calls == [10]
        assert m1.weight == "trained(epochs=10,n=3)"

        # second call: fresh model instance, but should load cached weights, not retrain
        m2 = get_or_train("fake", _FakeModel, train_fn, [1, 2, 3], [0, 1, 0], models_dir=models_dir)
        assert calls == [10]
        assert m2.weight == m1.weight


def test_get_or_train_force_retrains_despite_cache():
    calls = []

    def train_fn(model, X, y, epochs=10):
        calls.append(epochs)
        model.weight = f"trained#{len(calls)}"

    with _tmp_models_dir() as models_dir:
        get_or_train("fake", _FakeModel, train_fn, [1, 2, 3], [0, 1, 0], models_dir=models_dir)
        assert len(calls) == 1

        forced = get_or_train("fake", _FakeModel, train_fn, [1, 2, 3], [0, 1, 0], models_dir=models_dir, force=True)
        assert len(calls) == 2
        assert forced.weight == "trained#2"


def test_get_or_train_warms_up_unbuilt_model_before_caching():
    calls = []

    def train_fn(model, X, y, epochs=10):
        calls.append((epochs, len(X)))
        model.weight = f"trained(epochs={epochs},n={len(X)})"

    with _tmp_models_dir() as models_dir:
        # cache miss: expect a 1-epoch warm-up on <=2 rows, then the real training call on the full data.
        m1 = get_or_train("fake", _FakeUnbuiltModel, train_fn, [1, 2, 3], [0, 1, 0], models_dir=models_dir)
        assert calls == [(1, 2), (10, 3)]
        assert m1.weight == "trained(epochs=10,n=3)"

        # cache hit: warm-up still runs, but the expensive full-data training call must be skipped.
        m2 = get_or_train("fake", _FakeUnbuiltModel, train_fn, [1, 2, 3], [0, 1, 0], models_dir=models_dir)
        assert calls == [(1, 2), (10, 3), (1, 2)]
        assert m2.weight == m1.weight


def test_load_trained_loads_existing_weights():
    def train_fn(model, X, y, epochs=10):
        model.weight = "trained"

    with _tmp_models_dir() as models_dir:
        get_or_train("fake", _FakeModel, train_fn, [1, 2, 3], [0, 1, 0], models_dir=models_dir)
        loaded = load_trained("fake", _FakeModel, models_dir=models_dir)
        assert loaded.weight == "trained"


def test_load_trained_fails_loudly_when_missing():
    with _tmp_models_dir() as models_dir:
        try:
            load_trained("missing", _FakeModel, hint="uv run train_generative.py", models_dir=models_dir)
            assert False, "expected SystemExit"
        except SystemExit as e:
            assert e.code == 1


TESTS = [
    test_metrics_perfect_predictions,
    test_metrics_all_wrong_binary,
    test_metrics_known_values,
    test_metrics_multiclass_no_crash,
    test_split_proportions,
    test_split_is_stratified,
    test_split_is_reproducible,
    test_split_no_overlap,
    test_metrics_includes_macro_f1,
    test_balanced_binary_labels,
    test_even_multiclass_labels,
    test_class_deficits,
    test_class_deficits_already_balanced,
    test_generate_to_balance_targets_deficit,
    test_generate_to_balance_empty_when_already_balanced,
    test_get_or_train_trains_then_caches,
    test_get_or_train_force_retrains_despite_cache,
    test_get_or_train_warms_up_unbuilt_model_before_caching,
    test_load_trained_loads_existing_weights,
    test_load_trained_fails_loudly_when_missing,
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
