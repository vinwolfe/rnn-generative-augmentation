import numpy as np


def balanced_binary_labels(n_samples):
    """Even 0/1 split, for datasets whose real classes are already roughly balanced."""
    half = n_samples // 2
    return np.array([0] * half + [1] * (n_samples - half))


def even_multiclass_labels(n_samples, n_classes):
    """Even split across all classes, remainder assigned to the last class."""
    base = n_samples // n_classes
    labels = np.concatenate([np.full(base, c) for c in range(n_classes)])
    return np.concatenate([labels, np.full(n_samples - len(labels), n_classes - 1)])


def _check_no_missing_classes(classes, n_classes, n_samples):
    """np.unique only sees classes present in the array - a class with zero samples would otherwise be silently skipped instead of flagged. Skipped when n_samples < n_classes, since full coverage is then impossible by construction (e.g. model_io.py's tiny build-warmup slice), not a sign of a real data problem."""
    if n_classes is not None and n_samples >= n_classes and len(classes) < n_classes:
        missing = set(range(n_classes)) - set(classes.tolist())
        raise ValueError(f"class(es) {missing} have zero samples")


def oversample_to_balance(X, y, n_classes=None):
    """Draws every class up to the majority count (with replacement) so a dreamer isn't mostly trained on the class it'll oversample least."""
    classes, counts = np.unique(y, return_counts=True)
    _check_no_missing_classes(classes, n_classes, len(y))
    target = counts.max()
    idx = np.concatenate([
        np.random.choice(np.flatnonzero(y == c), size=target, replace=True) for c in classes
    ])
    np.random.shuffle(idx)
    return X[idx], y[idx]


def class_deficits(y_train, n_classes=None):
    """Per-class sample count needed to bring every class up to the majority class's count."""
    classes, counts = np.unique(y_train, return_counts=True)
    _check_no_missing_classes(classes, n_classes, len(y_train))
    target = counts.max()
    return {int(c): int(target - n) for c, n in zip(classes, counts) if target > n}


def generate_to_balance(generate_fn, y_train, feature_dim, n_classes=None):
    """Calls generate_fn(n_needed, label) positionally once per under-represented class."""
    deficits = class_deficits(y_train, n_classes=n_classes)
    if not deficits:
        return np.empty((0, feature_dim)), np.empty((0,), dtype=int)

    xs, ys = [], []
    for cls, n_needed in deficits.items():
        x, y = generate_fn(n_needed, cls)
        xs.append(x)
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)
