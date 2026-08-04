from pathlib import Path

from config import MODELS_DIR


def get_or_train(name, build_fn, train_fn, X_train, y_train, build_kwargs=None, train_kwargs=None,
                  models_dir=None, force=False):
    """Load a model's cached weights by `name`, or build + train + save one if none exist yet (or force=True)."""
    build_kwargs = build_kwargs or {}
    train_kwargs = train_kwargs or {}
    target_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{name}.weights.h5"

    model = build_fn(**build_kwargs)
    if not model.built:
        # Subclassed VAE/GAN models need one training step before their weights exist; a tiny warm-up forces that.
        n = min(2, len(X_train))
        train_fn(model, X_train[:n], y_train[:n], epochs=1)
        # GAN subclasses define train_step() but never call(), so Keras never flips `built` on its own - without this, save/load_weights would silently find no variables.
        model.built = True

    if path.exists() and not force:
        model.load_weights(path)
        print(f"[model_io] loaded cached weights: {name}")
        return model

    train_fn(model, X_train, y_train, **train_kwargs)
    model.save_weights(path)
    print(f"[model_io] trained + saved: {name}")
    return model


def load_trained(name, build_fn, build_kwargs=None, warmup_fn=None, warmup_X=None, warmup_y=None,
                  hint=None, models_dir=None):
    """Load a model's cached weights by `name`, never trains; fails loudly with a hint if the weights don't exist yet."""
    build_kwargs = build_kwargs or {}
    target_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    path = target_dir / f"{name}.weights.h5"

    if not path.exists():
        message = f"[model_io] missing trained model '{name}' ({path})."
        if hint:
            message += f" Run: {hint}"
        print(message)
        raise SystemExit(1)

    model = build_fn(**build_kwargs)
    if not model.built and warmup_fn is not None:
        n = min(2, len(warmup_X))
        warmup_fn(model, warmup_X[:n], warmup_y[:n], epochs=1)
        # Same GAN-vs-VAE build gap as get_or_train above.
        model.built = True

    model.load_weights(path)
    print(f"[model_io] loaded: {name}")
    return model
