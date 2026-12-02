"""Reproducible K-fold splitting and leak-free estimator evaluation."""

import numpy as np

from .ridge_regression import _features, _targets


def kfold_indices(n_samples, n_splits=5, shuffle=False, random_state=None):
    """Yield ``(train_indices, test_indices)`` for each nonoverlapping fold."""
    if (
        isinstance(n_samples, (bool, np.bool_))
        or not isinstance(n_samples, (int, np.integer))
        or n_samples < 2
    ):
        raise ValueError("n_samples must be an integer >= 2")
    if (
        isinstance(n_splits, (bool, np.bool_))
        or not isinstance(n_splits, (int, np.integer))
        or not 2 <= n_splits <= n_samples
    ):
        raise ValueError("n_splits must be an integer between 2 and n_samples")
    if not isinstance(shuffle, (bool, np.bool_)):
        raise ValueError("shuffle must be boolean")
    if random_state is not None and (
        isinstance(random_state, (bool, np.bool_))
        or not isinstance(random_state, (int, np.integer))
        or random_state < 0
    ):
        raise ValueError("random_state must be a nonnegative integer or None")
    indices = np.arange(n_samples)
    if shuffle:
        indices = np.random.default_rng(random_state).permutation(indices)
    for test in np.array_split(indices, n_splits):
        train = indices[~np.isin(indices, test)]
        yield train, test


def cross_val_score(
    estimator_factory,
    X,
    y,
    *,
    n_splits=5,
    shuffle=True,
    random_state=42,
    scaler_factory=None,
):
    """Fit a fresh estimator per fold and return its held-out score.

    Pass a callable factory (for example ``lambda: RidgeRegression(alpha=1)``).
    When scaling, pass ``scaler_factory=StandardScaler`` so each fold fits
    its scaler exclusively on that fold's training rows.
    """
    if not callable(estimator_factory):
        raise ValueError("estimator_factory must be callable")
    if scaler_factory is not None and not callable(scaler_factory):
        raise ValueError("scaler_factory must be callable or None")
    x = _features(X)
    target = _targets(y, len(x))
    scores = []
    for train, test in kfold_indices(len(x), n_splits, shuffle, random_state):
        x_train, x_test = x[train], x[test]
        if scaler_factory is not None:
            scaler = scaler_factory()
            x_train = scaler.fit_transform(x_train)
            x_test = scaler.transform(x_test)
        model = estimator_factory()
        model.fit(x_train, target[train])
        scores.append(float(model.score(x_test, target[test])))
    return np.array(scores, dtype=float)
