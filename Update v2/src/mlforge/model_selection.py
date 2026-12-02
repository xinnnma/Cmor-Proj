"""Reproducible K-fold splitting and leak-free estimator evaluation."""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import _validate_X, _validate_y


def kfold_indices(
    n_samples: int,
    n_splits: int = 5,
    shuffle: bool = False,
    random_state: int | None = None,
) -> Iterator[tuple[NDArray, NDArray]]:
    """Partition fitting rows into disjoint validation folds.

    Parameters
    ----------
    n_samples : int
        Total number of rows.
    n_splits : int
        Number of nonempty validation folds, between two and n_samples.
    shuffle : bool
        Permute row indices before partitioning.
    random_state : int or None
        Seed used when shuffle is enabled.

    Yields
    ------
    tuple of ndarray
        Fitting and validation indices for one fold.
    """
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
    estimator_factory: Callable[[], Any],
    X: ArrayLike,
    y: ArrayLike,
    *,
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int | None = 42,
    scaler_factory: Callable[[], Any] | None = None,
) -> NDArray:
    """Fit a fresh estimator per fold and return its held-out score.

    Parameters
    ----------
    estimator_factory : callable
        Construct an unfitted estimator exposing fit and score.
    X : array_like
        Finite numeric observations in rows.
    y : array_like
        One numeric outcome per observation.
    n_splits : int
        Number of folds.
    shuffle : bool
        Shuffle rows before forming folds.
    random_state : int or None
        Seed for shuffled splits.
    scaler_factory : callable or None
        Construct a new preprocessing transformer for each fitting fold.

    Returns
    -------
    ndarray
        One held-out estimator score per fold.

    Notes
    -----
    Pass a callable factory (for example ``lambda: RidgeRegression(alpha=1)``).
    When scaling, pass ``scaler_factory=StandardScaler`` so each fold fits
    its scaler exclusively on that fold's training rows.
    """
    if not callable(estimator_factory):
        raise ValueError("estimator_factory must be callable")
    if scaler_factory is not None and not callable(scaler_factory):
        raise ValueError("scaler_factory must be callable or None")
    x = _validate_X(X)
    target = _validate_y(y, len(x))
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
