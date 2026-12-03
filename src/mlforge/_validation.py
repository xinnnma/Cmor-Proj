"""Shared finite numeric feature and target validation."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_float_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert array-like input to finite, real floating-point values."""
    try:
        array = np.asarray(values)
        if np.iscomplexobj(array):
            raise ValueError("Complex values are not supported.")
        array = np.asarray(array, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numeric values.") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_X(X: ArrayLike, *, expected: int | None = None) -> NDArray[np.float64]:
    """Interpret 1D input as samples of a single feature."""
    X = _as_float_array(X, "X")
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError("X must be a 1D single-feature array or a 2D feature matrix.")
    if 0 in X.shape:
        raise ValueError("X must contain at least one sample and one feature.")
    if expected is not None and X.shape[1] != expected:
        raise ValueError(f"Expected {expected} features; received {X.shape[1]}")
    return X


def _validate_y(y: ArrayLike, n_samples: int) -> NDArray[np.float64]:
    """Require one target value per sample."""
    y = _as_float_array(y, "y")
    if y.ndim != 1:
        raise ValueError("y must be a 1D target array.")
    if y.shape[0] != n_samples:
        raise ValueError("X and y must contain the same number of samples.")
    return y
