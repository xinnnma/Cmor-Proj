"""Ridge regression from scratch using a numerically stable SVD solution."""

import numpy as np


def _features(X, *, expected=None):
    try:
        values = np.asarray(X)
        if np.iscomplexobj(values):
            raise ValueError("X must contain real numbers")
        values = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain real numeric values") from exc
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or min(values.shape) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("X must be a nonempty, finite 2D feature matrix")
    if expected is not None and values.shape[1] != expected:
        raise ValueError(f"Expected {expected} features; received {values.shape[1]}")
    return values


def _targets(y, n):
    try:
        raw = np.asarray(y)
        if np.iscomplexobj(raw):
            raise ValueError("y must be real")
        values = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must contain real numeric values") from exc
    if values.ndim != 1 or len(values) != n or not np.all(np.isfinite(values)):
        raise ValueError("y must be a finite 1D array matching X")
    return values


class RidgeRegression:
    """Minimize ``||y - Xw - b||² + alpha * ||w||²``.

    The intercept is *not* penalized. ``alpha=0`` recovers the
    minimum-norm ordinary least squares solution. An SVD avoids
    explicitly forming or inverting ``X.T @ X``.
    """

    def __init__(self, alpha=1.0, fit_intercept=True):
        if isinstance(alpha, (bool, complex)) or not isinstance(alpha, (int, float, np.number)):
            raise ValueError("alpha must be a finite, nonnegative real number")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite, nonnegative real number")
        if not isinstance(fit_intercept, (bool, np.bool_)):
            raise ValueError("fit_intercept must be boolean")
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)

    def fit(self, X, y):
        x = _features(X)
        target = _targets(y, x.shape[0])
        self.n_features_in_ = x.shape[1]
        self.x_mean_ = x.mean(axis=0) if self.fit_intercept else np.zeros(x.shape[1])
        y_mean = float(target.mean()) if self.fit_intercept else 0.0
        xc = x - self.x_mean_
        yc = target - y_mean
        u, singular, vt = np.linalg.svd(xc, full_matrices=False)
        if self.alpha == 0:
            tolerance = np.finfo(float).eps * max(xc.shape) * (singular.max() if singular.size else 0)
            weights = np.divide(1.0, singular, out=np.zeros_like(singular), where=singular > tolerance)
        else:
            weights = singular / (singular**2 + self.alpha)
        self.coef_ = vt.T @ (weights * (u.T @ yc))
        self.intercept_ = float(y_mean - self.x_mean_ @ self.coef_) if self.fit_intercept else 0.0
        if not np.all(np.isfinite(self.coef_)) or not np.isfinite(self.intercept_):
            raise ValueError("Numerical overflow: scale inputs before fitting")
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Call fit before predict")
        x = _features(X, expected=self.n_features_in_)
        return x @ self.coef_ + self.intercept_

    def score(self, X, y):
        prediction = self.predict(X)
        target = _targets(y, len(prediction))
        if len(target) < 2 or np.all(target == target[0]):
            raise ValueError("R² is undefined for fewer than two samples or a constant target")
        return float(1 - np.sum((target - prediction) ** 2) / np.sum((target - target.mean()) ** 2))
