"""Ridge regression from scratch using a numerically stable SVD solution."""

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import _validate_X, _validate_y


class RidgeRegression:
    """Minimize ``||y - Xw - b||² + alpha * ||w||²``.

    The intercept is *not* penalized. ``alpha=0`` recovers the
    minimum-norm ordinary least squares solution. An SVD avoids
    explicitly forming or inverting ``X.T @ X``.

    Parameters
    ----------
    alpha : float
        Nonnegative squared-coefficient penalty.
    fit_intercept : bool
        Estimate an unpenalized intercept.

    Attributes
    ----------
    coef_, intercept_ : ndarray and float
        Fitted slopes and offset.
    n_features_in_ : int
        Number of training features.
    """

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        """Validate and store the estimator hyperparameters."""
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real):
            raise ValueError("alpha must be a finite, nonnegative real number")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite, nonnegative real number")
        if not isinstance(fit_intercept, (bool, np.bool_)):
            raise ValueError("fit_intercept must be boolean")
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RidgeRegression":
        """Solve the centered penalized least-squares problem.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).
        y : array_like
            One numeric target per row, shape (n_samples,).

        Returns
        -------
        self
            Fitted estimator.
        """
        x = _validate_X(X)
        target = _validate_y(y, x.shape[0])
        x_mean = x.mean(axis=0) if self.fit_intercept else np.zeros(x.shape[1])
        y_mean = float(target.mean()) if self.fit_intercept else 0.0
        xc = x - x_mean
        yc = target - y_mean
        u, singular, vt = np.linalg.svd(xc, full_matrices=False)
        if self.alpha == 0:
            tolerance = (
                np.finfo(float).eps
                * max(xc.shape)
                * (singular.max() if singular.size else 0)
            )
            weights = np.divide(
                1.0, singular, out=np.zeros_like(singular), where=singular > tolerance
            )
        else:
            weights = singular / (singular**2 + self.alpha)
        coef = vt.T @ (weights * (u.T @ yc))
        intercept = float(y_mean - x_mean @ coef) if self.fit_intercept else 0.0
        if not np.all(np.isfinite(coef)) or not np.isfinite(intercept):
            raise ValueError("Numerical overflow: scale inputs before fitting")
        self.n_features_in_, self.x_mean_ = x.shape[1], x_mean
        self.coef_, self.intercept_ = coef, intercept
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Evaluate the fitted linear function.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Predictions or assignments, shape (n_samples,).
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("Call fit before predict")
        x = _validate_X(X, expected=self.n_features_in_)
        return x @ self.coef_ + self.intercept_

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Compute the coefficient of determination.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).
        y : array_like
            One numeric target per row, shape (n_samples,).

        Returns
        -------
        float
            Model score on the supplied observations.
        """
        prediction = self.predict(X)
        target = _validate_y(y, len(prediction))
        if len(target) < 2 or np.all(target == target[0]):
            raise ValueError(
                "R² is undefined for fewer than two samples or a constant target"
            )
        return float(
            1
            - np.sum((target - prediction) ** 2) / np.sum((target - target.mean()) ** 2)
        )
