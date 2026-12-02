"""A small, dependency-free feature standardizer compatible with MLForge."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import _validate_X


class StandardScaler:
    """Standardize each feature based *only* on the fitted dataset.

    Constant features receive scale 1, so transform never divides by zero.
    Fit on training rows only.

    Parameters
    ----------
    with_mean : bool
        Subtract the fitting mean for each feature.
    with_std : bool
        Divide by each feature's population standard deviation.

    Attributes
    ----------
    mean_, scale_ : ndarray
        Fitted offsets and divisors.
    n_samples_seen_, n_features_in_ : int
        Shape of the fitting matrix.
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        """Validate and store the estimator hyperparameters."""
        if not isinstance(with_mean, (bool, np.bool_)) or not isinstance(
            with_std, (bool, np.bool_)
        ):
            raise ValueError("with_mean and with_std must be boolean")
        self.with_mean = bool(with_mean)
        self.with_std = bool(with_std)

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> "StandardScaler":
        """Estimate feature means and population scales using the fitting rows.

        X is a numeric feature matrix; y is accepted for API compatibility.
        """
        x = _validate_X(X)
        self.n_features_in_ = x.shape[1]
        self.n_samples_seen_ = len(x)
        self.mean_ = x.mean(axis=0) if self.with_mean else np.zeros(x.shape[1])
        std = x.std(axis=0) if self.with_std else np.ones(x.shape[1])
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X: ArrayLike) -> NDArray:
        """Apply the fitted centering and scaling to new rows."""
        if not hasattr(self, "scale_"):
            raise RuntimeError("Call fit before transform")
        x = _validate_X(X, expected=self.n_features_in_)
        result = (x - self.mean_) / self.scale_
        if not np.all(np.isfinite(result)):
            raise ValueError("Numerical overflow while scaling features")
        return result

    def inverse_transform(self, X: ArrayLike) -> NDArray:
        """Restore rows to the feature units observed during fitting."""
        if not hasattr(self, "scale_"):
            raise RuntimeError("Call fit before inverse_transform")
        x = _validate_X(X, expected=self.n_features_in_)
        return x * self.scale_ + self.mean_

    def fit_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> NDArray:
        """Estimate the transformation and apply it to the fitting rows.

        X is a numeric feature matrix; y is accepted for API compatibility.
        """
        return self.fit(X, y).transform(X)
