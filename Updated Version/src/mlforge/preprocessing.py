"""A small, dependency-free feature standardizer compatible with MLForge."""

import numpy as np

from .ridge_regression import _features


class StandardScaler:
    """Standardize each feature based *only* on the fitted dataset.

    Constant features receive scale 1, so transform never divides by zero.
    Always call fit on training data, not on held-out test data.
    """

    def __init__(self, with_mean=True, with_std=True):
        if not isinstance(with_mean, (bool, np.bool_)) or not isinstance(
            with_std, (bool, np.bool_)
        ):
            raise ValueError("with_mean and with_std must be boolean")
        self.with_mean = bool(with_mean)
        self.with_std = bool(with_std)

    def fit(self, X, y=None):
        x = _features(X)
        self.n_features_in_ = x.shape[1]
        self.n_samples_seen_ = len(x)
        self.mean_ = x.mean(axis=0) if self.with_mean else np.zeros(x.shape[1])
        std = x.std(axis=0) if self.with_std else np.ones(x.shape[1])
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X):
        if not hasattr(self, "scale_"):
            raise RuntimeError("Call fit before transform")
        x = _features(X, expected=self.n_features_in_)
        result = (x - self.mean_) / self.scale_
        if not np.all(np.isfinite(result)):
            raise ValueError("Numerical overflow while scaling features")
        return result

    def inverse_transform(self, X):
        if not hasattr(self, "scale_"):
            raise RuntimeError("Call fit before inverse_transform")
        x = _features(X, expected=self.n_features_in_)
        return x * self.scale_ + self.mean_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
