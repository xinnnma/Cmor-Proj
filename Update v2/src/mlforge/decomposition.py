"""Principal component analysis of a centered feature matrix."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._checks import integer
from ._validation import _validate_X


class PCA:
    """Find orthogonal directions minimizing squared reconstruction error.

    Parameters
    ----------
    n_components : int
        Number of singular directions to keep.

    Attributes
    ----------
    mean_, components_ : ndarray
        Training means and orthonormal directions stored as rows.
    explained_variance_, explained_variance_ratio_ : ndarray
        Sample variances and fractions of total variance; a constant matrix
        receives zero fractions by convention.
    """

    def __init__(self, n_components: int = 2) -> None:
        """Validate and store the estimator hyperparameters."""
        self.n_components = integer(n_components, "n_components")

    def fit(self, X: ArrayLike) -> "PCA":
        """Center training rows and decompose with a reduced SVD.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        self
            Fitted estimator.
        """
        x = _validate_X(X)
        if len(x) < 2 or self.n_components > min(x.shape):
            raise ValueError("Need at least two rows and n_components <= min(X.shape)")
        mean = x.mean(axis=0)
        _, singular, directions = np.linalg.svd(x - mean, full_matrices=False)
        # A singular vector and its negative span the same direction.
        pivot = np.abs(directions).argmax(axis=1)
        signs = np.sign(directions[np.arange(len(directions)), pivot])
        directions *= np.where(signs == 0, 1, signs)[:, None]
        variance = singular**2 / (len(x) - 1)
        self.mean_, self.components_ = mean, directions[: self.n_components]
        self.explained_variance_ = variance[: self.n_components]
        total = variance.sum()
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total if total else np.zeros(self.n_components)
        )
        self.n_features_in_ = x.shape[1]
        return self

    def transform(self, X: ArrayLike) -> NDArray:
        """Project rows into the fitted coordinate system.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Projected rows, shape (n_samples, n_components).
        """
        if not hasattr(self, "mean_"):
            raise RuntimeError("Call fit before transform")
        x = _validate_X(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected feature count")
        return (x - self.mean_) @ self.components_.T

    def inverse_transform(self, X: ArrayLike) -> NDArray:
        """Reconstruct original features from component coordinates.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_components).

        Returns
        -------
        ndarray
            Reconstructed rows, shape (n_samples, n_features).
        """
        if not hasattr(self, "mean_"):
            raise RuntimeError("Call fit before inverse_transform")
        z = _validate_X(X)
        if z.shape[1] != self.n_components:
            raise ValueError("Unexpected component count")
        return z @ self.components_ + self.mean_
