"""Euclidean nearest-neighbor classification."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._checks import integer
from ._scoring import ClassifierScore
from ._validation import _validate_X, _validate_y


class KNeighborsClassifier(ClassifierScore):
    """Classify by majority vote among the nearest training rows.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors. Equal distances preserve training row order.
        Equal vote totals favor the smallest numeric class label.

    Attributes
    ----------
    X_, y_ : ndarray
        Copies of the training observations and numeric labels.
    classes_ : ndarray
        Sorted unique labels.
    """

    def __init__(self, n_neighbors: int = 5) -> None:
        """Validate and store the estimator hyperparameters."""
        self.n_neighbors = integer(n_neighbors, "n_neighbors")

    def fit(self, X: ArrayLike, y: ArrayLike) -> "KNeighborsClassifier":
        """Store the training rows used for distance calculations.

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
        target = _validate_y(y, len(x))
        if self.n_neighbors > len(x):
            raise ValueError("n_neighbors exceeds training sample count")
        self.X_, self.y_ = x.copy(), target.copy()
        self.classes_ = np.unique(target)
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Return one majority-vote label per query.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Predictions or assignments, shape (n_samples,).
        """
        if not hasattr(self, "X_"):
            raise RuntimeError("Call fit before predict")
        x = _validate_X(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected feature count")
        predictions = []
        for row in x:
            nearest = np.argsort(np.linalg.norm(self.X_ - row, axis=1), kind="stable")[
                : self.n_neighbors
            ]
            labels, counts = np.unique(self.y_[nearest], return_counts=True)
            predictions.append(labels[np.argmax(counts)])
        return np.asarray(predictions)
