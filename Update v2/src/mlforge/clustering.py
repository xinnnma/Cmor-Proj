"""Centroid and density clustering with Euclidean distances."""

from collections import deque

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._checks import integer, positive, seed
from ._validation import _validate_X


class KMeans:
    """Minimize within-cluster squared distances by Lloyd iterations.

    Parameters
    ----------
    n_clusters : int
        Number of centers; must not exceed the number of distinct rows.
    max_iter : int
        Maximum updates per initialization.
    n_init : int
        Independent initializations; retain the smallest final inertia.
    random_state : int or None
        Seed for sampling distinct initial centers.

    Attributes
    ----------
    cluster_centers_, labels_ : ndarray
        Learned centers and nearest-center labels. Ties favor the first center.
    inertia_ : float
        Sum of squared distances to assigned centers.
    """

    def __init__(
        self,
        n_clusters: int = 2,
        max_iter: int = 100,
        n_init: int = 5,
        random_state: int | None = 42,
    ) -> None:
        """Validate and store the estimator hyperparameters."""
        self.n_clusters = integer(n_clusters, "n_clusters")
        self.max_iter = integer(max_iter, "max_iter")
        self.n_init = integer(n_init, "n_init")
        self.random_state = seed(random_state)

    @staticmethod
    def _distances(x: NDArray, centers: NDArray) -> NDArray:
        """Compute squared Euclidean distances for each row-center pair."""
        return np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)

    def fit(self, X: ArrayLike) -> "KMeans":
        """Alternate assignment and averaging; retain a previous empty center.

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
        unique = np.unique(x, axis=0)
        if self.n_clusters > len(unique):
            raise ValueError("n_clusters exceeds the number of distinct rows")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            centers = unique[rng.choice(len(unique), self.n_clusters, replace=False)]
            for iteration in range(1, self.max_iter + 1):
                labels = self._distances(x, centers).argmin(axis=1)
                updated = centers.copy()
                for k in np.unique(labels):
                    updated[k] = x[labels == k].mean(axis=0)
                if np.array_equal(updated, centers):
                    break
                centers = updated
            distances = self._distances(x, centers)
            labels = distances.argmin(axis=1)
            inertia = float(distances.min(axis=1).sum())
            if best is None or inertia < best[0]:
                best = (inertia, centers, labels, iteration)
        self.inertia_, self.cluster_centers_, self.labels_, self.n_iter_ = best
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Assign new observations to their nearest fitted center.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Predictions or assignments, shape (n_samples,).
        """
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("Call fit before predict")
        x = _validate_X(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected feature count")
        return self._distances(x, self.cluster_centers_).argmin(axis=1)


class DBSCAN:
    """Expand density-connected core neighborhoods and attach border rows.

    Parameters
    ----------
    eps : float
        Inclusive Euclidean neighborhood radius.
    min_samples : int
        Minimum neighborhood size for a core point, including itself.

    Attributes
    ----------
    labels_ : ndarray
        Fitting-row labels; -1 denotes noise. A shared border point joins the
        first cluster reaching it in input order.
    core_sample_indices_ : ndarray
        Indices of all core rows. This transductive estimator labels fitted
        observations only.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        """Validate and store the estimator hyperparameters."""
        self.eps = positive(eps, "eps")
        self.min_samples = integer(min_samples, "min_samples")

    def fit(self, X: ArrayLike) -> "DBSCAN":
        """Compute neighborhoods and traverse connected core components.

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
        neighbors = [
            np.flatnonzero(np.linalg.norm(x - row, axis=1) <= self.eps) for row in x
        ]
        core = np.array([len(ids) >= self.min_samples for ids in neighbors])
        labels = np.full(len(x), -1, dtype=int)
        cluster = 0
        for start in np.flatnonzero(core):
            if labels[start] != -1:
                continue
            labels[start] = cluster
            queue = deque([start])
            while queue:
                for idx in neighbors[queue.popleft()]:
                    if labels[idx] == -1:
                        labels[idx] = cluster
                        if core[idx]:
                            queue.append(idx)
            cluster += 1
        self.labels_, self.core_sample_indices_ = labels, np.flatnonzero(core)
        self.n_features_in_ = x.shape[1]
        return self

    def fit_predict(self, X: ArrayLike) -> NDArray:
        """Fit and return a copy of the training cluster labels.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Fitting-row assignments, shape (n_samples,); -1 denotes noise.
        """
        return self.fit(X).labels_.copy()
