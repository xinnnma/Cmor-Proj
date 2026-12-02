"""Greedy binary CART trees with optional random feature sampling."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._checks import integer, seed
from ._scoring import ClassifierScore, RegressorScore
from ._validation import _validate_X, _validate_y


@dataclass
class Node:
    """A leaf prediction or a threshold and its two descendants."""

    value: float
    feature: int | None = None
    threshold: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None


class _Tree:
    classification = False

    def __init__(
        self,
        max_depth: int = 4,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = 42,
    ) -> None:
        """Validate and store the estimator hyperparameters."""
        self.max_depth = integer(max_depth, "max_depth", 0)
        self.min_samples_leaf = integer(min_samples_leaf, "min_samples_leaf")
        self.max_features = (
            None if max_features is None else integer(max_features, "max_features")
        )
        self.random_state = seed(random_state)

    def _costs(self, ordered: NDArray) -> NDArray:
        """Compute both children's total impurity at every split in one scan."""
        n = len(ordered)
        nl = np.arange(1, n)
        nr = n - nl
        if self.classification:
            counts = np.cumsum(ordered[:, None] == np.unique(ordered), axis=0)
            left, right = counts[:-1], counts[-1] - counts[:-1]
            return n - (left**2).sum(axis=1) / nl - (right**2).sum(axis=1) / nr
        centered = ordered - ordered.mean()
        sums = centered.cumsum()
        return (
            centered @ centered - sums[:-1] ** 2 / nl - (sums[-1] - sums[:-1]) ** 2 / nr
        )

    def _grow(
        self, x: NDArray, y: NDArray, depth: int, rng: np.random.Generator
    ) -> Node:
        """Choose a valid split and recursively construct its descendants."""
        labels, counts = np.unique(y, return_counts=True)
        value = labels[np.argmax(counts)] if self.classification else y.mean()
        node = Node(float(value))
        if (
            depth >= self.max_depth
            or len(labels) == 1
            or len(y) < 2 * self.min_samples_leaf
        ):
            return node
        features = np.arange(x.shape[1])
        if self.max_features is not None and self.max_features < len(features):
            features = np.sort(rng.choice(features, self.max_features, replace=False))
        best_cost, best = np.inf, None
        for feature in features:
            order = np.argsort(x[:, feature], kind="stable")
            values = x[order, feature]
            positions = np.arange(1, len(y))
            valid = (
                (values[:-1] < values[1:])
                & (positions >= self.min_samples_leaf)
                & (len(y) - positions >= self.min_samples_leaf)
            )
            if not valid.any():
                continue
            costs = np.where(valid, self._costs(y[order]), np.inf)
            i = int(np.argmin(costs))
            if costs[i] < best_cost:
                threshold = values[i] / 2 + values[i + 1] / 2
                if threshold >= values[i + 1]:
                    threshold = values[i]
                best_cost, best = costs[i], (int(feature), threshold)
        if best is not None:
            node.feature, node.threshold = best
            left = x[:, node.feature] <= node.threshold
            node.left = self._grow(x[left], y[left], depth + 1, rng)
            node.right = self._grow(x[~left], y[~left], depth + 1, rng)
        return node

    def fit(self, X: ArrayLike, y: ArrayLike) -> "_Tree":
        """Grow a new tree from numeric features and a one-dimensional target.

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
        y = _validate_y(y, len(x))
        if self.max_features is not None and self.max_features > x.shape[1]:
            raise ValueError("max_features exceeds feature count")
        self.root_ = self._grow(x, y, 0, np.random.default_rng(self.random_state))
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Traverse thresholds to obtain one leaf prediction per row.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Predictions or assignments, shape (n_samples,).
        """
        if not hasattr(self, "root_"):
            raise RuntimeError("Call fit before predict")
        x = _validate_X(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected feature count")
        predictions = []
        for row in x:
            node = self.root_
            while node.feature is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            predictions.append(node.value)
        return np.asarray(predictions)


class DecisionTreeClassifier(_Tree, ClassifierScore):
    """Choose thresholds minimizing weighted Gini impurity.

    Parameters
    ----------
    max_depth : int
        Maximum splits along a path; zero produces one leaf.
    min_samples_leaf : int
        Minimum observations in each child.
    max_features : int or None
        Number of features sampled per node; None considers all.
    random_state : int or None
        Seed for feature sampling.

    Attributes
    ----------
    root_ : Node
        Root of the fitted tree. Leaf ties favor the smallest numeric label.
    """

    classification = True


class DecisionTreeRegressor(_Tree, RegressorScore):
    """Choose thresholds minimizing within-leaf squared error.

    Parameters
    ----------
    max_depth : int
        Maximum splits along a path.
    min_samples_leaf : int
        Lower bound on child size.
    max_features : int or None
        Candidate features per node; None uses all.
    random_state : int or None
        Seed for feature sampling.

    Attributes
    ----------
    root_ : Node
        Root of the fitted tree. Each leaf predicts its training target mean.
    """
