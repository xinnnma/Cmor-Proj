"""Bootstrap forests and squared-error gradient boosting using MLForge trees."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._checks import integer, positive, seed
from ._scoring import ClassifierScore, RegressorScore
from ._validation import _validate_X, _validate_y
from .trees import DecisionTreeClassifier, DecisionTreeRegressor


class RandomForestClassifier(ClassifierScore):
    """Aggregate bootstrap classification trees by majority vote.

    Parameters
    ----------
    n_estimators : int
        Number of bootstrap trees.
    max_depth : int
        Maximum depth of each tree.
    max_features : int or None
        Candidate features per split; None uses floor(sqrt(p)), at least one.
    random_state : int or None
        Seed controlling bootstrap rows and per-tree feature sampling.

    Attributes
    ----------
    estimators_ : list
        Fitted MLForge trees. Vote ties favor the lowest numeric label.
    """

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int = 4,
        max_features: int | None = None,
        random_state: int | None = 42,
    ) -> None:
        """Validate and store the estimator hyperparameters."""
        self.n_estimators = integer(n_estimators, "n_estimators")
        self.max_depth = integer(max_depth, "max_depth", 0)
        self.max_features = (
            None if max_features is None else integer(max_features, "max_features")
        )
        self.random_state = seed(random_state)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RandomForestClassifier":
        """Sample rows with replacement and grow independently seeded trees.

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
        features = self.max_features or max(1, int(np.sqrt(x.shape[1])))
        rng = np.random.default_rng(self.random_state)
        trees = []
        for _ in range(self.n_estimators):
            rows = rng.integers(len(x), size=len(x))
            tree = DecisionTreeClassifier(
                self.max_depth,
                max_features=features,
                random_state=int(rng.integers(2**31)),
            )
            trees.append(tree.fit(x[rows], y[rows]))
        self.estimators_, self.classes_ = trees, np.unique(y)
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the class winning the most tree votes per row.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Predictions or assignments, shape (n_samples,).
        """
        fractions = self.predict_proba(X)
        return self.classes_[fractions.argmax(axis=1)]

    def predict_proba(self, X: ArrayLike) -> NDArray:
        """Return tree vote fractions in sorted class order.

        Parameters
        ----------
        X : array_like
            Numeric query rows in training feature order.

        Returns
        -------
        ndarray
            Shape (n_samples, n_classes). Vote fractions sum to one per row.
        """
        if not hasattr(self, "estimators_"):
            raise RuntimeError("Call fit before predict_proba")
        votes = np.asarray([tree.predict(X) for tree in self.estimators_])
        return np.stack(
            [(votes == label).mean(axis=0) for label in self.classes_], axis=1
        )


class GradientBoostingRegressor(RegressorScore):
    """Fit shallow regression trees to successive squared-loss residuals.

    Parameters
    ----------
    n_estimators : int
        Number of additive stages.
    learning_rate : float
        Multiplier applied to each stage.
    max_depth : int
        Depth bound on each residual tree.

    Attributes
    ----------
    initial_ : float
        Training target mean.
    estimators_ : list
        Residual trees in fitting order.
    """

    def __init__(
        self, n_estimators: int = 30, learning_rate: float = 0.1, max_depth: int = 2
    ) -> None:
        """Validate and store the estimator hyperparameters."""
        self.n_estimators = integer(n_estimators, "n_estimators")
        self.learning_rate = positive(learning_rate, "learning_rate")
        self.max_depth = integer(max_depth, "max_depth", 0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "GradientBoostingRegressor":
        """Initialize at the mean and train each stage on the remaining error.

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
        initial = float(y.mean())
        residual = y - initial
        trees = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(self.max_depth).fit(x, residual)
            residual -= self.learning_rate * tree.predict(x)
            trees.append(tree)
        self.initial_, self.estimators_ = initial, trees
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Sum the intercept and shrunken stage predictions.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Predictions or assignments, shape (n_samples,).
        """
        if not hasattr(self, "estimators_"):
            raise RuntimeError("Call fit before predict")
        return self.initial_ + self.learning_rate * np.sum(
            [t.predict(X) for t in self.estimators_], axis=0
        )
