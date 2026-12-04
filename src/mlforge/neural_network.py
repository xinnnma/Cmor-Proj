"""One-hidden-layer binary classifier with full-batch backpropagation."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._checks import integer, positive, seed
from ._scoring import ClassifierScore
from ._validation import _validate_X
from .logistic_regression import _sigmoid, _validate_binary_y


class MLPClassifier(ClassifierScore):
    """Minimize mean binary cross-entropy with a tanh hidden layer.

    Parameters
    ----------
    hidden_units : int
        Width of the hidden layer.
    learning_rate : float
        Gradient descent step size.
    max_iter : int
        Number of full-batch updates.
    random_state : int or None
        Seed for weight initialization. Each fit restarts the generator.

    Attributes
    ----------
    weights_, biases_ : tuple of ndarray
        Input-to-hidden and hidden-to-output parameters.
    loss_history_ : ndarray
        Training loss before each update.
    """

    def __init__(
        self,
        hidden_units: int = 8,
        learning_rate: float = 0.1,
        max_iter: int = 600,
        random_state: int | None = 42,
    ) -> None:
        """Validate and store the estimator hyperparameters."""
        self.hidden_units = integer(hidden_units, "hidden_units")
        self.learning_rate = positive(learning_rate, "learning_rate")
        self.max_iter = integer(max_iter, "max_iter")
        self.random_state = seed(random_state)

    @staticmethod
    def _loss_grad(
        x: NDArray, y: NDArray, w: NDArray, b: NDArray, v: NDArray, a: NDArray
    ) -> tuple[float, tuple[NDArray, NDArray, NDArray, float]]:
        """Evaluate binary cross-entropy and the four parameter derivatives."""
        hidden = np.tanh(x @ w + b)
        logits = hidden @ v + a
        loss = np.logaddexp(0, (1 - 2 * y) * logits).mean()
        delta = (_sigmoid(logits) - y) / len(x)
        hidden_delta = delta[:, None] * v * (1 - hidden**2)
        return loss, (
            x.T @ hidden_delta,
            hidden_delta.sum(axis=0),
            hidden.T @ delta,
            delta.sum(),
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> "MLPClassifier":
        """Fit weights from scratch using labels 0 and 1.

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
        y = _validate_binary_y(y, len(x))
        if np.unique(y).size != 2:
            raise ValueError("Training requires both binary classes")
        rng = np.random.default_rng(self.random_state)
        w = rng.normal(size=(x.shape[1], self.hidden_units)) / np.sqrt(x.shape[1])
        v = rng.normal(size=self.hidden_units) / np.sqrt(self.hidden_units)
        b, a = np.zeros(self.hidden_units), np.array(0.0)
        losses = []
        for _ in range(self.max_iter):
            loss, gradients = self._loss_grad(x, y, w, b, v, a)
            for parameter, gradient in zip((w, b, v, a), gradients):
                parameter -= self.learning_rate * gradient
            losses.append(loss)
        if not all(np.isfinite(t).all() for t in (w, b, v, a, losses)):
            raise ValueError(
                "Nonfinite training result; scale X or reduce learning_rate"
            )
        self.weights_, self.biases_ = (w, v), (b, a)
        self.loss_history_, self.n_features_in_ = np.asarray(losses), x.shape[1]
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray:
        """Return probabilities for classes 0 and 1 in that order.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Class probabilities, shape (n_samples, 2).
        """
        if not hasattr(self, "weights_"):
            raise RuntimeError("Call fit before prediction")
        x = _validate_X(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected feature count")
        w, v = self.weights_
        b, a = self.biases_
        p = _sigmoid(np.tanh(x @ w + b) @ v + a)
        return np.column_stack((1 - p, p))

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict 1 whenever its probability is at least one half.

        Parameters
        ----------
        X : array_like
            Finite numeric rows, shape (n_samples, n_features).

        Returns
        -------
        ndarray
            Predictions or assignments, shape (n_samples,).
        """
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
