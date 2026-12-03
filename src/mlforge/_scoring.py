"""Score conventions shared by the supervised estimators."""

import numpy as np
from numpy.typing import ArrayLike

from ._validation import _validate_y


class ClassifierScore:
    """Provide classification accuracy for estimators exposing predict."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Compute classification accuracy.

        Parameters
        ----------
        X : array_like
            Numeric features, in training column order.
        y : array_like
            One reference class label per row.

        Returns
        -------
        float
            Fraction of correctly classified observations.
        """
        predicted = self.predict(X)
        return float(np.mean(predicted == _validate_y(y, len(predicted))))


class RegressorScore:
    """Provide the coefficient of determination for regression estimators."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Compute the coefficient of determination.

        Parameters
        ----------
        X : array_like
            Numeric features, in training column order.
        y : array_like
            Reference outcomes; at least two distinct values are required.

        Returns
        -------
        float
            One minus the ratio of squared residuals to total squared deviations.
        """
        predicted = self.predict(X)
        target = _validate_y(y, len(predicted))
        if len(target) < 2 or np.all(target == target[0]):
            raise ValueError("R-squared requires at least two distinct target values")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                return float(
                    1
                    - np.sum((target - predicted) ** 2)
                    / np.sum((target - target.mean()) ** 2)
                )
            except FloatingPointError as exc:
                raise ValueError(
                    "Numerical overflow or underflow while scoring; rescale the target"
                ) from exc
