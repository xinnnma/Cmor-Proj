# Regression model reference

## Linear Regression

`LinearRegression` fits the model `y = X @ coef_ + intercept_` by minimizing
the sum of squared prediction errors. With `fit_intercept=True` (the default),
the design matrix adds a column of ones for the intercept. With
`fit_intercept=False`, the intercept is fixed at zero.

Training uses [`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)
without scikit-learn. This avoids explicitly inverting a matrix and handles
rank-deficient or underdetermined designs by selecting the minimum-norm
least-squares solution. With redundant features, coefficients need not be
unique; interpret them with care.

After local setup, run this example in Python:

```python
import numpy as np
from mlforge import LinearRegression

X = np.array([[0.0], [1.0], [2.0], [3.0]])
y = np.array([1.0, 3.0, 5.0, 7.0])  # y = 2x + 1

model = LinearRegression().fit(X, y)
predictions = model.predict([[4.0], [5.0]])
r_squared = model.score(X, y)

np.testing.assert_allclose(model.coef_, [2.0], atol=1e-10)
np.testing.assert_allclose(model.intercept_, 1.0, atol=1e-10)
np.testing.assert_allclose(predictions, [9.0, 11.0], atol=1e-10)
np.testing.assert_allclose(r_squared, 1.0, atol=1e-10)
print(predictions)  # [ 9. 11.]
print(r_squared)    # 1.0
```

- `fit(X, y)` trains the model and returns `self`. Learned attributes are
  `coef_`, `intercept_`, and `n_features_in_`.
- `predict(X)` returns a one-dimensional array of predictions.
- `score(X, y)` computes R² as `1 - residual_sum_of_squares / total_sum_of_squares`.
  A perfect fit scores 1.0; scores can be negative. R² is undefined for fewer
  than two samples or a constant target; this implementation raises
  `ValueError` in those cases.

Use finite, real numeric values. `X` may have shape `(n_samples, n_features)`
or `(n_samples,)` for a single feature. For several features in one sample,
use a 2D row such as `[[x1, x2]]`. `y` must have shape `(n_samples,)`, with
one target per sample. Empty inputs, incompatible shapes, nonnumeric values,
complex values, NaN, and infinity raise `ValueError`. Prediction requires the
same number of features as training. Calling `predict` or `score` before
`fit` raises `RuntimeError`.

## Logistic Regression

`LogisticRegression` performs binary classification with labels 0 and 1. A
linear score `z = X @ coef_ + intercept_` is mapped to the probability of
class 1 by the sigmoid function `p = 1 / (1 + exp(-z))`. Predictions use
class 1 when `p >= 0.5`, including ties, and class 0 otherwise.

Training uses batch gradient descent to minimize mean binary cross-entropy,
`mean(-y*log(p) - (1-y)*log(1-p))`. Starting from zero weights, each update
subtracts the learning rate times the gradient `A.T @ (p-y) / n_samples`.
Here `A` is the feature matrix with an optional column of ones for the
intercept. All samples contribute to every update; no randomness is used.

The sigmoid uses separate branches to avoid exponential overflow. Loss is
calculated from logits with
[`numpy.logaddexp`](https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html)
to avoid taking the logarithm of a probability rounded to zero.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `learning_rate` | `0.1` | Positive, finite gradient descent step size. |
| `max_iter` | `1000` | Positive integer number of updates. |
| `fit_intercept` | `True` | Learn an intercept; `False` fixes it at zero. |

```python
import numpy as np
from mlforge import LogisticRegression

X = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
y = np.array([0, 0, 0, 1, 1, 1])

model = LogisticRegression(learning_rate=0.1, max_iter=1000).fit(X, y)
probabilities = model.predict_proba([[-2.0], [2.0]])
predictions = model.predict([[-2.0], [2.0]])
accuracy = model.score(X, y)

assert probabilities.shape == (2, 2)  # Columns are P(class 0), P(class 1).
np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0], atol=1e-12)
np.testing.assert_allclose(predictions, [0, 1], atol=1e-12)
np.testing.assert_allclose(accuracy, 1.0, atol=1e-12)
assert model.loss_history_[-1] < model.loss_history_[0]
print(predictions)  # [0 1]
print(accuracy)     # 1.0
```

- `fit(X, y)` returns `self` and learns `coef_`, `intercept_`, and
  `n_features_in_`. `loss_history_` contains the initial loss followed by the
  loss after each update, for a total of `max_iter + 1` values.
- `predict_proba(X)` returns shape `(n_samples, 2)`, with probability columns
  ordered as class 0 and class 1. Each row sums to one.
- `predict(X)` returns an integer array of shape `(n_samples,)`.
- `score(X, y)` returns classification accuracy: the fraction of correct
  predictions. This differs from Linear Regression's R² score.

Input shapes and finite numeric checks match Linear Regression. Training
requires both classes 0 and 1; evaluation labels may contain only one class.
Invalid labels or parameters raise `ValueError`. Prediction methods and
scoring raise `RuntimeError` before fitting. Both models are available with
`from mlforge import LinearRegression, LogisticRegression`.

This model has a linear decision boundary and supports binary targets only.
It does not include regularization, automatic feature scaling, or early
stopping. Scale features when their magnitudes differ substantially and tune
the learning rate and iteration count. A fixed iteration count does not
guarantee convergence; on perfectly separable data, unregularized weights
can keep growing as loss decreases. Arithmetic overflow beyond floating-point
range raises `ValueError` with guidance to scale inputs or reduce the step size.

## Ridge Regression

`RidgeRegression` minimizes the sum of squared errors plus the L2 penalty
`alpha * ||coef_||²`. Its NumPy SVD implementation damps small singular
value directions, and the intercept is not penalized. It supports a finite,
nonnegative `alpha` (default 1.0) and `fit_intercept` (default `True`).

```python
import numpy as np
from mlforge.ridge_regression import RidgeRegression

X = np.array([[0.0], [1.0], [2.0], [3.0]])
y = np.array([1.0, 3.0, 5.0, 7.0])
model = RidgeRegression(alpha=1.0).fit(X, y)
print(model.predict([[4.0], [5.0]]))
print(model.score(X, y))
```

The estimator provides `fit`, `predict`, and `score` (R²), as well as
`coef_`, `intercept_`, and `n_features_in_`. Ridge is available from both its submodule and the top-level package. Standardize features using training data
when their units differ. Alpha zero solves ordinary least squares, but in
rank-deficient designs its centered minimum-norm coefficient convention
may differ from the augmented-design Linear Regression convention.
