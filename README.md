# MLForge — A Machine Learning Package Built from Scratch

MLForge is a group final project for **CMOR 438 / INDE 577: Data Science & Machine
Learning** at Rice University, taught by Professor Randy R. Davila. The goal is
to build a small, understandable Python machine learning package and explain
its use through Jupyter notebooks.

The notebooks ask how well baseline health measurements predict later diabetes
progression, how reliably cell measurements distinguish malignant specimens, and
which structure survives when diagnosis labels are withheld. They connect model
equations to reusable implementations, compare against simple baselines, and examine
errors and variability.

The expanded [V2 materials](Update%20v2/README.md) and
[V2 notebooks](Update%20v2/notebooks/README.md) remain in the existing
`Update v2/` directory.

The package provides NumPy Linear Regression, binary Logistic Regression,
and Ridge Regression (available from its submodule). Seven notebooks cover
data exploration, preprocessing, modeling, held-out evaluation, cross-validation,
model mathematics, extended evaluation, regularization and optimization,
with saved results and figures.

## Group Members

- Xin
- Huishan
- Sandy
- Jenny
- Freya

Git history records Xin's package, models, original tests and notebooks;
Huishan's evaluation and documentation updates; Sandy's reference tests and
GitHub Actions workflow; Jenny's cross-validation notebook; and Freya's README
and testing guidance. Commit evidence appears in the
[integration report](docs/FINAL_INTEGRATION.md#verified-contributions).

## Project contents

- Three reusable estimators implemented with NumPy, without scikit-learn models.
- Seven independent Jupyter notebooks with sixteen saved figures.
- 178 pytest test cases covering numerical results, input validation, edge cases, and mathematical properties.
- Installation and usage examples, a final audit, and an integration report.

The final deliverable is this GitHub repository. No presentation is required,
per the team's instructor update.

Public repository: [xinnnma/Cmor-Proj](https://github.com/xinnnma/Cmor-Proj).
The GitHub repository keeps the name `Cmor-Proj`; the project and Python
package are named MLForge and `mlforge`, respectively.

## Project layout

```text
MLForge/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── README.md
├── pyproject.toml
├── uv.lock
├── docs/
│   ├── CROSS_VALIDATION_CONTRIBUTION_NOTES.txt
│   ├── DATASETS.md
│   ├── FINAL_AUDIT.md
│   ├── FINAL_INTEGRATION.md
│   ├── FINDINGS_AND_LIMITATIONS.md
│   └── PRESENTATION.md
├── src/
│   └── mlforge/
│       ├── __init__.py
│       ├── linear_regression.py
│       ├── logistic_regression.py
│       └── ridge_regression.py
├── notebooks/
│   ├── README.md
│   ├── 01_data_exploration.ipynb
│   ├── 02_linear_regression.ipynb
│   ├── 03_logistic_regression.ipynb
│   ├── 04_cross_validation.ipynb
│   ├── 05_model_mathematics.ipynb
│   ├── 06_extended_evaluation.ipynb
│   └── 07_model_selection_and_optimization.ipynb
└── tests/
    ├── README.md
    ├── test_linear_regression.py
    ├── test_logistic_regression.py
    ├── test_reference_consistency.py
    ├── test_additional_mathematics.py
    └── test_ridge_regression.py
```

`src/mlforge/` holds reusable package code. `notebooks/` contains the course
demonstrations, and `tests/` contains the unit tests. `uv.lock` records
resolved dependency versions for a reproducible environment.

## Local setup

Requires Python **3.11 or newer** and [uv](https://docs.astral.sh/uv/).
For a new checkout:

```bash
git clone https://github.com/xinnnma/Cmor-Proj.git MLForge
cd MLForge
```

From the MLForge project folder, install the locked environment:

```bash
uv sync --locked --dev
uv run --locked python -c "import mlforge; print(mlforge.__file__)"
```

`uv sync` creates a local `.venv` and installs MLForge in editable mode along
with NumPy and the development tools. Changes to package source files
are then available without reinstalling the package. See the
[uv project documentation](https://docs.astral.sh/uv/concepts/projects/config/)
for packaging details.

In VS Code, use the Python and Jupyter extensions and select the interpreter
or notebook kernel from this project's `.venv`. Notebook tools and test tools
are development dependencies; NumPy is the package's only runtime dependency.
The development group also includes pandas, matplotlib, scikit-learn, and
nbconvert for notebook analysis, plots, bundled datasets, and execution.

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
`coef_`, `intercept_`, and `n_features_in_`. Ridge is imported from the
submodule because the existing top-level package interface exports only
Linear and Logistic Regression. Standardize features using training data
when their units differ. Alpha zero solves ordinary least squares, but in
rank-deficient designs its centered minimum-norm coefficient convention
may differ from the augmented-design Linear Regression convention.

## Notebook demonstrations

| Notebook | Dataset | Demonstrates |
| --- | --- | --- |
| [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) | Diabetes | Descriptive statistics, missing-value checks, plots, splitting, and training-only scaling. |
| [02_linear_regression.ipynb](notebooks/02_linear_regression.ipynb) | Diabetes | MLForge least squares, R², MSE, RMSE, MAE, prediction and residual plots, and a training-mean baseline comparison. |
| [03_logistic_regression.ipynb](notebooks/03_logistic_regression.ipynb) | Breast Cancer | MLForge binary classification, probabilities, accuracy, class-level precision, recall, F1, confusion matrix, and training loss. |
| [04_cross_validation.ipynb](notebooks/04_cross_validation.ipynb) | Diabetes and Breast Cancer | Five-fold cross-validation within the training partition, fold-specific scaling, simple baselines, and variation across folds. |
| [05_model_mathematics.ipynb](notebooks/05_model_mathematics.ipynb) | Diabetes and synthetic data | Least-squares geometry, feature scaling, coefficient interpretation, and numerical checks of logistic regression gradients. |
| [06_extended_evaluation.ipynb](notebooks/06_extended_evaluation.ipynb) | Diabetes and Breast Cancer | Probability quality, ROC and calibration plots, threshold tradeoffs, and expanded cross-validation metrics. |
| [07_model_selection_and_optimization.ipynb](notebooks/07_model_selection_and_optimization.ipynb) | Diabetes, Breast Cancer and synthetic data | Ridge alpha selection, coefficient shrinkage, nested cross-validation, logistic optimization sensitivity and independent scikit-learn reference comparisons. |

Install all notebook dependencies with `uv sync --locked --dev`. In VS Code,
open MLForge, use the Python and Jupyter extensions, open a notebook, and choose
this project's `.venv` interpreter in **Select Kernel**. Restart the kernel
and select **Run All** to reproduce its outputs. Each notebook is independent;
the numerical order is the suggested reading order.

Both datasets are bundled with scikit-learn. After the environment is
installed, notebook execution requires no internet or external dataset files.
Splits use `random_state=42`. Diabetes is loaded with `scaled=False`, and all
scalers and models are fitted only on training rows. The Breast Cancer split
is stratified. Scikit-learn supplies datasets and utilities; MLForge supplies
the custom estimators. Notebook 07 also uses scikit-learn estimators solely
as independent numerical references. Outputs and figures are saved for GitHub viewing.

See [notebooks/README.md](notebooks/README.md) for terminal execution,
environment setup, and reproducibility details. Notebooks 01–03 use a fixed
train/test split. Notebook 04 adds five-fold cross-validation within the
training partition, fitting a fresh scaler and model in each fold.
Notebook 07 uses only the original development partitions for model selection,
with fold-specific scaling and nested cross-validation for Ridge. Its original
test partitions are excluded from tuning. These results do not establish
performance on new populations.

### Recorded results

| Model and dataset | Training / test rows | Held-out results |
| --- | --- | --- |
| Linear Regression — Diabetes | 353 / 89 | R² **0.4526**, MSE **2900.1936**, RMSE **53.8534**, MAE **42.7941**. Training-mean baseline: MAE **64.0065**, RMSE **73.2225**. |
| Logistic Regression — Breast Cancer | 455 / 114 | Accuracy **96.49%** (110/114), macro F1 **0.9627**, malignant-class recall **0.9762**. |

Five-fold cross-validation uses only the outer training partitions. Diabetes
validation R² is **0.4804 ± 0.0457**; Breast Cancer validation accuracy is
**0.9780 ± 0.0110**. The ± values are sample standard deviations across five
folds (`ddof=1`), not confidence intervals. Their respective training-only
baselines average R² **−0.0273** and accuracy **0.6264**. The final holdout
checks in notebook 04 reproduce the results above without using test rows
for cross-validation or tuning.

R² compares squared prediction error with predicting the test target mean;
accuracy measures the fraction of correct class labels. These scores describe
different tasks and should not be compared directly. RMSE is expressed in the
Diabetes target's units, while MSE uses squared units. The classification
confusion matrix is `[[41, 1], [3, 69]]`, with true classes as rows and
predicted classes as columns, ordered malignant then benign. The one malignant
case predicted as benign is an important error despite the high accuracy.
The classification example is educational and does not validate clinical use.

### Model selection and optimization results (Notebook 07)

| Experiment | Result |
| --- | --- |
| Ridge alpha search | Alpha 1.0: mean validation RMSE 55.3742; alpha zero: 55.3946. |
| Nested cross-validation | Tuned Ridge RMSE 55.4287; OLS RMSE 55.3946. |
| Coefficient shrinkage | L2 norm falls from 71.63 at alpha zero to 15.88 at alpha 1000. |
| Logistic optimization | Best among 15 tested configurations: learning rate 0.1, 2,000 updates; mean validation log loss 0.0685. |
| Independent logistic solver check | Both objectives agree at log loss 0.552833; maximum probability difference about 5.6e-11. |

Moderate regularization shrinks coefficients, but the small validation
improvement disappears under nested cross-validation; these results do not
support a meaningful predictive advantage over OLS. Logistic settings are
selected on development folds, so the best validation result is not an
independent estimate of tuned model performance. The reference comparisons
validate representative problems rather than every possible input.

## Validation and tests

To build the package locally:

```bash
uv build
```

Run the tests:

```bash
uv run --locked pytest -v
```

The tests live in `tests/` and are grouped by file:

- `test_linear_regression.py` checks the NumPy model against analytical
  solutions: predictions, multiple features, optional intercepts, noisy least
  squares, R², invalid inputs, unfitted models, rank-deficient and
  underdetermined designs, and refitting.
- `test_logistic_regression.py` checks binary training, predictions,
  probability shapes and class ordering, accuracy, optional intercepts, label
  and parameter validation, numerical stability, refitting, and convergence to
  a known nonseparable solution.
- `test_reference_consistency.py` compares both public models with independent
  reference calculations on deterministic synthetic data: `numpy.linalg.lstsq`
  for correlated and rank-deficient Linear Regression designs, and loss
  decrease and probability validity for Logistic Regression.
- `test_additional_mathematics.py` adds ten test cases checking least-squares
  residual orthogonality, prediction invariance under affine feature scaling
  for full-rank designs, and logistic gradient updates against numerical
  derivatives and an independent two-step calculation.
- `test_ridge_regression.py` checks Ridge behavior, regularization and input
  handling in 12 test cases.

Datasets are deterministic, and numerical assertions use floating-point
tolerances. The models and unit tests do not rely on scikit-learn; the
notebooks use it for datasets, utilities and independent reference comparisons.

When adding tests, name files `test_*.py`, import the installed `mlforge`
package, and put them in `tests/`. Pytest only collects from that folder, so
a test file placed elsewhere will not run in CI. Add real tests alongside
future algorithms; do not add placeholder passing tests.

The suite contains **178 test cases**: 57 Linear Regression,
95 Logistic Regression, four reference checks, ten additional
mathematical checks, and 12 Ridge Regression cases. [GitHub Actions](.github/workflows/ci.yml)
installs the locked environment, checks both imports, and runs the complete
suite on Ubuntu with Python 3.12. The [final audit](docs/FINAL_AUDIT.md)
maps validation to the rubric; the [integration report](docs/FINAL_INTEGRATION.md)
records commit evidence, results, and local changes awaiting approval.
Historical [presentation notes](docs/PRESENTATION.md) are optional reference material.
The earlier audit, integration report, findings and directory READMEs describe
prior snapshots; the current test count and notebook inventory are given here.



### Reproduce Notebook 07

From the repository root, after installing the locked development environment:

```bash
uv run --locked python -m ipykernel install --user --name mlforge
uv run --locked jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=mlforge \
  --ExecutePreprocessor.timeout=180 --output-dir=/tmp/mlforge-notebooks \
  notebooks/07_model_selection_and_optimization.ipynb
```

The combined notebook was executed against the unchanged original source using
Python 3.13 and available development libraries. All 178 pytest cases pass and all seven notebooks re-execute with their saved
results unchanged. CI runs pytest only; notebooks are not executed automatically.



### Remaining implementation limitations

### Remaining implementation limitations

Logistic Regression has no regularization or early stopping, so weights can grow
without bound on perfectly separable data. See
[findings and limitations](docs/FINDINGS_AND_LIMITATIONS.md) for details.
Notebook 07 adds numerical assertions but does not change the package API.
