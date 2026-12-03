# Unit tests

The suite contains **207 passing test cases**: 57 Linear Regression, 95 Logistic
Regression, four reference checks, ten additional mathematical checks, and 12
Ridge Regression cases, plus 29 added-feature cases for Ridge, the package scaler,
and cross-validation utilities. These counts refer to the root package; the
[separate V2 suite](../Update%20v2/tests/README.md) runs from `Update v2/`.

`test_linear_regression.py` checks the implemented NumPy model against
analytical solutions. Coverage includes predictions, multiple features,
optional intercepts, noisy least squares, R², invalid inputs, unfitted models,
rank-deficient and underdetermined designs, and refitting.

`test_logistic_regression.py` checks binary training, predictions, probability
shapes and class ordering, accuracy, optional intercepts, label and parameter
validation, numerical stability, refitting, and convergence to a known
nonseparable solution. Datasets are deterministic; numerical assertions use
tolerances. The existing Linear Regression tests remain unchanged.

`test_reference_consistency.py` adds four checks using deterministic
synthetic data. For Linear Regression, it compares coefficients and
predictions with a NumPy least-squares reference on correlated features,
and checks predictions when features are exactly linearly dependent.
For Logistic Regression, it checks that training loss remains finite
and decreases overall, and that predicted probabilities are finite,
lie between zero and one, and sum to one for each sample.

`test_additional_mathematics.py` adds ten cases checking least-squares residual
orthogonality, prediction invariance under affine feature scaling for full-rank
designs, and logistic gradient updates against numerical derivatives and an
independent two-step calculation.

`test_ridge_regression.py` checks Ridge against `numpy.linalg.lstsq` at alpha
zero, coefficient shrinkage, rank deficiency, optional intercepts, parameter
validation, unfitted models, and feature-count validation.

Name test files `test_*.py` and import the installed `mlforge` package. From the
project root, run `uv run --locked pytest -v`. GitHub Actions runs this same
suite with `pytest -q` on Ubuntu and Python 3.12 after installing the locked
development environment and checking both public model imports.

Numerical assertions use floating-point tolerances. Tests import the installed
package and do not require scikit-learn. Add real tests alongside future
algorithms; do not add placeholder passing tests.
