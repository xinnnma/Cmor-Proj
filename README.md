# MLForge

[![Project checks](https://github.com/xinnnma/Cmor-Proj/actions/workflows/ci.yml/badge.svg)](https://github.com/xinnnma/Cmor-Proj/actions/workflows/ci.yml)

**A Machine Learning Package Built from Scratch** — a Rice University
**CMOR 438 / INDE 577** group project taught by Professor Randy R. Davila.

MLForge is a NumPy machine-learning package. Its notebooks ask how well baseline
health measurements predict later diabetes progression, how reliably cell
measurements distinguish malignant specimens, and which structure remains when
diagnosis labels are withheld. They connect equations to reusable implementations,
compare simple baselines, and explain errors and variability.

The **V2 package and its fifteen teaching notebooks** are in
[`Update v2/`](Update%20v2/README.md). The earlier root package and its
[seven notebooks](notebooks/README.md) remain available for reproduction.
The two directories contain separate installable versions of `mlforge`; use
the environment belonging to the notebook set you are reading.

## Group members

- Xin
- Huishan
- Sandy
- Jenny
- Freya

The final deliverable is the [GitHub repository](https://github.com/xinnnma/Cmor-Proj).
No presentation is required, per the team's instructor update.

## Install and run

Use Python **3.11 or newer** and [uv](https://docs.astral.sh/uv/getting-started/installation/).
For the V2 implementation, start with a new checkout:

```bash
git clone https://github.com/xinnnma/Cmor-Proj.git MLForge
cd MLForge
cd "Update v2"
uv sync --locked --dev
uv run --locked python -c "import mlforge; print(mlforge.__file__)"
uv run --locked pytest -q
```

The import path should point inside `Update v2/src/mlforge/`. The locked setup
creates `Update v2/.venv` and installs the V2 package in editable mode. NumPy
is the only runtime dependency; plotting, notebook tools, tests, and
scikit-learn belong to the development environment. Scikit-learn supplies
bundled data, utilities, and selected independent numerical references.

Open a V2 notebook in VS Code and select **`Update v2/.venv`** as its Python
kernel. Each notebook is independent; see the
[V2 reading guide](Update%20v2/notebooks/README.md) for the suggested order.
After environment installation, the notebooks require no external dataset files
or downloads.

From `Update v2/`, additional local checks are:

```bash
uv run --locked ruff check src tests scripts
uv run --locked ruff format --check src tests scripts
```

To deliberately re-execute all fifteen V2 notebooks, run
`uv run --locked python scripts/check_notebooks.py` from that same directory.
It validates and executes each notebook independently without replacing the
saved files. Add `--output-dir executed` to save regenerated copies elsewhere.

<details>
<summary>Reproduce the earlier root package and seven notebooks</summary>

From the repository root, run:

```bash
uv sync --locked --dev
uv run --locked python -c "import mlforge; print(mlforge.__file__)"
uv run --locked pytest -q
```

Select the root `.venv` for notebooks in `notebooks/`. This version contains
Linear Regression, Logistic Regression, Ridge Regression, and preprocessing
and cross-validation utilities. Its [reading guide](notebooks/README.md)
describes setup and optional execution. The lockfiles select dependencies for
each Python/platform combination; the two environments should be kept separate.

</details>

## Required algorithms and teaching notebooks

| Topic | Package class and source | Primary notebook | Implemented behavior |
|---|---|---|---|
| Linear regression | [`LinearRegression`](Update%20v2/src/mlforge/linear_regression.py) | [02_linear_regression](Update%20v2/notebooks/02_linear_regression.ipynb) | Minimum squared residuals via a least-squares solve. |
| Logistic regression | [`LogisticRegression`](Update%20v2/src/mlforge/logistic_regression.py) | [03_logistic_regression](Update%20v2/notebooks/03_logistic_regression.ipynb) | Binary cross-entropy via batch gradient descent. |
| Neural network | [`MLPClassifier`](Update%20v2/src/mlforge/neural_network.py) | [09_neural_network](Update%20v2/notebooks/09_neural_network.ipynb) | One tanh hidden layer, binary output and explicit backpropagation. |
| K-nearest neighbors | [`KNeighborsClassifier`](Update%20v2/src/mlforge/neighbors.py) | [08_knn](Update%20v2/notebooks/08_knn.ipynb) | Euclidean search, numeric labels and majority vote. |
| Classification tree | [`DecisionTreeClassifier`](Update%20v2/src/mlforge/trees.py) | [10_trees](Update%20v2/notebooks/10_trees.ipynb) | Threshold splits minimize weighted Gini impurity. |
| Regression tree | [`DecisionTreeRegressor`](Update%20v2/src/mlforge/trees.py) | [10_trees](Update%20v2/notebooks/10_trees.ipynb) | Threshold splits minimize within-child squared error. |
| Random forest | [`RandomForestClassifier`](Update%20v2/src/mlforge/ensembles.py) | [11_random_forest](Update%20v2/notebooks/11_random_forest.ipynb) | Bootstrap trees, per-node feature sampling and majority vote. |
| Additional ensemble | [`GradientBoostingRegressor`](Update%20v2/src/mlforge/ensembles.py) | [12_gradient_boosting](Update%20v2/notebooks/12_gradient_boosting.ipynb) | Add shallow regression trees fitted to successive residuals. |
| PCA | [`PCA`](Update%20v2/src/mlforge/decomposition.py) | [13_pca](Update%20v2/notebooks/13_pca.ipynb) | Training-mean centering and singular-vector projection. |
| K-means | [`KMeans`](Update%20v2/src/mlforge/clustering.py) | [14_kmeans](Update%20v2/notebooks/14_kmeans.ipynb) | Alternate assignment and centroid updates; select minimum inertia over restarts. |
| DBSCAN | [`DBSCAN`](Update%20v2/src/mlforge/clustering.py) | [15_dbscan](Update%20v2/notebooks/15_dbscan.ipynb) | Core-neighborhood expansion, border membership and noise. |
| Supplemental Ridge regression | [`RidgeRegression`](Update%20v2/src/mlforge/ridge_regression.py) | [07_model_selection_and_optimization](Update%20v2/notebooks/07_model_selection_and_optimization.ipynb) | Squared loss plus an L2 penalty with an unpenalized intercept. |

Notebook 01 introduces the data and the project scaler. Notebook 04 examines variation across folds, 05 checks model mathematics, and 06 investigates probability quality, threshold tradeoffs and subgroup behavior. Notebook 07 adds nested model selection and independent numerical references. See the [complete reading guide](Update%20v2/notebooks/README.md) and [regression API examples](Update%20v2/docs/REGRESSION_API.md).

## Package use

With the V2 environment active:

```python
from mlforge import DecisionTreeRegressor

model = DecisionTreeRegressor(max_depth=1).fit([[0], [1], [2], [3]], [2, 2, 8, 8])
assert model.predict([[0.5], [2.5]]).tolist() == [2.0, 8.0]
```

Linear and Logistic Regression are available in both versions:

```python
from mlforge import LinearRegression, LogisticRegression

linear = LinearRegression().fit([0, 1, 2, 3], [1, 3, 5, 7])
print(linear.predict([4, 5]))  # [ 9. 11.]

classifier = LogisticRegression(max_iter=1000).fit([-2, -1, 1, 2], [0, 0, 1, 1])
print(classifier.predict([-2, 2]))  # [0 1]
```

Supervised estimators provide `fit(X, y)`, `predict(X)`, and `score(X, y)`:
accuracy for classification and R² for regression. Logistic Regression returns
class probabilities ordered **0 = malignant, 1 = benign** in the Breast Cancer
examples, and predicts class 1 at a probability of at least 0.5. Ridge adds an
L2 coefficient penalty while leaving its intercept unpenalized.

Supply finite numeric features and one target per row. One-dimensional feature
input means observations of a single feature; use `[[x1, x2]]` for one row
with two features. PCA provides projection and reconstruction, K-means predicts
new assignments, and DBSCAN exposes fitting-row labels through `fit_predict`.
See the [regression API guide](Update%20v2/docs/REGRESSION_API.md) and class
docstrings for parameters, fitted attributes, validation rules, and limitations.

## Earlier notebook workflow and recorded results

The seven root notebooks retain the original learning sequence and links:

| Notebook | Dataset | Demonstrates |
| --- | --- | --- |
| [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) | Diabetes | Descriptive statistics, missing-value checks, plots, splitting, and training-only scaling. |
| [02_linear_regression.ipynb](notebooks/02_linear_regression.ipynb) | Diabetes | MLForge least squares, R², MSE, RMSE, MAE, prediction and residual plots, and a training-mean baseline comparison. |
| [03_logistic_regression.ipynb](notebooks/03_logistic_regression.ipynb) | Breast Cancer | MLForge binary classification, probabilities, accuracy, class-level precision, recall, F1, confusion matrix, and training loss. |
| [04_cross_validation.ipynb](notebooks/04_cross_validation.ipynb) | Diabetes and Breast Cancer | Five-fold cross-validation within the training partition, fold-specific scaling, simple baselines, and variation across folds. |
| [05_model_mathematics.ipynb](notebooks/05_model_mathematics.ipynb) | Diabetes and synthetic data | Least-squares geometry, feature scaling, coefficient interpretation, and numerical checks of logistic regression gradients. |
| [06_extended_evaluation.ipynb](notebooks/06_extended_evaluation.ipynb) | Diabetes and Breast Cancer | Probability quality, ROC and calibration plots, threshold tradeoffs, and expanded cross-validation metrics. |
| [07_model_selection_and_optimization.ipynb](notebooks/07_model_selection_and_optimization.ipynb) | Diabetes, Breast Cancer and synthetic data | Ridge alpha selection, coefficient shrinkage, nested cross-validation, logistic optimization sensitivity and independent scikit-learn reference comparisons. |

| Model and dataset | Training / test rows | Original held-out result |
| --- | --- | --- |
| Linear Regression — Diabetes | 353 / 89 | R² **0.4526**, MSE **2900.1936**, RMSE **53.8534**, MAE **42.7941**. Training-mean baseline: MAE **64.0065**, RMSE **73.2225**. |
| Logistic Regression — Breast Cancer | 455 / 114 | Accuracy **96.49%** (110/114), macro F1 **0.9627**, malignant recall **0.9762**; confusion matrix `[[41, 1], [3, 69]]`. |

Five-fold development validation gives Diabetes R² **0.4804 ± 0.0457** and
Breast Cancer accuracy **0.9780 ± 0.0110**. These are means and sample fold
standard deviations (`ddof=1`), not confidence intervals. Fold-specific
scalers and baselines use fitting rows only. R², target-unit errors, and
classification accuracy describe different tasks and cannot be ranked directly.

Notebook 07 selects Ridge alpha 1 with validation RMSE 55.3742 versus 55.3946
for OLS; nested validation gives 55.4287 versus 55.3946, so the small initial
improvement does not establish a predictive advantage. The saved logistic
grid's lowest mean validation log loss is 0.0685 at rate 0.1 and 2,000 updates.
These are development analyses, not new tests on untouched populations.
V2 notebooks 08–15 use their own internal checks or unsupervised diagnostics,
as explained beside their saved figures and results.

## Repository guide

| Location | Contents |
| --- | --- |
| [`Update v2/src/mlforge/`](Update%20v2/src/mlforge/README.md) | V2 NumPy estimators, standardization, input contracts, and K-fold utilities |
| [`Update v2/notebooks/`](Update%20v2/notebooks/README.md) | Fifteen independent teaching notebooks |
| [`Update v2/tests/`](Update%20v2/tests/README.md) | V2 analytical, contract, reproducibility, and reference checks |
| [`Update v2/scripts/check_notebooks.py`](Update%20v2/scripts/check_notebooks.py) | Optional V2 notebook validation and execution |
| [`Update v2/docs/`](Update%20v2/docs/FINDINGS_AND_LIMITATIONS.md) | V2 data contracts, regression APIs, findings, and historical contributions |
| [`src/mlforge/`](src/mlforge/) and [`tests/`](tests/README.md) | Earlier package and test suite |
| [`notebooks/`](notebooks/README.md) | Seven earlier notebooks, preserved alongside V2 |
| [`docs/`](docs/DATASETS.md) | Earlier data and interpretation guides and historical project records |
| [`uv.lock`](uv.lock) and [`Update v2/uv.lock`](Update%20v2/uv.lock) | Separate locked environments for the two versions |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Root-package import checks and pytest on Ubuntu/Python 3.12 for pushes and PRs |

## Validation

The current suites pass **207 tests for the root package** and **253 tests for
V2**. These separate suites share historical tests. V2 also passes its existing
Ruff lint and format checks
and reaches **99.88% combined line/branch coverage** against its 97% gate.
These results were verified locally on Python 3.11.4 during this documentation update.

The workflow badge reports the root-package CI suite. V2 tests and style checks
are run locally using the commands above; the current GitHub Actions workflow
does not execute V2 tests or either notebook collection. The saved notebooks
can be read directly on GitHub, and notebook re-execution remains optional
when only explanations are being edited.

## Datasets, attribution and access

| Dataset | Source and access | Reuse information |
|---|---|---|
| Diabetes | [Original source](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html). Load with `sklearn.datasets.load_diabetes(as_frame=True, scaled=False)`. | The bundled description cites Efron, Hastie, Johnstone and Tibshirani (2004). We could not establish an explicit dataset-specific redistribution license from the cited documentation. The repository contains loader calls and analysis outputs. |
| Wisconsin Diagnostic Breast Cancer | [UCI record and citation](https://doi.org/10.24432/C5DW2B). Load with `sklearn.datasets.load_breast_cancer(as_frame=True)`. | UCI lists CC BY 4.0. Dataset citation: Wolberg, Mangasarian, Street & Street (1993), UCI Machine Learning Repository. The notebooks use the scikit-learn version and its class encoding. |

See [dataset contracts](Update%20v2/docs/DATASETS.md) for feature meanings, sampling boundaries and label conventions. Numerical derivative and solver checks use deterministic synthetic data constructed in their cells or test functions.

## Known limitations

The original project holdouts have already been examined. The later supervised experiments choose settings within development folds and report performance on a separate internal check. Its population overlaps earlier exploratory work. Differences across these splits do not establish generalization to another clinic or collection period. The selected settings, fold variability and internal-check comparisons are calculated in the notebooks. See [findings and limitations](Update%20v2/docs/FINDINGS_AND_LIMITATIONS.md).

KNN is sensitive to scaling, trees to sample composition, and the network to initialization and update budget. Random-forest vote fractions need calibration before interpretation as risks. PCA can discard low-variance biological signals. The clustering examples use a two-dimensional projection. Euclidean distances and density thresholds therefore describe that particular representation.

Logistic Regression is binary, unregularized, and uses a fixed iteration
budget. Its training loss can keep falling on separable data as weights grow;
that does not establish calibrated probabilities or generalization. The
examples are educational and do not validate clinical use.

## Contributions and repository history

The five members are **Xin, Huishan, Sandy, Jenny, and Freya**. Git history
records Xin's package, original models, tests and notebooks; Huishan's evaluation
and notebook explanations; Sandy's reference tests and GitHub Actions; Jenny's
cross-validation and mathematics work; and Freya's README and project guidance.
The [original contribution record](docs/FINAL_INTEGRATION.md#verified-contributions)
and [V2 historical record](Update%20v2/docs/FINAL_INTEGRATION.md) provide commit evidence.

The repository preserves [cross-validation PR #1](https://github.com/xinnnma/Cmor-Proj/pull/1),
[integration PR #2](https://github.com/xinnnma/Cmor-Proj/pull/2), and subsequent
team commits and PRs. Historical audit counts describe their dated snapshots;
the inventories and verified counts on this homepage describe the current tree.

## Code and data terms

See the [V2 code terms](Update%20v2/LICENSE) and
[dataset access and terms](Update%20v2/data/README.md). The repository remains
[xinnnma/Cmor-Proj](https://github.com/xinnnma/Cmor-Proj); the project and
Python package names are MLForge and `mlforge`.
