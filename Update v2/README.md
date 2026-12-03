# MLForge

[Official repository homepage](../README.md) · [V2 notebook reading guide](notebooks/README.md)

[![Project checks](https://github.com/xinnnma/Cmor-Proj/actions/workflows/ci.yml/badge.svg)](https://github.com/xinnnma/Cmor-Proj/actions/workflows/ci.yml)

MLForge is a NumPy machine-learning package for a Rice CMOR 438 / INDE 577 group project. The notebooks ask how well baseline health measurements predict later diabetes progression, how reliably cell measurements distinguish malignant specimens, and which structure survives when diagnosis labels are withheld. They connect model equations to reusable implementations, compare against simple baselines, and examine errors and variability.

## Install and run

The V2 package supports Python 3.11 or newer. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone the [team repository](https://github.com/xinnnma/Cmor-Proj), and run these commands from **`Update v2/`**, which contains this version's `pyproject.toml`. From the repository root, use `cd "Update v2"` first. Its `.venv` is separate from the earlier root package's environment.

```bash
uv sync --locked --dev
uv run --locked pytest -q
uv run --locked ruff check src tests scripts
uv run --locked ruff format --check src tests scripts
```

Open a V2 notebook in VS Code using **`Update v2/.venv`** and choose **Restart Kernel and Run All** when re-execution is needed. Each notebook runs independently. To deliberately validate and execute all fifteen, run `uv run --locked python scripts/check_notebooks.py` from this directory. It leaves saved files untouched; append `--output-dir executed` to save regenerated copies elsewhere. All data come with scikit-learn after the locked installation.

The current V2 suite passes **253 tests** with **99.88% combined line/branch coverage**, and its Ruff lint and format checks pass. These checks were verified locally on Python 3.11.4. The linked GitHub workflow tests the **earlier root package on Python 3.12**; it does not run V2 tests, lint, formatting, or notebook execution.

## Required algorithms and teaching notebooks

| Topic | Package class and source | Primary notebook | Implemented behavior |
|---|---|---|---|
| Linear regression | [`LinearRegression`](src/mlforge/linear_regression.py) | [02_linear_regression](notebooks/02_linear_regression.ipynb) | Minimum squared residuals via a least-squares solve. |
| Logistic regression | [`LogisticRegression`](src/mlforge/logistic_regression.py) | [03_logistic_regression](notebooks/03_logistic_regression.ipynb) | Binary cross-entropy via batch gradient descent. |
| Neural network | [`MLPClassifier`](src/mlforge/neural_network.py) | [09_neural_network](notebooks/09_neural_network.ipynb) | One tanh hidden layer, binary output and explicit backpropagation. |
| K-nearest neighbors | [`KNeighborsClassifier`](src/mlforge/neighbors.py) | [08_knn](notebooks/08_knn.ipynb) | Euclidean search, numeric labels and majority vote. |
| Classification tree | [`DecisionTreeClassifier`](src/mlforge/trees.py) | [10_trees](notebooks/10_trees.ipynb) | Threshold splits minimize weighted Gini impurity. |
| Regression tree | [`DecisionTreeRegressor`](src/mlforge/trees.py) | [10_trees](notebooks/10_trees.ipynb) | Threshold splits minimize within-child squared error. |
| Random forest | [`RandomForestClassifier`](src/mlforge/ensembles.py) | [11_random_forest](notebooks/11_random_forest.ipynb) | Bootstrap trees, per-node feature sampling and majority vote. |
| Additional ensemble | [`GradientBoostingRegressor`](src/mlforge/ensembles.py) | [12_gradient_boosting](notebooks/12_gradient_boosting.ipynb) | Add shallow regression trees fitted to successive residuals. |
| PCA | [`PCA`](src/mlforge/decomposition.py) | [13_pca](notebooks/13_pca.ipynb) | Training-mean centering and singular-vector projection. |
| K-means | [`KMeans`](src/mlforge/clustering.py) | [14_kmeans](notebooks/14_kmeans.ipynb) | Alternate assignment and centroid updates; select minimum inertia over restarts. |
| DBSCAN | [`DBSCAN`](src/mlforge/clustering.py) | [15_dbscan](notebooks/15_dbscan.ipynb) | Core-neighborhood expansion, border membership and noise. |
| Supplemental Ridge regression | [`RidgeRegression`](src/mlforge/ridge_regression.py) | [07_model_selection_and_optimization](notebooks/07_model_selection_and_optimization.ipynb) | Squared loss plus an L2 penalty with an unpenalized intercept. |

Notebook 01 introduces the data and the project scaler. Notebook 04 examines variation across folds, 05 checks model mathematics, and 06 investigates probability quality, threshold tradeoffs and subgroup behavior. Notebook 07 adds nested model selection and independent numerical references. See the [complete reading guide](notebooks/README.md) and [regression API examples](docs/REGRESSION_API.md).

## Package use

```python
from mlforge import DecisionTreeRegressor

model = DecisionTreeRegressor(max_depth=1).fit([[0], [1], [2], [3]], [2, 2, 8, 8])
assert model.predict([[0.5], [2.5]]).tolist() == [2.0, 8.0]
```

Supervised models expose `fit(X, y)` and `predict(X)`. Their `score(X, y)` methods compute accuracy for classifiers and R² for regressors. Supply a finite numeric feature matrix and a one-dimensional numeric target. A one-dimensional feature input means multiple observations of a single feature. PCA provides projection and reconstruction. K-means predicts assignments for new rows. DBSCAN provides fitting-row labels through `fit_predict`. Class and method docstrings describe the fitted attributes, parameters, return shapes and applicable random seeds.

## Repository guide

| Location | Contents |
|---|---|
| `src/mlforge/` | NumPy estimators, input checks, standardization and K-fold utilities |
| `notebooks/` | Fifteen independent, executed teaching notebooks |
| `tests/` | Analytical examples, edge cases, contracts, reproducibility and reference comparisons |
| `scripts/check_notebooks.py` | Fresh-kernel execution and notebook-format validation |
| [`../.github/workflows/ci.yml`](../.github/workflows/ci.yml) | Root-package locked install, import checks and tests on pushes and PRs; run the V2 checks above locally |
| `docs/` | Data dictionary, model interpretation, rubric evidence and original team contribution records |

## Datasets, attribution and access

| Dataset | Source and access | Reuse information |
|---|---|---|
| Diabetes | [Original source](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html). Load with `sklearn.datasets.load_diabetes(as_frame=True, scaled=False)`. | The bundled description cites Efron, Hastie, Johnstone and Tibshirani (2004). We could not establish an explicit dataset-specific redistribution license from the cited documentation. The archive contains loader calls and analysis outputs. |
| Wisconsin Diagnostic Breast Cancer | [UCI record and citation](https://doi.org/10.24432/C5DW2B). Load with `sklearn.datasets.load_breast_cancer(as_frame=True)`. | UCI lists CC BY 4.0. Dataset citation: Wolberg, Mangasarian, Street & Street (1993), UCI Machine Learning Repository. The notebooks use the scikit-learn version and its class encoding. |

See [dataset contracts](docs/DATASETS.md) for feature meanings, sampling boundaries and label conventions. Numerical derivative and solver checks use deterministic synthetic data constructed in their cells or test functions.

## Known limitations

The original project holdouts have already been examined. The later supervised experiments choose settings within development folds and report performance on a separate internal check. Its population overlaps earlier exploratory work. Differences across these splits do not establish generalization to another clinic or collection period. The selected settings, fold variability and internal-check comparisons are calculated in the notebooks. See [findings and limitations](docs/FINDINGS_AND_LIMITATIONS.md).

KNN is sensitive to scaling, trees to sample composition, and the network to initialization and update budget. Random-forest vote fractions need calibration before interpretation as risks. PCA can discard low-variance biological signals. The clustering examples use a two-dimensional projection. Euclidean distances and density thresholds therefore describe that particular representation.

## Contributions and repository history

The team members are Xin, Huishan, Sandy, Jenny and Freya. The [contribution record](docs/FINAL_INTEGRATION.md) documents the earlier work, including [the original cross-validation PR](https://github.com/xinnnma/Cmor-Proj/pull/1), [integration PR #2](https://github.com/xinnnma/Cmor-Proj/pull/2), and [its historical Actions run](https://github.com/xinnnma/Cmor-Proj/actions/runs/43525352870). The workflow badge links to subsequent hosted root-package checks. See the [official homepage](../README.md#contributions-and-repository-history) for current navigation and group attribution.

## Code and data terms

See [LICENSE](LICENSE) for the project code and [dataset access and terms](data/README.md) for the teaching data.
