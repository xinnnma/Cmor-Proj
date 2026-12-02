# MLForge

MLForge is a NumPy machine-learning package for a Rice CMOR 438 / INDE 577 group project. The notebooks ask how well baseline health measurements predict later diabetes progression, how reliably cell measurements distinguish malignant specimens, and which structure survives when diagnosis labels are withheld. They connect model equations to reusable implementations, compare against simple baselines, and examine errors and variability.

## Install and run

The package supports Python 3.11 or newer. The workflow uses Python 3.12 and the committed uv lockfile. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), extract this archive or clone the [team repository](https://github.com/xinnnma/Cmor-Proj), then open a terminal in the directory containing `pyproject.toml`.

```bash
uv sync --locked --dev --python 3.12
uv run --locked pytest -q
uv run --locked ruff check src tests scripts
uv run --locked ruff format --check src tests scripts
uv run --locked python scripts/check_notebooks.py
```

Open any notebook in VS Code or Jupyter using the project's Python environment and choose **Restart Kernel and Run All**. Each notebook runs independently. The command above validates and executes every notebook in a fresh Jupyter kernel process. To save regenerated copies elsewhere, append `--output-dir executed` to the final command. All data come with scikit-learn after the locked installation.

## Required algorithms and teaching notebooks

| Topic | Package class and source | Primary notebook | Implemented behavior |
|---|---|---|---|
| Linear regression | [`LinearRegression`](src/mlforge/linear_regression.py) | [02_linear_regression](notebooks/02_linear_regression.ipynb) | Minimum squared residuals via a least-squares solve. |
| Logistic regression | [`LogisticRegression`](src/mlforge/logistic_regression.py) | [03_logistic_regression](notebooks/03_logistic_regression.ipynb) | Binary cross-entropy via batch gradient descent. |
| Neural network | [`MLPClassifier`](src/mlforge/neural_network.py) | [08_neighbors_and_neural_networks](notebooks/08_neighbors_and_neural_networks.ipynb) | One tanh hidden layer, binary output and explicit backpropagation. |
| K-nearest neighbors | [`KNeighborsClassifier`](src/mlforge/neighbors.py) | [08_neighbors_and_neural_networks](notebooks/08_neighbors_and_neural_networks.ipynb) | Euclidean search, numeric labels and majority vote. |
| Classification tree | [`DecisionTreeClassifier`](src/mlforge/trees.py) | [09_trees_and_ensembles](notebooks/09_trees_and_ensembles.ipynb) | Threshold splits minimize weighted Gini impurity. |
| Regression tree | [`DecisionTreeRegressor`](src/mlforge/trees.py) | [09_trees_and_ensembles](notebooks/09_trees_and_ensembles.ipynb) | Threshold splits minimize within-child squared error. |
| Random forest | [`RandomForestClassifier`](src/mlforge/ensembles.py) | [09_trees_and_ensembles](notebooks/09_trees_and_ensembles.ipynb) | Bootstrap trees, per-node feature sampling and majority vote. |
| Additional ensemble | [`GradientBoostingRegressor`](src/mlforge/ensembles.py) | [09_trees_and_ensembles](notebooks/09_trees_and_ensembles.ipynb) | Add shallow regression trees fitted to successive residuals. |
| PCA | [`PCA`](src/mlforge/decomposition.py) | [10_pca_and_clustering](notebooks/10_pca_and_clustering.ipynb) | Training-mean centering and singular-vector projection. |
| K-means | [`KMeans`](src/mlforge/clustering.py) | [10_pca_and_clustering](notebooks/10_pca_and_clustering.ipynb) | Alternate assignment and centroid updates; select minimum inertia over restarts. |
| DBSCAN | [`DBSCAN`](src/mlforge/clustering.py) | [10_pca_and_clustering](notebooks/10_pca_and_clustering.ipynb) | Core-neighborhood expansion, border membership and noise. |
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
| `notebooks/` | Ten independent, executed teaching notebooks |
| `tests/` | Analytical examples, edge cases, contracts, reproducibility and reference comparisons |
| `scripts/check_notebooks.py` | Fresh-kernel execution and notebook-format validation |
| `.github/workflows/ci.yml` | Locked clean install, tests, lint, formatting and notebook execution on pushes and PRs |
| `docs/` | Data dictionary, model interpretation, rubric evidence and original team contribution records |

## Datasets, attribution and access

| Dataset | Source and access | Reuse information |
|---|---|---|
| Diabetes | [Original source](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html). Load with `sklearn.datasets.load_diabetes(as_frame=True, scaled=False)`. | The bundled description cites Efron, Hastie, Johnstone and Tibshirani (2004). We could not establish an explicit dataset-specific redistribution license from the cited documentation. The archive contains loader calls and analysis outputs. |
| Wisconsin Diagnostic Breast Cancer | [UCI record and citation](https://doi.org/10.24432/C5DW2B). Load with `sklearn.datasets.load_breast_cancer(as_frame=True)`. | UCI lists CC BY 4.0. Dataset citation: Wolberg, Mangasarian, Street & Street (1993), UCI Machine Learning Repository. The notebooks use the scikit-learn version and its class encoding. |

See [dataset contracts](docs/DATASETS.md) for feature meanings, sampling boundaries and label conventions. Numerical derivative and solver checks use deterministic synthetic data constructed in their cells or test functions.

## Evaluation and limitations

The original holdouts have already been inspected. Subsequent comparisons use development rows only, with preprocessing fitted inside each training fold. Notebook 10 is a descriptive clustering study and measures stability by refitting on subsamples. Across five development folds, the forest gained 2.40 percentage points of balanced accuracy over a single classification tree. Boosting lowered diabetes MAE by 3.08 target units relative to a single regression tree. Random-row folds cannot establish transfer to a new clinic, time period or population. Class-level recall and descriptive subgroup comparisons have limited precision.

The neural network targets binary labels and uses fixed-budget gradient descent. Greedy trees can be unstable; tree predictions have limited extrapolation. KNN and density clustering depend on feature scaling. The brute-force neighborhood searches are intended for small teaching datasets. Clusters can be sensitive to projection and radius. Further interpretation appears in [findings and limitations](docs/FINDINGS_AND_LIMITATIONS.md).

## Contributions and submission evidence

The original team members are Xin, Huishan, Sandy, Jenny and Freya. See the [historical contribution record](docs/FINAL_INTEGRATION.md) for the work documented in the supplied project and [rubric evidence](docs/FINAL_AUDIT.md) for this revision. Current-branch review and the hosted Actions result must be recorded on the team's real repository.
