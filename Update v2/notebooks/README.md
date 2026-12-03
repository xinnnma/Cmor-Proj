# Teaching notebooks

These are the **fifteen V2 notebooks**. Follow the [official setup instructions](../../README.md#install-and-run), install from `Update v2/`, and select **`Update v2/.venv`** as the notebook kernel. Each example is independent and includes saved results, so re-execution is optional when reading or editing explanations.

The [seven earlier notebooks](../../notebooks/README.md) remain in the repository with their own root environment. They share the original workflow but do not include the V2-only algorithms below.

| Notebook | Question or technique |
|---|---|
| [01_data_exploration](01_data_exploration.ipynb) | Explore diabetes features, missingness and associations; scale on training rows using the package scaler. |
| [02_linear_regression](02_linear_regression.ipynb) | Compare least squares with a training-mean baseline; interpret MAE, R² and residuals. |
| [03_logistic_regression](03_logistic_regression.ipynb) | Classify specimens with logistic regression; read class-specific errors and training loss. |
| [04_cross_validation](04_cross_validation.ipynb) | Test whether results survive different development folds using fold-local scaling and baselines. |
| [05_model_mathematics](05_model_mathematics.ipynb) | Relate singular values, conditioning and gradient checks to model behavior. |
| [06_extended_evaluation](06_extended_evaluation.ipynb) | Examine probability calibration, threshold tradeoffs and out-of-fold subgroup errors. |
| [07_model_selection_and_optimization](07_model_selection_and_optimization.ipynb) | Tune Ridge using nested validation; compare optimization settings and reference solvers. |
| [08_knn](08_knn.ipynb) | Select neighborhood size and measure minority-class recall. |
| [09_neural_network](09_neural_network.ipynb) | Compare hidden widths, inspect training loss and evaluate a linear baseline. |
| [10_trees](10_trees.ipynb) | Evaluate classification and regression tree depths using train and validation curves. |
| [11_random_forest](11_random_forest.ipynb) | Compare forest sizes and inspect ROC, vote calibration and Brier score. |
| [12_gradient_boosting](12_gradient_boosting.ipynb) | Trace fitting and validation MAE along the residual boosting path. |
| [13_pca](13_pca.ipynb) | Study all 30 singular directions, variance retention and reserved-row reconstruction. |
| [14_kmeans](14_kmeans.ipynb) | Select k by silhouette, inspect inertia and test subsample stability. |
| [15_dbscan](15_dbscan.ipynb) | Use eighth-neighbor distances to select a radius; inspect noise, group counts and stability. |

## Suggested reading paths

Read **01–04** for data preparation, regression, binary classification, and fold
variability. Continue with **05–07** to connect the equations to numerical checks,
probability diagnostics, and model selection. Read **08–12** for more flexible
supervised models, then **13–15** for compression and grouping without diagnosis
labels in the fit.

Every dataset is bundled with scikit-learn after installation. The
[data contracts](../docs/DATASETS.md) explain that the Diabetes target measures
progression one year after baseline, while Breast Cancer labels are
**0 = malignant, 1 = benign**. The unsupervised notebooks describe measurements
and groups rather than predicting those labels.

## Read each result with its evaluation design

| Notebooks | What the saved results describe |
| --- | --- |
| 01–04 | Training-only exploration, the original 80/20 holdout results, and validation folds within the original training partitions. Repeating a viewed holdout reproduces a result rather than creating a new test. |
| 05–07 | Numerical checks, development-only probability and cross-validation diagnostics, and nested selection. V2 notebook 06 also compares out-of-fold errors across recorded sex codes. |
| 08–12 | Settings selected on fitting-row folds, followed by an internal check within the original development partition. Classification uses 341 fitting / 114 check rows; regression uses 264 / 89. |
| 13 | PCA fitted on 341 development rows and reconstruction checked on a separate 114 rows; the 90% variance criterion uses fitting data only. |
| 14–15 | Descriptive clustering of 455 development rows in two principal components, with scaling and PCA refitted during subsample stability checks. Diagnosis is excluded from clustering. |

Fold spreads and subsample agreement measure sensitivity to these procedures;
they do not establish clinical usefulness or transfer to another population.
The two-dimensional clustering representation retains 63.4% of standardized
variance, so stable groups do not imply that the omitted directions are irrelevant.

## Optional re-execution

From `Update v2/`, run:

```bash
uv run --locked python scripts/check_notebooks.py
```

This validates and executes the fifteen V2 notebooks independently without
replacing saved files. Add `--output-dir executed` to retain regenerated copies.
The repository's current GitHub Actions workflow tests the root package only;
this notebook runner is a local command.
