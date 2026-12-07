# Teaching notebooks

Open a notebook with the project environment and run every cell from a fresh kernel. Follow the [setup instructions](../README.md#install-and-run). Each example can be executed independently.

## Reading PCA, K-means and DBSCAN together

Start with [PCA](13_pca.ipynb) to see how many directions are needed to reconstruct the original measurements. Seven components meet the 90% variance target. The clustering notebooks deliberately use two components so the groups can be plotted.

On that two-dimensional representation, [K-means](14_kmeans.ipynb) assigns every specimen to a center and selects two groups by silhouette. [DBSCAN](15_dbscan.ipynb) connects points through dense neighborhoods and can leave specimens unassigned. It finds one cluster at the working radius and six at a smaller radius. Together, the results show how the grouping depends on the algorithm and its settings. Read the variance retained, subsample agreement and noise fraction alongside the cluster counts.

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
