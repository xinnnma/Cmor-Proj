# Interpreting the evidence

| Question | Where to read the measured result | Interpretation |
|---|---|---|
| Can baseline features predict one-year progression? | [02_linear_regression](../notebooks/02_linear_regression.ipynb) and [04_cross_validation](../notebooks/04_cross_validation.ipynb) | Compare errors with the training-mean baseline and inspect residuals and fold variability. |
| Which malignant specimens does a classifier miss? | [03_logistic_regression](../notebooks/03_logistic_regression.ipynb) and [06_extended_evaluation](../notebooks/06_extended_evaluation.ipynb) | Read malignant recall with the confusion matrix, calibration diagnostics and class counts. |
| Does extra flexibility help? | [08_knn](../notebooks/08_knn.ipynb), [09_neural_network](../notebooks/09_neural_network.ipynb) and [10_trees](../notebooks/10_trees.ipynb) | Compare selected models on the internal check after choosing settings on development folds. |
| When is aggregation worthwhile? | [11_random_forest](../notebooks/11_random_forest.ipynb) and [12_gradient_boosting](../notebooks/12_gradient_boosting.ipynb) | Use vote calibration and the staged validation curve to interpret the accuracy or error changes. |
| Which groups survive compression? | [13_pca](../notebooks/13_pca.ipynb), [14_kmeans](../notebooks/14_kmeans.ipynb) and [15_dbscan](../notebooks/15_dbscan.ipynb) | Read reconstruction error alongside group stability and the proportion of points excluded as noise. |

Each new algorithm notebook computes its conclusion from its own executed results. The same development sample supports several related experiments. Selection can favor settings that performed well by chance. Fold standard deviations measure split sensitivity; overlapping fitting rows limit independence. Sampling information is too limited to establish deployment performance. Diagnosis cannot establish a clinical use for a cluster, and the diabetes subgroup comparison does not identify a cause of observed error differences.
