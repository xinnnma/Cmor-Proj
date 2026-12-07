# Final-project rubric evidence

| Section | Points | Evidence in this revision |
|---|---:|---|
| Package | 30 | The [algorithm matrix](../README.md#required-algorithms-and-teaching-notebooks) identifies each class, source and primary notebook, including both tree tasks. Core learning behavior is implemented using NumPy. Public APIs describe objectives, inputs and fitted state. |
| Applied teaching | 25 | Fifteen [notebooks](../notebooks/README.md) cover research questions, data, figures, mathematics, package imports, metrics, interpretation and limitations. Supervised comparisons share fold boundaries; clustering uses stability and noise diagnostics. |
| Testing | 15 | Run the [package tests](../tests/README.md) for analytical answers, negative cases, shape and fitted-state contracts, seed repeatability and external references. |
| Engineering | 10 | On pushes and pull requests, [GitHub Actions](../.github/workflows/ci.yml) installs locked dependencies, checks package imports, runs `pytest -q`, and executes the teaching notebooks on Python 3.12. The [README](../README.md#install-and-run) lists local commands for linting, formatting checks, and rerunning the notebooks. The ZIP includes the lockfile and excludes environments and caches. |
| Documentation | 10 | The [README](../README.md) contains setup, run instructions, the algorithm mapping, package layout, data terms, and limitations. |
| Evaluation | 5 | [Data contracts](DATASETS.md) document provenance and sampling. Notebooks 04, 06–15 cover fold-local preprocessing, baselines, class recall, subgroup sizes, variability, and evaluation limitations. |
| Collaboration | 5 | [Original contribution evidence](FINAL_INTEGRATION.md) records named work, branches and PRs. The historical integration record links its pull requests. |

| Method | Example of independent correctness evidence |
|---|---|
| Least squares and Ridge | Exact straight line, least-squares residual orthogonality, closed-form Ridge solution |
| Logistic regression | Two-step hand update, numerical gradients, independent unregularized solver probabilities |
| Neural network | Finite differences of every weight and bias on a tiny problem, plus fitted nonlinear XOR outputs |
| KNN | Hand-verified ties at the distance cutoff, majority ties and scikit-learn predictions |
| CART | Known optimal root split, leaf value, constant-feature and minimum-leaf-size cases; regression stump reference |
| Forest | Per-class vote fractions and manual vote across the learned trees, evidence of tree diversity and repeated-seed predictions |
| Gradient boosting | Hand-computed first residuals and predictions after shrinkage |
| PCA | Canonical component signs, known rank-one dataset, sample variance and held-out reconstruction compared with independent PCA |
| K-means | Known centroids, exact inertia and consistency between fitting labels and prediction |
| DBSCAN | Exact core indices, border assignments and noise; label-invariant reference comparison |
