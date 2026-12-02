# Final-project rubric evidence

| Section | Points | Evidence in this revision |
|---|---:|---|
| Package | 30 | The [algorithm matrix](../README.md#required-algorithms-and-teaching-notebooks) identifies each class, source and primary notebook, including both tree tasks. Core learning behavior is implemented using NumPy. Public APIs describe objectives, inputs and fitted state. |
| Applied teaching | 25 | Ten [notebooks](../notebooks/README.md) cover research questions, data, figures, mathematics, package imports, metrics, interpretation and limitations. Supervised comparisons share fold boundaries; clustering uses stability and noise diagnostics. |
| Testing | 15 | Run the [package tests](../tests/README.md) for analytical answers, negative cases, shape and fitted-state contracts, seed repeatability and external references. |
| Engineering | 10 | The [workflow](../.github/workflows/ci.yml) triggers on push and pull requests, installs the locked environment, runs tests, checks lint and formatting, and executes all notebooks. The ZIP includes the lockfile and excludes environments and caches. |
| Documentation | 10 | The [README](../README.md) contains setup, run instructions, the algorithm mapping, package layout, data terms, and limitations. |
| Evaluation | 5 | [Data contracts](DATASETS.md) document provenance and sampling. Notebooks 04, 06–10 cover fold-local preprocessing, baselines, class recall, subgroup sizes, variability, and evaluation limitations. |
| Collaboration | 5 | [Original contribution evidence](FINAL_INTEGRATION.md) records named work, branches and PRs. The latest hosted review, commit history and Actions result must be verified on GitHub. |

## Final repository handoff

Apply this archive over a branch of the team's existing repository so the original history remains attached. Review changes with `git diff --stat` and `git diff --check`. Open a pull request that explains the changes, the tests run, and a representative result. Ask another contributor to inspect a mathematical implementation and its corresponding notebook. Link the resulting review and passing Actions run on the submission commit before merging. Record individual contributions according to the work actually performed and course rules on assisted work.

## Verification details

The local checks use Python 3.12 and the committed lockfile. The unit suite collects 246 cases. The ten notebooks contain 21 rendered figures. The workflow repeats the same tests, checks Ruff lint and formatting, and executes all notebook cells; the notebook checker also validates the saved notebook format.

| Method | Example of independent correctness evidence |
|---|---|
| Least squares and Ridge | Exact straight line, least-squares residual orthogonality, closed-form Ridge solution |
| Logistic regression | Two-step hand update, numerical gradients, independent unregularized solver probabilities |
| Neural network | Finite differences of every weight and bias on a tiny problem, plus fitted nonlinear XOR outputs |
| KNN | Hand-verified ties at the distance cutoff, majority ties and scikit-learn predictions |
| CART | Known optimal root split, leaf value, constant-feature and minimum-leaf-size cases; regression stump reference |
| Forest | Manual vote across the learned trees, evidence of tree diversity and repeated-seed predictions |
| Gradient boosting | Hand-computed first residuals and predictions after shrinkage |
| PCA | Known rank-one dataset, sample variance and held-out reconstruction compared with independent PCA |
| K-means | Known centroids, exact inertia and consistency between fitting labels and prediction |
| DBSCAN | Exact core indices, border assignments and noise; label-invariant reference comparison |

The ZIP can demonstrate the implementation and repeatable validation. It cannot establish who independently authored each change, supply genuine teammate review, or confer an instructor-awarded score.
