# Package tests

Run `uv run --locked pytest -q` from the root. Use `uv run --locked pytest --collect-only -q --no-cov` to inspect individual parameterized cases.

| Files | Evidence |
|---|---|
| `test_linear_regression.py`, `test_logistic_regression.py` | Exact fits, probabilities, losses, overflow, parameter validation, refitting and unfitted calls |
| `test_reference_consistency.py`, `test_additional_mathematics.py` | Independent numerical calculations, least-squares geometry and gradient updates |
| `test_ridge_regression.py`, `test_added_features.py` | Ridge solutions, scaling, leakage boundaries and reproducible splits |
| `test_contracts.py` and the individual neighbor, network, tree, ensemble, PCA, clustering and logistic reference test modules | Hidden-layer finite differences, XOR, nearest-neighbor ties, both tree splits, forest votes, boosting residuals, PCA reconstruction, centroid inertia and DBSCAN core/border/noise |

scikit-learn is used as an independent reference in selected tests. The runtime package uses NumPy. Partition comparisons are label-invariant where label IDs are arbitrary.

The test command measures branch and line coverage of the installed package, with a combined minimum of 97%. Add `--cov-report=term-missing` to inspect missed paths.
