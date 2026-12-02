"""Analytical examples, reference comparisons and API contracts."""

import numpy as np
from sklearn.linear_model import LogisticRegression as ReferenceLogistic

from mlforge import (
    LogisticRegression,
)


def test_logistic_independent_solver_on_nonseparable_data():
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(100, 3))
    p = 1 / (1 + np.exp(-x[:, 0]))
    y = rng.binomial(1, p)
    custom = LogisticRegression(0.2, 1500).fit(x, y)
    reference = ReferenceLogistic(C=np.inf, tol=1e-12, max_iter=500).fit(x, y)
    np.testing.assert_allclose(
        custom.predict_proba(x), reference.predict_proba(x), atol=1e-6
    )
