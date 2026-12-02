"""Analytical examples, reference comparisons and API contracts."""

import numpy as np
import pytest

from mlforge import (
    MLPClassifier,
)


def test_network_backprop_all_parameters():
    x = np.array([[0.2, -0.5], [0.7, 0.1], [-0.3, 0.9]])
    y = np.array([0, 1, 1])
    rng = np.random.default_rng(4)
    params = [rng.normal(size=s) for s in [(2, 3), (3,), (3,), ()]]
    _, gradients = MLPClassifier._loss_grad(x, y, *params)
    for param, grad in zip(params, gradients):
        for idx in np.ndindex(param.shape):
            original = param[idx]
            param[idx] = original + 1e-6
            plus = MLPClassifier._loss_grad(x, y, *params)[0]
            param[idx] = original - 1e-6
            minus = MLPClassifier._loss_grad(x, y, *params)[0]
            param[idx] = original
            assert grad[idx] == pytest.approx((plus - minus) / 2e-6, abs=1e-7)


def test_network_learns_nonlinear_xor():
    x = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    y = [0, 1, 1, 0]
    m = MLPClassifier(8, 0.2, 800, 42).fit(x, y)
    np.testing.assert_equal(m.predict(x), y)
    p = m.predict_proba(x)
    assert p.shape == (4, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert m.loss_history_[-1] < m.loss_history_[0]
    with pytest.raises(ValueError):
        m.fit(x, [0, 1, 2, 0])


def test_one_class_and_nonfinite_update():
    with pytest.raises(ValueError, match="both"):
        MLPClassifier().fit([1, 2], [0, 0])
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="Nonfinite"):
        x = np.random.default_rng(91).normal(size=(20, 3))
        MLPClassifier(64, 1.79e308, 30).fit(x, np.arange(20) % 2)
