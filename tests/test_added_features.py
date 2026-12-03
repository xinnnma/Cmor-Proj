"""Tests for new algorithms, edge cases, and leakage-safe evaluation."""

import numpy as np
import pytest

from mlforge.model_selection import cross_val_score, kfold_indices
from mlforge.preprocessing import StandardScaler
from mlforge.ridge_regression import RidgeRegression


def test_ridge_exact_line():
    x = np.arange(12.0).reshape(-1, 1)
    model = RidgeRegression(alpha=0).fit(x, 3 * x[:, 0] + 7)
    np.testing.assert_allclose(model.coef_, [3.0], atol=1e-10)
    assert model.intercept_ == pytest.approx(7)
    assert model.score(x, 3 * x[:, 0] + 7) == pytest.approx(1)


def test_ridge_matches_closed_form():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 4))
    y = rng.normal(size=40)
    alpha = 2.0
    centered_x = x - x.mean(axis=0)
    centered_y = y - y.mean()
    reference = np.linalg.solve(
        centered_x.T @ centered_x + alpha * np.eye(4), centered_x.T @ centered_y
    )
    model = RidgeRegression(alpha=alpha).fit(x, y)
    np.testing.assert_allclose(model.coef_, reference, atol=1e-10)
    assert model.intercept_ == pytest.approx(y.mean() - x.mean(axis=0) @ reference)


def test_ridge_regularization_shrinks_norm():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(50, 4))
    y = x @ np.array([1.0, -2.0, 0.4, 0.9]) + rng.normal(size=50)
    assert np.linalg.norm(RidgeRegression(alpha=500).fit(x, y).coef_) < np.linalg.norm(
        RidgeRegression(alpha=0).fit(x, y).coef_
    )


def test_ridge_collinear():
    x = np.arange(1.0, 11.0)[:, None]
    x = np.c_[x, 2 * x]
    m = RidgeRegression(alpha=0).fit(x, x[:, 0])
    np.testing.assert_allclose(m.predict(x), x[:, 0], atol=1e-10)


def test_ridge_without_intercept():
    x = np.arange(1.0, 11.0)
    m = RidgeRegression(alpha=0, fit_intercept=False).fit(x, 4 * x)
    assert m.intercept_ == 0
    np.testing.assert_allclose(m.coef_, [4], atol=1e-10)


@pytest.mark.parametrize("alpha", [-1, np.nan, np.inf, "1", True, 1j])
def test_bad_alpha(alpha):
    with pytest.raises(ValueError):
        RidgeRegression(alpha=alpha)


@pytest.mark.parametrize(
    "x,y",
    [
        (np.array([[1.0], [np.nan]]), [1.0, 2.0]),
        ([[1], [2]], [1]),
        ([[1], [2]], [1 + 1j, 2]),
        ([], []),
    ],
)
def test_bad_training_data(x, y):
    with pytest.raises(ValueError):
        RidgeRegression().fit(x, y)


def test_ridge_unfitted_and_shape_errors():
    with pytest.raises(RuntimeError):
        RidgeRegression().predict([[1]])
    m = RidgeRegression().fit([[1, 2], [2, 3], [3, 4]], [2, 3, 4])
    with pytest.raises(ValueError):
        m.predict([[1]])


def test_ridge_constant_target_score_undefined():
    m = RidgeRegression().fit([1, 2, 3], [1, 1, 1])
    with pytest.raises(ValueError):
        m.score([1, 2, 3], [1, 1, 1])


def test_scaler_matches_population_statistics():
    x = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
    m = StandardScaler().fit(x)
    z = m.transform(x)
    np.testing.assert_allclose(z[:, 0].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(z[:, 0].std(), 1, atol=1e-12)
    np.testing.assert_allclose(z[:, 1], 0, atol=1e-12)
    np.testing.assert_allclose(m.inverse_transform(z), x)


def test_scaler_requires_fit_and_correct_features():
    with pytest.raises(RuntimeError):
        StandardScaler().transform([[1.0]])
    with pytest.raises(ValueError):
        StandardScaler().fit([[1.0, 2.0], [3.0, 4.0]]).transform([[1.0]])


@pytest.mark.parametrize("a,b", [(2, 3), (10, 1), (10, 11), (True, 2), (10, 2.5)])
def test_invalid_fold_configuration(a, b):
    with pytest.raises(ValueError):
        list(kfold_indices(a, b))


def test_kfold_test_partition_exactly_once():
    splits = list(kfold_indices(23, 5, shuffle=True, random_state=99))
    tests = np.concatenate([test for _, test in splits])
    np.testing.assert_array_equal(np.sort(tests), np.arange(23))
    for train, test in splits:
        assert not np.intersect1d(train, test).size


def test_kfold_reproducible():
    a = list(kfold_indices(20, 4, shuffle=True, random_state=77))
    b = list(kfold_indices(20, 4, shuffle=True, random_state=77))
    for (_, ta), (_, tb) in zip(a, b):
        np.testing.assert_array_equal(ta, tb)


def test_cross_validation_returns_finite_scores():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(60, 3))
    y = 2 * x[:, 0] - x[:, 1] + rng.normal(size=60) * 0.2
    scores = cross_val_score(
        lambda: RidgeRegression(alpha=0.1),
        x,
        y,
        n_splits=5,
        scaler_factory=StandardScaler,
    )
    assert scores.shape == (5,)
    assert np.isfinite(scores).all()
    assert scores.mean() > 0.9


def test_cross_validation_scaler_only_fits_training_rows():
    class RecordingScaler(StandardScaler):
        training_sizes = []

        def fit(self, X, y=None):
            self.training_sizes.append(len(X))
            return super().fit(X, y)

    x = np.arange(20.0, dtype=float)
    y = 2 * x + 5
    cross_val_score(
        lambda: RidgeRegression(alpha=0),
        x,
        y,
        n_splits=5,
        scaler_factory=RecordingScaler,
    )
    assert RecordingScaler.training_sizes == [16] * 5


def test_factory_validation():
    with pytest.raises(ValueError):
        cross_val_score(None, [1, 2, 3, 4], [2, 3, 4, 5], n_splits=2)


def test_scaler_options_and_inverse_guards():
    for options in [{"with_mean": "yes"}, {"with_std": 1}]:
        with pytest.raises(ValueError, match="boolean"):
            StandardScaler(**options)
    with pytest.raises(RuntimeError, match="fit"):
        StandardScaler().inverse_transform([[2]])
    np.testing.assert_allclose(
        StandardScaler(False, False).fit_transform([1, 3]).ravel(), [1, 3]
    )
    scaler = StandardScaler().fit([[0.0], [1e-150]])
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="overflow"):
        scaler.transform([[1e308]])


def test_split_controls_and_unscaled_evaluation():
    for kw in [{"shuffle": 1}, {"random_state": -1}]:
        with pytest.raises(ValueError):
            list(kfold_indices(6, **kw))
    tr, va = next(kfold_indices(6, 3))
    np.testing.assert_equal(va, [0, 1])
    x = np.arange(12.0)
    with pytest.raises(ValueError, match="scaler_factory"):
        cross_val_score(RidgeRegression, x, x, scaler_factory=5)
    np.testing.assert_allclose(
        cross_val_score(lambda: RidgeRegression(alpha=0), x, x, n_splits=3), 1
    )
