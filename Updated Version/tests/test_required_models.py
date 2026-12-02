"""Analytical examples, reference comparisons and API contracts."""

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as ReferenceDBSCAN
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.linear_model import LogisticRegression as ReferenceLogistic
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import KNeighborsClassifier as ReferenceKNN
from sklearn.tree import DecisionTreeRegressor as ReferenceTree

from mlforge import (
    DBSCAN,
    PCA,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    KMeans,
    KNeighborsClassifier,
    LogisticRegression,
    MLPClassifier,
    RandomForestClassifier,
)

X = np.arange(8.0)[:, None]
Y = np.repeat([0, 1], 4)
SUPERVISED = [
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    KNeighborsClassifier,
    RandomForestClassifier,
    MLPClassifier,
]


@pytest.mark.parametrize("model_class", SUPERVISED)
def test_supervised_contract(model_class):
    model = model_class()
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(X)
    with pytest.raises(ValueError):
        model.fit(X, Y[:-1])
    with pytest.raises(ValueError):
        model.fit([[np.nan]], [1])
    assert model.fit(X, Y) is model
    assert model.n_features_in_ == 1
    assert model.predict(X[:3]).shape == (3,)
    with pytest.raises(ValueError):
        model.predict([[1, 2]])
    result = model.predict(X)
    np.testing.assert_array_equal(model.fit(X, Y).predict(X), result)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DecisionTreeClassifier(-1),
        lambda: DecisionTreeRegressor(min_samples_leaf=0),
        lambda: RandomForestClassifier(n_estimators=False),
        lambda: GradientBoostingRegressor(learning_rate=0),
        lambda: KNeighborsClassifier(2.5),
        lambda: MLPClassifier(random_state=-1),
        lambda: PCA(0),
        lambda: KMeans(n_init=0),
        lambda: DBSCAN(eps=np.nan),
        lambda: DBSCAN(min_samples=0),
    ],
)
def test_invalid_parameter(factory):
    with pytest.raises(ValueError):
        factory()


def test_neighbors_hand_vote_ties_and_reference():
    x = [[0], [2], [4], [8]]
    y = [9, 2, 2, 9]
    # Equal vote totals choose the smaller numeric label.
    assert KNeighborsClassifier(2).fit(x, y).predict([1])[0] == 2
    # Equal distances at the cutoff retain the first training row.
    assert KNeighborsClassifier(1).fit(x, y).predict([1])[0] == 9
    model = KNeighborsClassifier(3).fit(x, y)
    np.testing.assert_equal(
        model.predict([1, 3, 7]), ReferenceKNN(3).fit(x, y).predict([[1], [3], [7]])
    )
    with pytest.raises(ValueError):
        KNeighborsClassifier(5).fit(x, y)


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


def test_cart_known_split_constant_leaf_and_minimum_size():
    for cls in [DecisionTreeClassifier, DecisionTreeRegressor]:
        tree = cls(max_depth=1).fit(X, Y)
        assert tree.root_.threshold == 3.5
        np.testing.assert_array_equal(tree.predict(X), Y)
        assert cls(min_samples_leaf=5).fit(X, Y).root_.feature is None
        assert cls().fit(np.ones_like(X), Y).root_.feature is None
    assert DecisionTreeRegressor(0).fit(X, Y).predict([9])[0] == 0.5
    assert DecisionTreeClassifier(0).fit(X, Y).predict([9])[0] == 0
    target = [2.0, 3.0, 1.0, 2.0, 8.0, 9.0, 11.0, 10.0]
    expected = ReferenceTree(max_depth=1).fit(X, target).predict(X)
    np.testing.assert_allclose(
        DecisionTreeRegressor(1).fit(X, target).predict(X), expected
    )


def test_forest_votes_and_seed():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(80, 4))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    forest = RandomForestClassifier(13, 3, 2, 7).fit(x, y)
    votes = np.stack([t.predict(x) for t in forest.estimators_])
    assert np.unique(votes, axis=0).shape[0] > 1
    np.testing.assert_equal(forest.predict(x), votes.sum(axis=0) > 6)
    np.testing.assert_equal(
        forest.predict(x), RandomForestClassifier(13, 3, 2, 7).fit(x, y).predict(x)
    )


def test_first_boosting_stage():
    m = GradientBoostingRegressor(1, 0.25, 1).fit([0, 1, 2, 3], [0, 0, 8, 8])
    assert m.initial_ == 4
    np.testing.assert_allclose(m.estimators_[0].predict([0, 3]), [-4, 4])
    np.testing.assert_allclose(m.predict([0, 3]), [3, 5])


@pytest.mark.parametrize(
    "model,method", [(PCA(1), "transform"), (KMeans(2), "predict")]
)
def test_unsupervised_unfitted_and_feature_mismatch(model, method):
    with pytest.raises(RuntimeError):
        getattr(model, method)(X)
    model.fit(X)
    with pytest.raises(ValueError):
        getattr(model, method)([[1, 2]])


@pytest.mark.parametrize("model", [PCA(1), KMeans(1), DBSCAN()])
def test_unsupervised_invalid_data(model):
    for bad in [[], [[np.inf]], [[1 + 2j]]]:
        with pytest.raises(ValueError):
            model.fit(bad)


def test_pca_reconstruction_reference_and_out_of_sample_center():
    x = np.array([[0, 1], [1, 3], [2, 5], [3, 7]])
    p = PCA(1).fit(x)
    reference = ReferencePCA(1).fit(x)
    np.testing.assert_allclose(p.explained_variance_ratio_, [1])
    np.testing.assert_allclose(p.explained_variance_, reference.explained_variance_)
    np.testing.assert_allclose(p.inverse_transform(p.transform(x)), x, atol=1e-12)
    query = [[9, 7]]
    np.testing.assert_allclose(
        p.inverse_transform(p.transform(query)),
        reference.inverse_transform(reference.transform(query)),
    )
    with pytest.raises(ValueError):
        PCA(3).fit(x)


def test_kmeans_centers_inertia_and_seed():
    x = [[0], [2], [10], [12]]
    model = KMeans(2, random_state=4).fit(x)
    np.testing.assert_allclose(np.sort(model.cluster_centers_.ravel()), [1, 11])
    assert model.inertia_ == 4
    np.testing.assert_equal(model.predict(x), model.labels_)
    np.testing.assert_equal(model.labels_, KMeans(2, random_state=4).fit(x).labels_)
    with pytest.raises(ValueError):
        KMeans(3).fit([[0], [1], [1]])


def test_dbscan_core_border_noise_and_reference():
    x = np.array([0, 1, 2, 3, 10, 11, 12, 13, 30])[:, None]
    model = DBSCAN(1, 3).fit(x)
    np.testing.assert_equal(model.core_sample_indices_, [1, 2, 5, 6])
    np.testing.assert_equal(model.labels_, [0, 0, 0, 0, 1, 1, 1, 1, -1])
    assert (
        adjusted_rand_score(
            ReferenceDBSCAN(eps=1, min_samples=3).fit_predict(x), model.labels_
        )
        == 1
    )
    np.testing.assert_equal(model.fit_predict(x), model.labels_)
    np.testing.assert_equal(DBSCAN(0.1, 3).fit_predict(x), -np.ones(len(x)))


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


@pytest.mark.parametrize("model_class", SUPERVISED)
def test_supervised_score_matches_predictions(model_class):
    model = model_class().fit(X, Y)
    pred = model.predict(X)
    if model_class in (DecisionTreeRegressor, GradientBoostingRegressor):
        expected = 1 - np.sum((Y - pred) ** 2) / np.sum((Y - Y.mean()) ** 2)
        with pytest.raises(ValueError):
            model.score(X, np.ones(len(Y)))
    else:
        expected = np.mean(Y == pred)
    assert model.score(X, Y) == pytest.approx(expected)
