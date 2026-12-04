"""Analytical examples, reference comparisons and API contracts."""

import numpy as np
import pytest

from mlforge import (
    DBSCAN,
    PCA,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    KMeans,
    KNeighborsClassifier,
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
