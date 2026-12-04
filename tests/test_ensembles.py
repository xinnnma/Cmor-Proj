"""Analytical examples, reference comparisons and API contracts."""

import numpy as np

from mlforge import (
    GradientBoostingRegressor,
    RandomForestClassifier,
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


def test_multiclass_vote_probabilities_and_unfitted_guard():
    import pytest

    model = RandomForestClassifier(8, 2, random_state=5)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict_proba([[1]])
    x = np.arange(9)
    model.fit(x, [-4] * 3 + [2] * 3 + [9] * 3)
    votes = np.array([tree.predict(x) for tree in model.estimators_])
    fractions = model.predict_proba(x)
    assert fractions.shape == (9, 3)
    np.testing.assert_array_equal(model.classes_, [-4, 2, 9])
    np.testing.assert_allclose(fractions.sum(axis=1), 1)
    for column, label in enumerate(model.classes_):
        np.testing.assert_allclose(fractions[:, column], (votes == label).mean(axis=0))
    np.testing.assert_array_equal(
        model.predict(x), model.classes_[fractions.argmax(axis=1)]
    )
