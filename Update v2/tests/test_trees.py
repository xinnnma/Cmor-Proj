"""Analytical examples, reference comparisons and API contracts."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor as ReferenceTree

from mlforge import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

X = np.arange(8.0)[:, None]
Y = np.repeat([0, 1], 4)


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


def test_split_at_adjacent_floats_and_feature_count():
    lo = np.nextafter(1.0, 2.0)
    hi = np.nextafter(lo, 2.0)
    model = DecisionTreeRegressor(1).fit([lo, hi], [0, 1])
    np.testing.assert_equal(model.predict([lo, hi]), [0, 1])
    with pytest.raises(ValueError, match="max_features"):
        DecisionTreeClassifier(max_features=2).fit([1, 2], [0, 1])
    with pytest.raises(ValueError, match="rescale"):
        model.score([lo, hi], [-1e300, 1e300])
