"""Analytical examples, reference comparisons and API contracts."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier as ReferenceKNN

from mlforge import (
    KNeighborsClassifier,
)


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
